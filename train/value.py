from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .forecast import DIRECTIONS, SIZE, Forecast

WINDOW_SIZE = 6
PATTERNS = 4**WINDOW_SIZE
ACCUMULATOR = 128
HIDDEN = 32
ACCUMULATOR_SCALE = 1.0 / 16.0


def _windows() -> tuple[tuple[int, ...], ...]:
    starts = {
        (row - step * dr, col - step * dc, dr, dc)
        for dr, dc in DIRECTIONS
        for row in range(SIZE)
        for col in range(SIZE)
        for step in range(WINDOW_SIZE)
    }
    windows = []
    for row, col, dr, dc in sorted(starts):
        cells = []
        for step in range(WINDOW_SIZE):
            r, c = row + step * dr, col + step * dc
            cells.append(r * SIZE + c if 0 <= r < SIZE and 0 <= c < SIZE else -1)
        windows.append(tuple(cells))
    return tuple(windows)


WINDOWS = _windows()
WINDOW_INDICES = torch.tensor([
    [SIZE * SIZE if cell == -1 else cell for cell in window] for window in WINDOWS
])
WINDOW_PLACES = torch.tensor([1 << (2 * step) for step in range(WINDOW_SIZE)])


def value_features(stones: Sequence[int], to_move: int) -> list[int]:
    return batch_value_features(torch.tensor([list(stones)]), torch.tensor([to_move]))[0].tolist()


def batch_value_features(
    stones: torch.Tensor, to_move: torch.Tensor,
    window_indices: torch.Tensor = WINDOW_INDICES, window_places: torch.Tensor = WINDOW_PLACES,
) -> torch.Tensor:
    digits = torch.where(stones == 0, 0, torch.where(stones == to_move[:, None], 1, 2))
    border = digits.new_full((len(digits), 1), 3)
    return (torch.cat((digits, border), dim=1)[:, window_indices] * window_places).sum(dim=-1)


def clipped_value_activation(values: torch.Tensor) -> torch.Tensor:
    clipped = values.clamp(0, 1)
    if values.requires_grad and torch.is_grad_enabled():
        # Let saturated channels recover while keeping the inference clamp in the forward pass.
        slope = torch.where((values > 0) & (values < 1), 1.0, 0.05)
        clipped = clipped.detach() + slope * (values - values.detach())
    return clipped


class ValueNetwork(nn.Module):
    """Evaluate the mover using shared four-, five-, and six-cell patterns."""

    def __init__(self) -> None:
        super().__init__()
        self.accumulator_bias = nn.Parameter(torch.full((ACCUMULATOR,), 0.5))
        self.hidden = nn.Linear(ACCUMULATOR, HIDDEN)
        self.output = nn.Linear(HIDDEN, 3)
        self.motif4 = nn.Embedding(4**4, ACCUMULATOR)
        self.motif5 = nn.Embedding(4**5, ACCUMULATOR)
        nn.init.normal_(self.motif4.weight, std=0.006)
        nn.init.normal_(self.motif5.weight, std=0.006)
        self.register_buffer("accumulator_scale", torch.tensor(ACCUMULATOR_SCALE))
        self.register_buffer("d4_invariant", torch.tensor(True))
        self.register_buffer("window_indices", WINDOW_INDICES, persistent=False)
        self.register_buffer("window_places", WINDOW_PLACES, persistent=False)
        self.register_buffer(
            "empty_codes", torch.tensor(value_features([0] * (SIZE * SIZE), 1)), persistent=False,
        )

        codes = torch.arange(PATTERNS)
        digits = codes[:, None] // WINDOW_PLACES % 4
        reverse = (digits * WINDOW_PLACES.flip(0)).sum(dim=-1)
        canonical = torch.minimum(codes, reverse)
        self.register_buffer("canonical_codes", canonical, persistent=False)
        for length in (4, 5):
            places = WINDOW_PLACES[:length]
            offsets = WINDOW_PLACES[:WINDOW_SIZE - length + 1]
            motifs = (canonical[:, None] // offsets) % 4**length
            reversed_motifs = ((motifs[..., None] // places % 4) * places.flip(0)).sum(dim=-1)
            self.register_buffer(f"motifs{length}", torch.minimum(motifs, reversed_motifs), persistent=False)

        # Retain the endpoints of windows with an unblocked five and at least three stones.
        five = digits.unfold(1, 5, 1)
        tactical = torch.zeros(PATTERNS, dtype=torch.bool)
        for color in (1, 2):
            friendly = five == color
            tactical |= ((friendly.sum(dim=2) >= 3) & ((five == 0) | friendly).all(dim=2)).any(dim=1)
        active = torch.unique(canonical[tactical])
        indices = torch.zeros(PATTERNS, dtype=torch.long)
        indices[active] = 1 + torch.arange(len(active))
        self.register_buffer("tactical_ids", indices[canonical], persistent=False)
        self.residual = nn.Embedding(len(active) + 1, 16, padding_idx=0)
        nn.init.normal_(self.residual.weight, std=0.01)
        with torch.no_grad():
            self.residual.weight[0].zero_()
        self.project = nn.Linear(16, ACCUMULATOR, bias=False)

    def encode(self, stones: torch.Tensor, to_move: torch.Tensor) -> torch.Tensor:
        device = self.accumulator_bias.device
        return batch_value_features(stones.to(device), to_move.to(device), self.window_indices, self.window_places)

    def codebook(self) -> torch.Tensor:
        four = self.motif4(self.motifs4).sum(dim=1) / 3**0.5
        five = self.motif5(self.motifs5).sum(dim=1) / 2**0.5
        return four + five + self.project(self.residual(self.tactical_ids))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        rows = self.codebook()
        counts = rows.new_zeros((len(features), PATTERNS))
        counts.scatter_add_(1, self.canonical_codes[features], torch.ones_like(features, dtype=counts.dtype))
        raw = (counts @ rows - rows[self.empty_codes].sum(dim=0)) * self.accumulator_scale + self.accumulator_bias
        hidden = self.hidden(clipped_value_activation(raw))
        return self.output(clipped_value_activation(hidden))

    @torch.no_grad()
    def inference(self) -> Callable[[torch.Tensor], torch.Tensor]:
        rows = self.codebook()
        empty = rows[self.canonical_codes[self.empty_codes]].sum(dim=0)
        scale = self.accumulator_scale.detach().clone()
        bias = self.accumulator_bias.detach().clone()
        hidden_weight = self.hidden.weight.detach().clone()
        hidden_bias = self.hidden.bias.detach().clone()
        output_weight = self.output.weight.detach().clone()
        output_bias = self.output.bias.detach().clone()

        def forward(features: torch.Tensor) -> torch.Tensor:
            pooled = F.embedding_bag(self.canonical_codes[features], rows, mode="sum")
            raw = ((pooled - empty) * scale + bias).clamp(0, 1)
            hidden = F.linear(raw, hidden_weight, hidden_bias).clamp(0, 1)
            return F.linear(hidden, output_weight, output_bias)

        return forward


def value_from_weights(weights: Mapping[str, torch.Tensor]) -> ValueNetwork | Forecast:
    model = Forecast() if "lines" in weights else ValueNetwork()
    model.load_state_dict(weights)
    return model


def value_path(checkpoint: Path) -> Path:
    return checkpoint / "value.pt" if checkpoint.is_dir() else checkpoint


def load_value(path: Path) -> ValueNetwork | Forecast:
    return value_from_weights(torch.load(path, map_location="cpu", weights_only=True))
