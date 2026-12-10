import argparse
from array import array
from collections.abc import Sequence
from math import floor, isfinite, log2
from pathlib import Path
from struct import pack
import sys

import torch
from torch import nn
from torch.nn import functional as F

SIZE = 13
WINDOW_SIZE = 6
PATTERNS = 4**WINDOW_SIZE
ACCUMULATOR = 128
REGIONS = 9
REGION_WIDTH = 8
GLOBAL_WIDTH = ACCUMULATOR - REGIONS * REGION_WIDTH
GROUPED_EMBEDDING = GLOBAL_WIDTH + REGION_WIDTH
THREAT_KINDS = 4
THREAT_FEATURE_COUNT = REGIONS * THREAT_KINDS
HIDDEN = 32
OUTPUTS = 3
ACCUMULATOR_SCALE = 1.0 / 16.0
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
POINT_RADIUS = 4
POINT_CHANNELS = 8
POINT_PATTERNS = 4 ** (2 * POINT_RADIUS)
POINT_WIDTH = (1 + REGIONS) * POINT_CHANNELS
POINT_QUANTIZATION = 4096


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
WINDOW_INDICES = torch.tensor(
    [[SIZE * SIZE if cell == -1 else cell for cell in window] for window in WINDOWS]
)
WINDOW_PLACES = torch.tensor([1 << (2 * step) for step in range(WINDOW_SIZE)])


def window_regions() -> torch.Tensor:
    regions = []
    for window in WINDOWS:
        valid = [divmod(cell, SIZE) for cell in window if cell >= 0]
        count = len(valid)
        bins = []
        for axis in (0, 1):
            doubled = 2 * sum(point[axis] for point in valid)
            bins.append(int(doubled >= 7 * count) + int(doubled > 17 * count))
        regions.append(3 * bins[0] + bins[1])
    return torch.tensor(regions)


WINDOW_REGIONS = window_regions()


def value_features(stones: Sequence[int], to_move: int) -> list[int]:
    """Encode a row-major board (empty=0, black=1, white=2)."""
    digits = tuple(0 if stone == 0 else 1 if stone == to_move else 2 for stone in stones)
    return [
        sum((3 if cell == -1 else digits[cell]) << (2 * step) for step, cell in enumerate(window))
        for window in WINDOWS
    ]


def batch_value_features(
    stones: torch.Tensor, to_move: torch.Tensor,
    window_indices: torch.Tensor = WINDOW_INDICES, window_places: torch.Tensor = WINDOW_PLACES,
) -> torch.Tensor:
    digits = torch.where(stones == 0, 0, torch.where(stones == to_move[:, None], 1, 2))
    border = digits.new_full((len(digits), 1), 3)
    padded = torch.cat((digits, border), dim=1)
    return (padded[:, window_indices] * window_places).sum(dim=-1)


def clipped_value_activation(values: torch.Tensor) -> torch.Tensor:
    clipped = values.clamp(0, 1)
    if values.requires_grad and torch.is_grad_enabled():
        # Keep the exported clamp in the forward pass while letting saturated
        # channels recover during training.
        slope = torch.where((values > 0) & (values < 1), 1.0, 0.05)
        clipped = clipped.detach() + slope * (values - values.detach())
    return clipped


class ValueNetwork(nn.Module):
    def __init__(self, *, patterns: int = PATTERNS, channels: int = ACCUMULATOR, width: int = ACCUMULATOR) -> None:
        super().__init__()
        self.embedding = nn.Embedding(patterns, channels)
        nn.init.normal_(self.embedding.weight, std=0.01)
        self.accumulator_bias = nn.Parameter(torch.full((width,), 0.25))
        self.hidden = nn.Linear(width, HIDDEN)
        self.output = nn.Linear(HIDDEN, OUTPUTS)
        self.register_buffer("window_indices", WINDOW_INDICES, persistent=False)
        self.register_buffer("window_places", WINDOW_PLACES, persistent=False)

    def encode(self, stones: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        device = self.embedding.weight.device
        return batch_value_features(stones.to(device), turns.to(device), self.window_indices, self.window_places)

    def sum_embeddings(self, features: torch.Tensor) -> torch.Tensor:
        if features.device.type == "cuda":
            # Bounded-size pattern histograms avoid materializing a large embedding per window.
            counts = self.embedding.weight.new_zeros((len(features), PATTERNS))
            counts.scatter_add_(1, features.long(), torch.ones_like(features, dtype=counts.dtype))
            return counts @ self.embedding.weight
        if features.ndim == 2 and not torch.is_grad_enabled():
            return F.embedding_bag(features, self.embedding.weight, mode="sum")
        return self.embedding(features).sum(dim=-2)

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        return self.sum_embeddings(features) + self.accumulator_bias

    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.embedding.weight, self.accumulator_bias

    def activation_inputs(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.accumulator_input(features)
        return raw, self.hidden(clipped_value_activation(raw))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _, hidden = self.activation_inputs(features)
        return self.output(clipped_value_activation(hidden))


class CenteredValueNetwork(ValueNetwork):
    def __init__(self) -> None:
        super().__init__()
        self.accumulator_bias = nn.Parameter(torch.full((ACCUMULATOR,), 0.5))
        self.register_buffer("accumulator_scale", torch.tensor(ACCUMULATOR_SCALE))
        self.register_buffer(
            "empty_codes", torch.tensor(value_features([0] * (SIZE * SIZE), 1)), persistent=False
        )

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        empty_sum = self.embedding(self.empty_codes).sum(dim=0)
        board_sum = self.sum_embeddings(features)
        return (board_sum - empty_sum) * self.accumulator_scale + self.accumulator_bias

    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Fold both operations into the existing Rust accumulator parameters.
        embedding = self.embedding.weight * self.accumulator_scale
        bias = self.accumulator_bias - embedding[self.empty_codes].sum(dim=0)
        return embedding, bias


class D4ValueNetwork(CenteredValueNetwork):
    """Tie reversed windows and export exact incremental accumulator weights."""

    def __init__(self) -> None:
        super().__init__()
        codes = torch.arange(PATTERNS)
        reverse = ((codes[:, None] // WINDOW_PLACES % 4) * WINDOW_PLACES.flip(0)).sum(dim=1)
        self.register_buffer("reverse_codes", reverse, persistent=False)
        self.register_buffer("canonical_codes", torch.minimum(codes, reverse), persistent=False)
        self.register_buffer("d4_invariant", torch.tensor(True))

    @torch.no_grad()
    def initialize_centered(self, weights: dict[str, torch.Tensor]) -> None:
        self.load_state_dict({**weights, "d4_invariant": self.d4_invariant})
        rows = self.embedding.weight
        rows.copy_((rows + rows[self.reverse_codes]) / 2)

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        empty = self.embedding(self.canonical_codes[self.empty_codes]).sum(dim=0)
        board = self.sum_embeddings(self.canonical_codes[features])
        return (board - empty) * self.accumulator_scale + self.accumulator_bias

    @torch.no_grad()
    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._export_rows(self.embedding.weight[self.canonical_codes])

    def _export_rows(self, codebook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = codebook * self.accumulator_scale
        bias = self.accumulator_bias - rows[self.empty_codes].sum(dim=0)
        # On a power-of-two grid, all intermediate add/subtract operations
        # remain exact in Rust's f32 accumulator when the integer bound fits.
        bound = float((bias.abs() + (len(WINDOWS) + 2) * rows.abs().amax(dim=0)).max())
        if not isfinite(bound):
            raise ValueError("D4 Value weights must be finite")
        power = 22 if bound == 0 else min(22, floor(log2(((1 << 24) - len(WINDOWS) - 4096) / bound)))
        scale = 2.0**power
        rows = (rows * scale).round() / scale
        bias = (bias * scale).round() / scale
        integer_bound = ((bias.abs() + (len(WINDOWS) + 2) * rows.abs().amax(dim=0)) * scale).max()
        if not float(integer_bound) < 1 << 24:
            raise ValueError("D4 Value accumulator exceeds the exact integer range")
        return rows, bias


class MotifValueNetwork(D4ValueNetwork):
    """Share short Gomoku patterns and keep a small residual for tactical lines."""

    def __init__(self) -> None:
        super().__init__()
        del self.embedding
        self.motif4 = nn.Embedding(4**4, ACCUMULATOR)
        self.motif5 = nn.Embedding(4**5, ACCUMULATOR)
        nn.init.normal_(self.motif4.weight, std=0.006)
        nn.init.normal_(self.motif5.weight, std=0.006)
        codes = torch.arange(PATTERNS)
        for length in (4, 5):
            places = WINDOW_PLACES[:length]
            offsets = WINDOW_PLACES[:WINDOW_SIZE - length + 1]
            motifs = (self.canonical_codes[:, None] // offsets) % 4**length
            reversed_motifs = ((motifs[..., None] // places % 4) * places.flip(0)).sum(dim=-1)
            self.register_buffer(f"motifs{length}", torch.minimum(motifs, reversed_motifs), persistent=False)

        # Preserve the endpoints of six-cell windows that contain a potential
        # five with at least three friendly stones and no blockers.
        five = (codes[:, None] // WINDOW_PLACES % 4).unfold(1, 5, 1)
        tactical = torch.zeros(PATTERNS, dtype=torch.bool)
        for color in (1, 2):
            friendly = five == color
            tactical |= ((friendly.sum(dim=2) >= 3) & ((five == 0) | friendly).all(dim=2)).any(dim=1)
        active = torch.unique(self.canonical_codes[tactical])
        indices = torch.zeros(PATTERNS, dtype=torch.long)
        indices[active] = 1 + torch.arange(len(active))
        self.register_buffer("tactical_ids", indices[self.canonical_codes], persistent=False)
        self.residual = nn.Embedding(len(active) + 1, 16, padding_idx=0)
        nn.init.normal_(self.residual.weight, std=0.01)
        with torch.no_grad():
            self.residual.weight[0].zero_()
        self.project = nn.Linear(16, ACCUMULATOR, bias=False)

    def encode(self, stones: torch.Tensor, to_move: torch.Tensor) -> torch.Tensor:
        device = self.accumulator_scale.device
        return batch_value_features(stones.to(device), to_move.to(device), self.window_indices, self.window_places)

    def codebook(self) -> torch.Tensor:
        four = self.motif4(self.motifs4).sum(dim=1) / 3**0.5
        five = self.motif5(self.motifs5).sum(dim=1) / 2**0.5
        return four + five + self.project(self.residual(self.tactical_ids))

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        rows = self.codebook()
        counts = rows.new_zeros((len(features), PATTERNS))
        indices = self.canonical_codes[features]
        counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=counts.dtype))
        return (counts @ rows - rows[self.empty_codes].sum(dim=0)) * self.accumulator_scale + self.accumulator_bias

    @torch.no_grad()
    def folded(self) -> D4ValueNetwork:
        model = D4ValueNetwork().to(self.accumulator_scale.device)
        model.embedding.weight.copy_(self.codebook())
        model.accumulator_bias.copy_(self.accumulator_bias)
        model.accumulator_scale.copy_(self.accumulator_scale)
        model.hidden.load_state_dict(self.hidden.state_dict())
        model.output.load_state_dict(self.output.state_dict())
        return model.eval()

    @torch.no_grad()
    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._export_rows(self.codebook())


class RegionalValueNetwork(CenteredValueNetwork):
    """Share a window codebook, keeping global and local channels separate."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(PATTERNS, GROUPED_EMBEDDING)
        nn.init.normal_(self.embedding.weight, std=0.01)
        self.register_buffer("window_offsets", WINDOW_REGIONS * PATTERNS, persistent=False)
        self.register_buffer(
            "window_membership", torch.nn.functional.one_hot(WINDOW_REGIONS, REGIONS).float(), persistent=False,
        )

    def sum_embeddings(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.embedding.weight
        if features.device.type == "cuda":
            counts = weights.new_zeros((len(features), REGIONS * PATTERNS))
            counts.scatter_add_(
                1, features.long() + self.window_offsets, torch.ones_like(features, dtype=counts.dtype),
            )
            regional_counts = counts.reshape(-1, REGIONS, PATTERNS)
            global_sum = regional_counts.sum(dim=1) @ weights[:, :GLOBAL_WIDTH]
            local_sum = regional_counts @ weights[:, GLOBAL_WIDTH:]
        else:
            windows = self.embedding(features)
            global_sum = windows[..., :GLOBAL_WIDTH].sum(dim=1)
            local_sum = torch.einsum("bwh,wr->brh", windows[..., GLOBAL_WIDTH:], self.window_membership)
        return torch.cat((global_sum, local_sum.flatten(1)), dim=1)

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        empty = self.sum_embeddings(self.empty_codes.unsqueeze(0)).squeeze(0)
        return (self.sum_embeddings(features) - empty) * self.accumulator_scale + self.accumulator_bias

    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        empty = self.sum_embeddings(self.empty_codes.unsqueeze(0)).squeeze(0)
        return self.embedding.weight * self.accumulator_scale, self.accumulator_bias - empty * self.accumulator_scale


class ThreatValueNetwork(RegionalValueNetwork):
    def __init__(self) -> None:
        super().__init__()
        self.threat_weights = nn.Parameter(torch.zeros(THREAT_KINDS, GROUPED_EMBEDDING))
        windows = [
            [(row + step * dr) * SIZE + col + step * dc for step in range(5)]
            for row in range(SIZE) for col in range(SIZE) for dr, dc in DIRECTIONS
            if 0 <= row + 4 * dr < SIZE and 0 <= col + 4 * dc < SIZE
        ]
        def bucket(coordinate: int) -> int:
            return int(coordinate >= 4) + int(coordinate >= 9)

        regions = [3 * bucket(row) + bucket(col) for row in range(SIZE) for col in range(SIZE)]
        self.register_buffer("threat_windows", torch.tensor(windows), persistent=False)
        self.register_buffer("threat_regions", torch.tensor(regions), persistent=False)

    def threat_counts(self, stones: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        device = self.threat_weights.device
        windows = stones.to(device)[:, self.threat_windows]
        empty = windows == 0
        own = (windows == turns.to(device)[:, None, None]).sum(dim=2)
        other = 5 - own - empty.sum(dim=2)
        active = torch.stack((
            (own == 4) & (other == 0), (own == 3) & (other == 0),
            (other == 4) & (own == 0), (other == 3) & (own == 0),
        ), dim=1)
        hits = (active.unsqueeze(-1) & empty.unsqueeze(1)).flatten(2).int()
        points = hits.new_zeros((len(stones), THREAT_KINDS, SIZE * SIZE))
        points.scatter_add_(2, self.threat_windows.flatten().expand_as(hits), hits)
        counts = hits.new_zeros((len(stones), THREAT_KINDS, REGIONS))
        counts.scatter_add_(2, self.threat_regions.expand_as(points), points.gt(0).int())
        return counts.transpose(1, 2).reshape(len(stones), THREAT_FEATURE_COUNT)

    def encode(self, stones: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        return torch.cat((super().encode(stones, turns), self.threat_counts(stones, turns)), dim=1)

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        windows, counts = features.split((len(WINDOWS), THREAT_FEATURE_COUNT), dim=1)
        counts = counts.reshape(-1, REGIONS, THREAT_KINDS).to(self.threat_weights.dtype)
        global_sum = counts.sum(dim=1) @ self.threat_weights[:, :GLOBAL_WIDTH]
        local = counts @ self.threat_weights[:, GLOBAL_WIDTH:]
        threats = torch.cat((global_sum, local.flatten(1)), dim=1)
        return super().accumulator_input(windows) + threats


def point_geometry() -> tuple[torch.Tensor, torch.Tensor]:
    offsets = tuple(offset for offset in range(-POINT_RADIUS, POINT_RADIUS + 1) if offset)
    indices, regions = [], []
    for row in range(SIZE):
        for col in range(SIZE):
            directions = []
            for dr, dc in DIRECTIONS:
                neighbors = [(row + step * dr, col + step * dc) for step in offsets]
                directions.append([r * SIZE + c if 0 <= r < SIZE and 0 <= c < SIZE else SIZE * SIZE
                                   for r, c in neighbors])
            indices.append(directions)
            row_region = int(row >= 4) + int(row >= 9)
            col_region = int(col >= 4) + int(col >= 9)
            regions.append(3 * row_region + col_region)
    return torch.tensor(indices), torch.tensor(regions)


class PointValueNetwork(ValueNetwork):
    """Fuse four directional patterns before summing over legal anchors."""

    def __init__(self) -> None:
        super().__init__(patterns=POINT_PATTERNS, channels=POINT_CHANNELS, width=POINT_WIDTH)
        nn.init.constant_(self.accumulator_bias, 0.5)
        indices, regions = point_geometry()
        self.register_buffer("point_indices", indices, persistent=False)
        places = 1 << (2 * torch.arange(2 * POINT_RADIUS))
        self.register_buffer("point_places", places, persistent=False)
        codes = torch.arange(POINT_PATTERNS)
        reversed_codes = (((codes[:, None] // places) % 4) * places.flip(0)).sum(dim=1)
        self.register_buffer("symmetric_codes", torch.minimum(codes, reversed_codes), persistent=False)
        membership = torch.nn.functional.one_hot(regions, REGIONS).float()
        membership = torch.cat((torch.ones_like(membership[:, :1]), membership), dim=1)
        self.register_buffer("point_membership", membership, persistent=False)
        empty = torch.zeros((1, SIZE * SIZE), dtype=torch.uint8)
        self.register_buffer("empty_points", self.encode(empty, torch.ones(1)), persistent=False)

    def encode(self, stones: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        device = self.embedding.weight.device
        stones = stones.to(device)
        empty = stones == 0
        digits = (~empty).long() + ((stones != turns.to(device)[:, None]) & ~empty).long()
        padded = torch.cat((digits, digits.new_full((len(digits), 1), 3)), dim=1)
        codes = (padded[:, self.point_indices] * self.point_places).sum(dim=-1)
        return torch.cat((codes, empty.unsqueeze(-1)), dim=-1)

    def point_sum(self, features: torch.Tensor) -> torch.Tensor:
        codes, empty = features[..., :4], features[..., 4:]
        rows = self.embedding(self.symmetric_codes[codes])
        quantized = (rows * POINT_QUANTIZATION).round().clamp(-32768, 32767) / POINT_QUANTIZATION
        if self.training:
            quantized = quantized.detach() + (rows - rows.detach())
        fused = quantized.sum(dim=2).relu() * empty
        pooled = self.point_membership.T @ fused
        return pooled.flatten(1)

    def accumulator_input(self, features: torch.Tensor) -> torch.Tensor:
        empty = self.point_sum(self.empty_points).squeeze(0)
        return (self.point_sum(features) - empty) * ACCUMULATOR_SCALE + self.accumulator_bias

    def export_accumulator(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.embedding.weight[self.symmetric_codes] * POINT_QUANTIZATION
        empty = self.point_sum(self.empty_points).squeeze(0)
        return rows.round().clamp(-32768, 32767), self.accumulator_bias - empty * ACCUMULATOR_SCALE


def value_from_weights(weights: dict[str, torch.Tensor]) -> ValueNetwork:
    if "motif4.weight" in weights:
        model = MotifValueNetwork()
    elif "d4_invariant" in weights:
        model = D4ValueNetwork()
    elif weights["embedding.weight"].shape == (POINT_PATTERNS, POINT_CHANNELS):
        model = PointValueNetwork()
    elif "threat_weights" in weights:
        model = ThreatValueNetwork()
    elif weights["embedding.weight"].shape == (PATTERNS, GROUPED_EMBEDDING):
        model = RegionalValueNetwork()
    elif "accumulator_scale" in weights:
        model = CenteredValueNetwork()
    else:
        model = ValueNetwork()
    model.load_state_dict(weights)
    return model


def load_value(path: Path, model: ValueNetwork | None = None) -> ValueNetwork:
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if model is None:
        return value_from_weights(weights)
    model.load_state_dict(weights)
    return model


@torch.no_grad()
def export_value(model: ValueNetwork, path: Path) -> None:
    point = isinstance(model, PointValueNetwork)
    if point:
        format_fields = (4, SIZE, 2 * POINT_RADIUS + 1, POINT_PATTERNS, POINT_WIDTH, HIDDEN, OUTPUTS)
    else:
        version = 3 if isinstance(model, ThreatValueNetwork) else 2 if isinstance(model, RegionalValueNetwork) else 1
        format_fields = (version, SIZE, WINDOW_SIZE, PATTERNS, ACCUMULATOR, HIDDEN, OUTPUTS)
    header = pack("<4s7I", b"GOMV", *format_fields)
    embedding, bias = model.export_accumulator()
    threat_weights = (model.threat_weights,) if isinstance(model, ThreatValueNetwork) else ()
    tensors = (
        *(() if point else (embedding,)), *threat_weights,
        bias,
        model.hidden.weight,
        model.hidden.bias,
        model.output.weight,
        model.output.bias,
    )
    data = array("f")
    for tensor in tensors:
        values = tensor.detach().to(device="cpu", dtype=torch.float32).flatten()
        if not torch.isfinite(values).all():
            raise ValueError("Value weights must be finite")
        data.extend(values.tolist())
    if sys.byteorder != "little":
        data.byteswap()
    with path.open("wb") as outfile:
        outfile.write(header)
        if point:
            if not torch.isfinite(embedding).all():
                raise ValueError("Value weights must be finite")
            packed = array("h", embedding.to(device="cpu", dtype=torch.int16).flatten().tolist())
            if sys.byteorder != "little":
                packed.byteswap()
            packed.tofile(outfile)
        data.tofile(outfile)


@torch.inference_mode()
def write_reference(model: ValueNetwork, path: Path) -> None:
    far = SIZE - 1
    moves = [
        (0, 1), (far, far), (4, 4), (4, 5), (0, far), (far, 0), (3, 3),
        (3, 5), (2, 2), (2, 5), (1, 1), (1, 5), (0, 5), (7, 9), (5, 5),
    ]
    stones = [0] * (SIZE * SIZE)
    player = 1
    boards, turns = [stones.copy()], [player]
    for row, col in moves:
        stones[row * SIZE + col] = player
        player = 3 - player
        boards.append(stones.copy())
        turns.append(player)
    probabilities = model(model.encode(torch.tensor(boards), torch.tensor(turns))).softmax(dim=-1)
    with path.open("w", encoding="utf-8") as outfile:
        for (row, col), wdl in zip([(-1, -1), *moves], probabilities.tolist(), strict=True):
            outfile.write(f"{row} {col} " + " ".join(f"{p:.9g}" for p in wdl) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the independent WDL network for Rust")
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="PyTorch ValueNetwork state_dict")
    source.add_argument("--seed", type=int, help="seed for an untrained test network")
    parser.add_argument("--reference", type=Path, help="write a test game's PyTorch WDL")
    parser.add_argument("--d4", action="store_true", help="export a centered Value with strict D4 symmetry")
    args = parser.parse_args()

    if args.reference is not None and args.output.resolve() == args.reference.resolve():
        parser.error("output and reference must be different files")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = load_value(args.checkpoint) if args.checkpoint is not None else (
        D4ValueNetwork() if args.d4 else ValueNetwork()
    )
    if args.d4 and not isinstance(model, D4ValueNetwork):
        if type(model) is not CenteredValueNetwork:
            parser.error("--d4 requires a centered Value checkpoint")
        d4_model = D4ValueNetwork()
        d4_model.initialize_centered(model.state_dict())
        model = d4_model
    model.eval()
    export_value(model, args.output)
    if args.reference is not None:
        write_reference(model, args.reference)


if __name__ == "__main__":
    main()
