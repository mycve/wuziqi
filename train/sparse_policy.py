"""Fit the Rust sparse Policy to replay MCTS visit distributions."""

import argparse
from itertools import islice
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .replay import Replay, read_samples
from .rules import POLICY_EMBEDDING, POLICY_WEIGHTS, VECTOR_POLICY_WEIGHTS, Rules
from .run_config import RunConfig
from .value import SIZE


def location_indices() -> torch.Tensor:
    half = (SIZE + 1) // 2
    indices = []
    for cell in range(SIZE**2):
        row, col = divmod(cell, SIZE)
        a = min(row, SIZE - 1 - row)
        b = min(col, SIZE - 1 - col)
        indices.append((1 << 16) + min(a, b) * half + max(a, b))
    return torch.tensor(indices)


LOCATIONS = location_indices()


def logits_for(
    weights: torch.Tensor, patterns: torch.Tensor, locations: torch.Tensor = LOCATIONS,
) -> torch.Tensor:
    base = weights[patterns].sum(dim=-1) + weights[locations]
    if weights.numel() == POLICY_WEIGHTS:
        return base
    embedding = weights[POLICY_WEIGHTS:-2 * POLICY_EMBEDDING].reshape(-1, POLICY_EMBEDDING)
    bias = weights[-2 * POLICY_EMBEDDING:-POLICY_EMBEDDING]
    head = weights[-POLICY_EMBEDDING:]
    features = (embedding[patterns].sum(dim=-2) + bias).relu()
    return base + (features * head).sum(dim=-1)


def initial_weights(vector: bool) -> torch.Tensor:
    weights = torch.zeros(VECTOR_POLICY_WEIGHTS if vector else POLICY_WEIGHTS)
    if vector:
        weights[POLICY_WEIGHTS:-2 * POLICY_EMBEDDING].normal_(std=0.025)
        weights[-2 * POLICY_EMBEDDING:-POLICY_EMBEDDING].fill_(0.005)
        weights[-POLICY_EMBEDDING:].normal_(std=0.05)
    return weights


def mover_cells(cells: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    turns = turns[:, None]
    return (cells == turns).byte() + 2 * (cells == 3 - turns).byte()


class SparsePolicyNetwork(torch.nn.Module):
    def __init__(self, *, vector: bool = False) -> None:
        super().__init__()
        self.weights = torch.nn.Parameter(initial_weights(vector))
        self.register_buffer("locations", LOCATIONS, persistent=False)

    def forward(self, cells: torch.Tensor, turns: torch.Tensor, rules: Rules) -> torch.Tensor:
        patterns = rules.sparse_patterns(mover_cells(cells, turns))
        return logits_for(self.weights, patterns.to(self.weights.device), self.locations)

    def load(self, path: Path) -> None:
        self.load_state_dict({"weights": torch.load(path, map_location="cpu", weights_only=True)})


def replay_batch(rules: Rules, replay: Replay, rng: Random, size: int) -> tuple:
    samples = [replay.sample(rng) for _ in range(size)]
    cells = torch.tensor([sample.stones for sample in samples], dtype=torch.uint8)
    turns = torch.tensor([sample.to_move for sample in samples], dtype=torch.uint8)
    relative = mover_cells(cells, turns)
    visits = torch.tensor([sample.visits for sample in samples], dtype=torch.float32)
    return rules.sparse_patterns(relative), cells == 0, visits / visits.sum(dim=1, keepdim=True)


def visit_loss(weights: torch.Tensor, batch: tuple) -> torch.Tensor:
    patterns, legal, visits = batch
    logits = logits_for(weights, patterns).masked_fill(~legal, torch.finfo(weights.dtype).min)
    return F.cross_entropy(logits, visits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--positions", default=100_000, type=int)
    parser.add_argument("--steps", default=600, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--vector", action="store_true")
    parser.add_argument("--init-scalar", type=Path)
    parser.add_argument("--learning-rate", default=0.025, type=float)
    args = parser.parse_args()
    if args.positions < 1 or args.steps < 1:
        parser.error("positions and steps must be positive")
    config = RunConfig.load(args.config)
    torch.set_num_threads(config.torch_threads)
    torch.manual_seed(args.seed)
    rounds = sorted(
        args.replay.glob("round-*/games.jsonl"),
        key=lambda path: int(path.parent.name[6:]),
    )
    if len(rounds) < 2:
        parser.error("the replay needs at least two complete rounds")
    holdout_path = rounds.pop()
    selected = []
    remaining = args.positions
    for path in reversed(rounds):
        selected.append(path)
        remaining -= json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))["positions"]
        if remaining <= 0:
            break
    replay = Replay(args.positions)
    for path in reversed(selected):
        replay.extend(read_samples(path))
    held_out = Replay(4096)
    held_out.extend(islice(read_samples(holdout_path), 4096))
    print(f"Replay: {len(replay):,} positions | holdout: {holdout_path.parent.name}, {len(held_out):,}")
    initial_policy = initial_weights(args.vector)
    if args.init_scalar is not None:
        source = torch.load(args.init_scalar, weights_only=True, map_location="cpu")
        if source.shape != (POLICY_WEIGHTS,):
            parser.error("init-scalar needs a scalar sparse Policy")
        initial_policy[:POLICY_WEIGHTS].copy_(source)
    weights = torch.nn.Parameter(initial_policy)
    optimizer = torch.optim.AdamW([weights], lr=args.learning_rate, weight_decay=0.001)
    rng = Random(args.seed)
    with Rules(config.rules_lib, 1) as rules:
        validation = [replay_batch(rules, held_out, Random(args.seed + i), 256) for i in range(8)]
        with torch.no_grad():
            initial = sum(visit_loss(weights, batch).item() for batch in validation) / len(validation)
        for step in range(1, args.steps + 1):
            loss = visit_loss(weights, replay_batch(rules, replay, rng, config.batch_size))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step == args.steps:
                print(f"Step {step}: policy loss {loss.item():.4f}", flush=True)
        with torch.no_grad():
            final = sum(visit_loss(weights, batch).item() for batch in validation) / len(validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights.detach(), args.output)
    print(f"Holdout policy loss {initial:.4f} -> {final:.4f} | saved {args.output}")


if __name__ == "__main__":
    main()
