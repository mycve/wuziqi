from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import asdict, dataclass, field
from io import BytesIO
import json
from multiprocessing.synchronize import Event
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch

from .mcts import Mcts, SearchRoot
from .policy import policy_from_weights
from .replay import Sample
from .rules import DRAW, LOSS, WIN, Rules
from .run_config import Exploration
from .value import value_from_weights


_worker_stop: Event | None = None


@dataclass(frozen=True, slots=True)
class Game:
    moves: list[int]
    outcome: str
    samples: list[Sample]
    opening_plies: int = 0


def write_games(path: Path, games: list[Game]) -> None:
    with path.open("w", encoding="utf-8") as records:
        for game in games:
            records.write(json.dumps(asdict(game), separators=(",", ":")) + "\n")


def summarize_games(games: list[Game]) -> dict[str, int | float]:
    lengths = [len(game.moves) for game in games]
    outcomes = Counter(game.outcome for game in games)
    return {
        "games": len(games),
        "seeded_opening_games": sum(game.opening_plies > 0 for game in games),
        "average_game_plies": sum(lengths) / len(lengths),
        "min_game_plies": min(lengths),
        "max_game_plies": max(lengths),
        "black_wins": outcomes["black"],
        "white_wins": outcomes["white"],
        "draws": outcomes["draw"],
        "positions": sum(len(game.samples) for game in games),
    }


@dataclass(slots=True)
class ActiveGame:
    number: int
    root: SearchRoot
    opening_plies: int = 0
    records: list[tuple[bytes, int, tuple[int, ...]]] = field(default_factory=list)

    def finish(self) -> Game:
        outcome = self.root.position.outcome
        winner = {"black": 1, "white": 2, "draw": None}[outcome]
        samples = [
            Sample(
                tuple(stones), turn, visits,
                DRAW if winner is None else WIN if winner == turn else LOSS,
            )
            for stones, turn, visits in self.records
        ]
        return Game(self.root.moves, outcome, samples, self.opening_plies)


def collect_games(
    mcts: Mcts, seeds: list[int], simulations: int, parallel_games: int, deadline: float | None = None,
    openings: list[tuple[int, ...]] | None = None,
    stop: Event | None = None,
) -> list[Game]:
    mcts.prepare_policy()
    waiting = iter(enumerate(zip(seeds, openings if openings is not None else [()] * len(seeds), strict=True)))
    active: dict[int, ActiveGame] = {}
    finished: dict[int, Game] = {}

    def refill(slots: range | list[int]) -> None:
        assignments = list(zip(slots, waiting))
        requests = [(slot, list(opening)) for slot, (_, (_, opening)) in assignments]
        positions = mcts.rules.positions(requests)
        for (_, (number, (seed, _))), (slot, moves), position in zip(assignments, requests, positions, strict=True):
            active[slot] = ActiveGame(number, SearchRoot(slot, position, Random(seed), moves), len(moves))

    refill(range(parallel_games))
    while active:
        if (stop is not None and stop.is_set()) or (deadline is not None and perf_counter() >= deadline):
            break
        playing = list(active.values())
        roots = [game.root for game in playing]
        decisions = mcts.search(roots, simulations)
        for game, (move, visits) in zip(playing, decisions, strict=True):
            position = game.root.position
            game.records.append((position.stones, position.to_move, visits))
            game.root.moves.append(move)
        positions = mcts.rules.positions([(root.slot, root.moves) for root in roots])
        freed = []
        for game, position in zip(playing, positions, strict=True):
            game.root.position = position
            if position.outcome != "live":
                finished[game.number] = game.finish()
                del active[game.root.slot]
                freed.append(game.root.slot)
        refill(freed)

    return [finished[number] for number in sorted(finished)]


def configure_worker(threads: int, stop: Event | None = None) -> None:
    global _worker_stop
    _worker_stop = stop
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def play_shard(
    rules_lib: Path, exploration: Exploration | None, checkpoint: bytes,
    seeds: list[int], simulations: int, slots: int, deadline: float | None,
    openings: list[tuple[int, ...]] | None,
) -> tuple[list[Game], float]:
    started = process_time()
    policy_weights, value_weights = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
    sparse_weights = policy_weights if isinstance(policy_weights, torch.Tensor) else None
    policy = policy_from_weights(policy_weights).eval() if sparse_weights is None else None
    value = value_from_weights(value_weights).eval()
    with Rules(rules_lib, slots) as rules:
        games = collect_games(
            Mcts(rules, policy, value, exploration, sparse_weights=sparse_weights),
            seeds, simulations, slots, deadline, openings, _worker_stop,
        )
    return games, process_time() - started


def collect_parallel_games(
    executor: ProcessPoolExecutor, mcts: Mcts, rules_lib: Path,
    seeds: list[int], simulations: int, slots: int, workers: int, deadline: float | None = None,
    openings: list[tuple[int, ...]] | None = None,
) -> tuple[list[Game], float]:
    workers = min(workers, slots, len(seeds))
    if workers == 0:
        return [], 0.0
    stream = BytesIO()
    policy_weights = mcts.policy.state_dict() if mcts.policy is not None else mcts.sparse_weights
    torch.save((policy_weights, mcts.value.state_dict()), stream)
    checkpoint = stream.getvalue()
    jobs = []
    for worker in range(workers):
        start = worker * len(seeds) // workers
        stop = (worker + 1) * len(seeds) // workers
        shard_slots = ((worker + 1) * slots // workers) - (worker * slots // workers)
        jobs.append(executor.submit(
            play_shard, rules_lib, mcts.exploration, checkpoint, seeds[start:stop], simulations, shard_slots,
            deadline, openings[start:stop] if openings is not None else None,
        ))
    games = []
    cpu = 0.0
    for job in jobs:
        shard, shard_cpu = job.result()
        games.extend(shard)
        cpu += shard_cpu
    return games, cpu
