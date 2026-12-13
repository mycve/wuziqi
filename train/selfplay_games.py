from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
import json
from multiprocessing.synchronize import Event
from pathlib import Path
from queue import Full
from random import Random
from time import perf_counter, process_time

import torch

from .forecast import Forecast
from .mcts import Mcts, SearchRoot
from .policy import network_weights, policy_from_weights
from .replay import Sample
from .rules import DRAW, LOSS, WIN, RootTarget, Rules
from .run_config import Exploration
from .value import value_from_weights


_worker_stop: Event | None = None
_completed_games = None
_published_weights = None
_worker_rules_sha256: str | None = None
STREAM_GAMES_PER_WORKER = 8


@dataclass(frozen=True, slots=True)
class Game:
    moves: list[int]
    outcome: str
    samples: list[Sample]
    opening_plies: int = 0
    source_round: int | None = None
    final_source_round: int | None = None
    targets: list[RootTarget] = field(default_factory=list)


def game_json(game: Game, cpu_seconds: float = 0.0, elapsed: float = 0.0) -> str:
    rows = [
        {"stones": s.stones, "to_move": s.to_move, "visits": s.visits, "wdl": s.wdl,
         "td": s.td, "pair": s.pair}
        for s in game.samples
    ]
    if game.targets:
        for row, target in zip(rows, game.targets, strict=True):
            row["root_q"] = target.score
            if target.candidates is not None:
                row["pair_q"] = target.candidates[2:]
    return json.dumps({
        "moves": game.moves, "outcome": game.outcome, "opening_plies": game.opening_plies,
        "source_round": game.source_round, "final_source_round": game.final_source_round,
        "selfplay_cpu_seconds": cpu_seconds,
        "selfplay_elapsed_seconds": elapsed,
        "samples": rows,
    }, separators=(",", ":"))


def write_games(path: Path, games: list[Game]) -> None:
    with path.open("w", encoding="utf-8") as records:
        for game in games:
            records.write(game_json(game) + "\n")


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
    root: SearchRoot
    opening_plies: int = 0
    records: list[tuple[bytes, int, tuple[int, ...], RootTarget]] = field(default_factory=list)
    source_round: int | None = None

    def finish(self, final_source_round: int | None = None) -> Game:
        outcome = self.root.position.outcome
        winner = {"black": 1, "white": 2, "draw": None}[outcome]
        samples = []
        td = None
        for stones, turn, visits, target in reversed(self.records):
            wdl = DRAW if winner is None else WIN if winner == turn else LOSS
            if td is None:
                td = 1 - wdl / 2
            pair = None
            if target.candidates is not None:
                better, worse, high, low = target.candidates
                pair = (better, worse, high - low)
            samples.append(Sample(tuple(stones), turn, visits, wdl, td, pair))
            # 上一手的目标来自当前局面，翻成另一方的得分率。末手只用终局。
            td = 1 - (0.25 * target.score + 0.75 * td)
        samples.reverse()
        return Game(self.root.moves, outcome, samples, self.opening_plies, self.source_round,
                    final_source_round, [record[3] for record in self.records])


def advance_games(mcts: Mcts, active: list[ActiveGame], simulations: int) -> None:
    roots = [game.root for game in active]
    for game, (move, visits, target) in zip(active, mcts.training_search(roots, simulations), strict=True):
        position = game.root.position
        game.records.append((position.stones, position.to_move, visits, target))
        game.root.moves.append(move)
    positions = mcts.rules.positions([(root.slot, root.moves) for root in roots])
    for game, position in zip(active, positions, strict=True):
        game.root.position = position


def collect_games(
    mcts: Mcts, seeds: list[int], simulations: int, deadline: float | None = None,
    openings: list[tuple[int, ...]] | None = None,
    stop: Event | None = None,
) -> list[Game]:
    mcts.prepare_inference()
    requests = [(slot, list(opening)) for slot, opening in enumerate(
        openings if openings is not None else [()] * len(seeds)
    )]
    active = [
        ActiveGame(SearchRoot(slot, position, Random(seed), moves), len(moves))
        for (slot, moves), seed, position in zip(requests, seeds, mcts.rules.positions(requests), strict=True)
    ]
    finished: dict[int, Game] = {}
    while active:
        if (stop is not None and stop.is_set()) or (deadline is not None and perf_counter() >= deadline):
            break
        advance_games(mcts, active, simulations)
        unfinished = []
        for game in active:
            if game.root.position.outcome == "live":
                unfinished.append(game)
            else:
                finished[game.root.slot] = game.finish()
        active = unfinished

    return [finished[number] for number in sorted(finished)]


class PublishedWeights:
    """An exact, versioned CPU snapshot shared by all self-play workers."""

    def __init__(self, version, policy, value) -> None:
        self.version = version
        self.policy = self._map(policy, lambda t: t.detach().cpu().clone().share_memory_())
        self.value = self._map(value, lambda t: t.detach().cpu().clone().share_memory_())

    @staticmethod
    def _map(weights, fn):
        return {name: fn(tensor) for name, tensor in weights.items()}

    @staticmethod
    def _copy(target, source) -> None:
        for name, tensor in target.items():
            tensor.copy_(source[name])

    def publish(self, index: int, policy, value) -> None:
        policy = self._map(policy, lambda t: t.detach().cpu())
        value = self._map(value, lambda t: t.detach().cpu())
        with self.version.get_lock():
            self._copy(self.policy, policy)
            self._copy(self.value, value)
            self.version.value = index

    def read_after(self, previous: int):
        with self.version.get_lock():
            index = self.version.value
            if index == previous:
                return None
            return index, self._map(self.policy, torch.clone), self._map(self.value, torch.clone)


def configure_worker(
    threads: int, stop: Event | None = None, completed=None, published=None,
    rules_sha256: str | None = None,
) -> None:
    global _worker_stop, _completed_games, _published_weights, _worker_rules_sha256
    _worker_stop = stop
    _completed_games = completed
    _published_weights = published
    _worker_rules_sha256 = rules_sha256
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def selfplay_weights(mcts: Mcts) -> bytes:
    stream = BytesIO()
    torch.save(network_weights(mcts.policy, mcts.value), stream)
    return stream.getvalue()


def inference_engine(rules: Rules, exploration: Exploration | None, policy_weights, value_weights) -> Mcts:
    value = value_from_weights(value_weights).eval()
    policy = value.tower if isinstance(value, Forecast) else policy_from_weights(policy_weights).eval()
    return Mcts(rules, policy, value, exploration)


def play_shard(
    rules_lib: Path, exploration: Exploration | None, checkpoint: bytes,
    seeds: list[int], simulations: int, deadline: float | None,
    openings: list[tuple[int, ...]] | None,
) -> tuple[list[Game], float]:
    started = process_time()
    policy_weights, value_weights = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
    with Rules(rules_lib, len(seeds), expected_sha256=_worker_rules_sha256) as rules:
        games = collect_games(
            inference_engine(rules, exploration, policy_weights, value_weights),
            seeds, simulations, deadline, openings, _worker_stop,
        )
    return games, process_time() - started


def stream_games(
    rules_lib: Path, exploration: Exploration, initial_round: int, recovered_games: int,
    worker: int, seed: int, simulations: int, opening_pool: list[tuple[int, ...]], fraction: float,
) -> None:
    assert _worker_stop is not None and _completed_games is not None and _published_weights is not None
    rng = Random(f"{seed}:stream:{initial_round}:{recovered_games}:{worker}")
    source = -1
    started = process_time()
    with Rules(rules_lib, STREAM_GAMES_PER_WORKER, expected_sha256=_worker_rules_sha256) as rules:
        active: list[ActiveGame] = []
        vacant = list(range(STREAM_GAMES_PER_WORKER))
        while not _worker_stop.is_set():
            fresh = _published_weights.read_after(source)
            if fresh is not None:
                source, policy, value = fresh
                engine = inference_engine(rules, exploration, policy, value)
                engine.prepare_inference()
            if vacant:
                requests = [
                    (slot, list(rng.choice(opening_pool)) if opening_pool and rng.random() < fraction else [])
                    for slot in vacant
                ]
                active.extend(
                    ActiveGame(SearchRoot(slot, position, Random(rng.getrandbits(64)), path),
                               len(path), source_round=source)
                    for (slot, path), position in zip(requests, rules.positions(requests), strict=True)
                )
                active.sort(key=lambda game: game.root.slot)
            advance_games(engine, active, simulations)
            unfinished = []
            vacant = []
            for game in active:
                if game.root.position.outcome == "live":
                    unfinished.append(game)
                    continue
                finished = game.finish(source)
                now = process_time()
                message = (finished, now - started)
                started = now
                while not _worker_stop.is_set():
                    try:
                        _completed_games.put(message, timeout=0.25)
                        break
                    except Full:
                        pass
                vacant.append(game.root.slot)
            active = unfinished


def collect_parallel_games(
    executor: ProcessPoolExecutor, mcts: Mcts, rules_lib: Path,
    seeds: list[int], simulations: int, workers: int, deadline: float | None = None,
    openings: list[tuple[int, ...]] | None = None,
) -> tuple[list[Game], float]:
    workers = min(workers, len(seeds))
    if workers == 0:
        return [], 0.0
    checkpoint = selfplay_weights(mcts)
    jobs = []
    for worker in range(workers):
        start = worker * len(seeds) // workers
        stop = (worker + 1) * len(seeds) // workers
        jobs.append(executor.submit(
            play_shard, rules_lib, mcts.exploration, checkpoint, seeds[start:stop], simulations,
            deadline, openings[start:stop] if openings is not None else None,
        ))
    games = []
    cpu = 0.0
    for job in jobs:
        shard, shard_cpu = job.result()
        games.extend(shard)
        cpu += shard_cpu
    return games, cpu
