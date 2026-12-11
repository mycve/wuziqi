import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
import json
from tempfile import TemporaryDirectory

import torch

from .mcts import Mcts, SearchRoot
from .policy import policy_from_weights
from .rules import Rules, SYMMETRIES
from .run_config import Exploration, RunConfig
from .value import SIZE, load_value

SIMULATIONS = 128
_MIDDLE = range(SIZE // 2 - 2, SIZE // 2 + 3)
_CENTRAL = [row * SIZE + col for row in _MIDDLE for col in _MIDDLE]
CENTRAL_OPENINGS = tuple((black, white) for black in _CENTRAL for white in _CENTRAL if black != white)


@dataclass(frozen=True, slots=True)
class Fixture:
    pair: int
    opening: tuple[int, ...]
    new_color: str

    @property
    def new_player(self) -> int:
        return 1 if self.new_color == "black" else 2


@dataclass(frozen=True, slots=True)
class Match:
    fixture: Fixture
    moves: list[int]
    outcome: str

    def result(self) -> str:
        if self.outcome == "draw":
            return "draws"
        return "wins" if self.outcome == self.fixture.new_color else "losses"


def fixtures_for(pairs: int, seed: int) -> list[Fixture]:
    if not 1 <= pairs <= len(CENTRAL_OPENINGS):
        raise ValueError(f"pairs must be between 1 and {len(CENTRAL_OPENINGS)}")
    chosen = Random(f"{seed}:evaluation-openings").sample(CENTRAL_OPENINGS, pairs)
    return paired_openings(chosen)


def opening_pairs(count: int, seed: int) -> list[tuple[int, int]]:
    candidates = list(CENTRAL_OPENINGS)
    Random(f"{seed}:arena-openings").shuffle(candidates)
    seen = set()
    openings = []
    for black, white in candidates:
        representative = min((mapping[black], mapping[white]) for mapping in SYMMETRIES)
        if representative not in seen:
            seen.add(representative)
            openings.append((black, white))
            if len(openings) == count:
                return openings
    raise ValueError(f"pairs must be between 1 and {len(openings)} distinct opening symmetries")


def paired_score_interval(results: list[tuple[int, int]], confidence: float, seed: int) -> tuple[float, float]:
    # One observation is the score across both colors of a single opening.
    counts = [0] * 5
    for black, white in results:
        counts[black + white + 2] += 1
    rng = Random(seed)
    estimates = []
    for _ in range(8192):
        # Jeffreys smoothing also covers pairs with no decisive games.
        masses = [rng.gammavariate(count + 0.5, 1) for count in counts]
        estimates.append(sum(index * mass for index, mass in enumerate(masses)) / (4 * sum(masses)))
    estimates.sort()
    last = len(estimates) - 1
    return estimates[int((1 - confidence) * last)], estimates[int(confidence * last)]


def paired_openings(openings: list[tuple[int, ...]]) -> list[Fixture]:
    if not openings or any(
        len(opening) != 2 or opening[0] == opening[1] or
        any(type(cell) is not int or not 0 <= cell < SIZE * SIZE for cell in opening)
        for opening in openings
    ) or len(set(openings)) != len(openings):
        raise ValueError("openings must be unique legal pairs of cells")
    return [
        Fixture(pair, opening, color)
        for pair, opening in enumerate(openings, start=1)
        for color in ("black", "white")
    ]


def play_matches(
    old: Mcts, new: Mcts, fixtures: list[Fixture], parallel_games: int, *, simulations: int = SIMULATIONS,
) -> list[Match]:
    old.prepare_inference()
    new.prepare_inference()
    rules = new.rules
    waiting = iter(enumerate(fixtures))
    active: dict[int, tuple[int, Fixture, SearchRoot]] = {}
    finished: dict[int, Match] = {}

    def refill(slots: range | list[int]) -> None:
        assignments = [
            (slot, number, fixture, list(fixture.opening))
            for slot, (number, fixture) in zip(slots, waiting)
        ]
        positions = rules.positions([(slot, moves) for slot, _, _, moves in assignments])
        for (slot, number, fixture, moves), position in zip(assignments, positions, strict=True):
            active[slot] = number, fixture, SearchRoot(slot, position, Random(0), moves)

    refill(range(parallel_games))
    while active:
        group = list(active.values())
        new_turns, old_turns = [], []
        for _, fixture, root in group:
            (new_turns if root.position.to_move == fixture.new_player else old_turns).append(root)
        for engine, turns in ((new, new_turns), (old, old_turns)):
            if turns:
                if engine.rules is not rules:
                    positions = engine.rules.positions([(root.slot, root.moves) for root in turns])
                    for root, position in zip(turns, positions, strict=True):
                        root.position = position
                decisions = engine.search(turns, simulations)
                for root, (move, _) in zip(turns, decisions, strict=True):
                    root.moves.append(move)
        positions = rules.positions([(root.slot, root.moves) for _, _, root in group])
        freed = []
        for (number, fixture, root), position in zip(group, positions, strict=True):
            root.position = position
            if position.outcome != "live":
                finished[number] = Match(fixture, root.moves, position.outcome)
                del active[root.slot]
                freed.append(root.slot)
        refill(freed)
    return [finished[number] for number in range(len(fixtures))]


def summarize(matches: list[Match]) -> dict:
    def count(games: list[Match]) -> dict:
        tally = Counter(game.result() for game in games)
        wins, draws, losses = (tally[result] for result in ("wins", "draws", "losses"))
        games_played = len(games)
        return {
            "games": games_played,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": wins / games_played,
            "score_rate": (wins + 0.5 * draws) / games_played,
        }

    results = count(matches)
    results["by_color"] = {
        color: count([match for match in matches if match.fixture.new_color == color])
        for color in ("black", "white")
    }
    return results


def load_engine(rules: Rules, checkpoint: Path, *, exploration: Exploration | None = None) -> Mcts:
    weights = torch.load(checkpoint / "policy.pt", map_location="cpu", weights_only=True)
    value = load_value(checkpoint / "value.pt").eval()
    if isinstance(weights, torch.Tensor):
        return Mcts(rules, None, value, exploration, sparse_weights=weights, deterministic=True)
    return Mcts(rules, policy_from_weights(weights).eval(), value, exploration, deterministic=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a paired, color-swapped MCTS evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True, help="new checkpoint directory")
    parser.add_argument("--old", type=Path, required=True, help="old checkpoint directory")
    parser.add_argument("--pairs", type=int, default=16, help="number of distinct openings")
    parser.add_argument("--parallel-games", type=int, default=16, help="number of concurrent evaluation games")
    parser.add_argument("--output", type=Path, required=True, help="evaluation report JSON")
    args = parser.parse_args()
    if args.parallel_games < 1:
        parser.error("--parallel-games must be positive")
    try:
        config = RunConfig.load(args.config)
        fixtures = fixtures_for(args.pairs, config.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.output.exists():
        parser.error(f"report already exists: {args.output}")
    if not config.rules_lib.is_file():
        parser.error("Rust rules library missing; run cargo build --release -p wuziqi-rules or set rules_lib")
    for checkpoint in (args.old, args.new):
        for filename in ("policy.pt", "value.pt"):
            if not (checkpoint / filename).is_file():
                parser.error(f"checkpoint is missing {filename}: {checkpoint}")

    torch.set_num_threads(config.torch_threads)
    parallel = min(args.parallel_games, len(fixtures))
    with Rules(config.rules_lib, parallel) as old_rules, Rules(config.rules_lib, parallel) as new_rules:
        old = load_engine(old_rules, args.old, exploration=config.exploration)
        new = load_engine(new_rules, args.new, exploration=config.exploration)
        matches = play_matches(old, new, fixtures, parallel, simulations=config.simulations)

    search_parameters = {
        name: getattr(config.exploration, name)
        for name in (
            "cpuct", "cpuct_log", "cpuct_base", "cpuct_visit_offset", "fpu_reduction", "root_fpu_reduction",
            "nn_policy_temperature", "root_temperature", "root_temperature_final", "temperature_halflife_19x19",
        )
    }

    report = {
        "old_checkpoint": str(args.old.resolve()),
        "new_checkpoint": str(args.new.resolve()),
        "pairs": args.pairs,
        "opening_seed": config.seed,
        "simulations_per_move": config.simulations,
        "search_parameters": search_parameters,
        "temperature": 0,
        "dirichlet_fraction": 0,
        **summarize(matches),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "report.json"
        records = [{**asdict(match), "new_result": match.result()} for match in matches]
        staged.write_text(json.dumps({**report, "matches": records}, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
