"""Evaluate a candidate with paired games and independently proved regret."""

import argparse
import ctypes as c
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from os import link
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .evaluate import load_engine, opening_pairs, paired_openings, paired_score_interval, play_matches, summarize
from .mcts import Mcts, SearchRoot
from .rules import CELL_COUNT, Position, Rules
from .run_config import RunConfig
from .value import value_path


# Integer half-points in the current player's perspective.
UNKNOWN = (0, 2)
WDL = ("loss", "draw", "win")
DEFAULT_POSITIONS = Path(__file__).with_name("strength_positions.json")


@dataclass(frozen=True, slots=True)
class Certificate:
    score: int | None
    method: str
    first_move: int | None = None

    def bounds(self) -> tuple[int, int]:
        return UNKNOWN if self.score is None else (self.score, self.score)

    def report(self) -> dict:
        return {"outcome": None if self.score is None else WDL[self.score],
                "method": self.method, "first_move": self.first_move}


class Proofs:
    def __init__(self, rules: Rules, nodes: int, micros: int) -> None:
        self.rules = rules
        self.nodes = nodes
        self.micros = micros
        self.cache: dict[bytes, Certificate] = {}

    def position(self, moves: list[int]) -> Position:
        position, = self.rules.positions([(0, moves)])
        return position

    def prove(self, moves: list[int], position: Position) -> Certificate:
        result = position.result()
        if result is not None:
            return Certificate(2 - result, "terminal")
        key = position.stones
        if key in self.cache:
            return self.cache[key]
        if key.count(0) <= 4:
            best = 0
            for move, stone in enumerate(key):
                if stone == 0:
                    child_moves = [*moves, move]
                    child = self.prove(child_moves, self.position(child_moves))
                    assert child.score is not None
                    best = max(best, 2 - child.score)
                    if best == 2:
                        break
            proof = Certificate(best, "exhaustive_endgame")
        else:
            review = self.rules.review_vct(moves, nodes=self.nodes, micros=self.micros)
            proof = (
                Certificate(2, "verified_vct", review.first_move)
                if review.verified_plies is not None and review.first_move is not None
                else Certificate(None, "unresolved")
            )
        self.cache[key] = proof
        return proof

    def action(self, moves: list[int], move: int, root: Certificate) -> Certificate:
        if root.score == 0:
            return Certificate(0, root.method)
        if root.first_move == move:
            return root
        child_moves = [*moves, move]
        child = self.prove(child_moves, self.position(child_moves))
        return Certificate(None if child.score is None else 2 - child.score, child.method)


def regret_bounds(best: tuple[int, int], action: tuple[int, int]) -> tuple[float, float]:
    return max(0, best[0] - action[1]) / 2, (best[1] - action[0]) / 2


def compare_actions(old_move: int, new_move: int, old: Certificate, new: Certificate) -> str:
    if old_move == new_move:
        return "same_action"
    old_lo, old_hi = old.bounds()
    new_lo, new_hi = new.bounds()
    if new_hi < old_lo:
        return "regression"
    if new_lo >= old_hi:
        return "no_regression"
    return "unresolved"


def load_positions(path: Path) -> list[tuple[str, list[int]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("positions must be a nonempty JSON array of objects with id and moves")
    seen_ids = set()
    seen_boards = set()
    positions = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "moves"}:
            raise ValueError("each position must contain id and moves")
        name, moves = row["id"], row["moves"]
        if not isinstance(name, str) or not name.strip() or name in seen_ids:
            raise ValueError("position IDs must be unique nonempty strings")
        if (not isinstance(moves, list) or len(moves) >= CELL_COUNT
                or any(type(move) is not int or not 0 <= move < CELL_COUNT for move in moves)
                or len(set(moves)) != len(moves)):
            raise ValueError(f"invalid moves in position {name}")
        board = (frozenset(moves[::2]), frozenset(moves[1::2]))
        if board in seen_boards:
            raise ValueError(f"duplicate board in position {name}")
        seen_ids.add(name)
        seen_boards.add(board)
        positions.append((name, moves))
    return positions


@torch.inference_mode()
def value_metrics(engine: Mcts, positions: list[Position], scores: list[int]) -> dict:
    if not scores:
        return {"positions": 0, "wdl_counts": dict.fromkeys(WDL, 0), "nll": None, "brier": None}
    stones = torch.tensor([list(p.stones) for p in positions], dtype=torch.uint8)
    turns = torch.tensor([p.to_move for p in positions])
    targets = torch.tensor([2 - score for score in scores])
    logits = engine.value_forward(engine.value.encode(stones, turns))
    probabilities = logits.softmax(1)
    nll = F.cross_entropy(logits, targets)
    brier = (probabilities - F.one_hot(targets, num_classes=3)).square().sum(1).mean()
    if not torch.isfinite(nll) or not torch.isfinite(brier):
        raise ValueError("Value produced non-finite evaluation scores")
    return {
        "positions": len(scores), "wdl_counts": {name: scores.count(i) for i, name in enumerate(WDL)},
        "nll": nll.item(), "brier": brier.item(),
    }


def summarize_regret(rows: list[dict], side: str) -> dict:
    bounds = [row[side]["regret_bounds"] for row in rows]
    exact = [lo for lo, hi in bounds if lo == hi]
    return {
        "exact_positions": len(exact), "coverage": len(exact) / len(rows),
        "mean_exact_regret": mean(exact) if exact else None,
        "mean_regret_bounds": [mean(lo for lo, _ in bounds), mean(hi for _, hi in bounds)],
    }


def tactical_report(
    old: Mcts, new: Mcts, proofs: Proofs, cases: list[tuple[str, list[int]]],
    batch_size: int, simulations: int,
) -> dict:
    prepared = []
    for name, moves in cases:
        position = proofs.position(moves)
        if position.outcome != "live":
            raise ValueError(f"tactical fixture {name} is terminal")
        prepared.append((name, moves, position, proofs.prove(moves, position)))
    old.prepare_inference()
    new.prepare_inference()
    rows = []
    certified_positions: list[Position] = []
    scores: list[int] = []
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start:start + batch_size]
        requests = [(slot, moves) for slot, (_, moves, _, _) in enumerate(batch)]
        decisions = []
        for engine in (old, new):
            positions = engine.rules.positions(requests)
            roots = [SearchRoot(slot, pos, Random(0), moves) for (slot, moves), pos in zip(requests, positions, strict=True)]
            decisions.append(engine.search(roots, simulations))
        for (name, moves, position, root), (old_move, _), (new_move, _) in zip(batch, *decisions, strict=True):
            if any(not 0 <= move < CELL_COUNT or position.stones[move] for move in (old_move, new_move)):
                raise ValueError(f"engine returned an illegal move for fixture {name}")
            a = proofs.action(moves, old_move, root)
            b = a if old_move == new_move else proofs.action(moves, new_move, root)
            if root.score is not None and root.score < max(a.bounds()[0], b.bounds()[0]):
                raise ValueError(f"contradictory certificates for fixture {name}")
            if root.score is not None:
                certified_positions.append(position)
                scores.append(root.score)
            best = (max(root.bounds()[0], a.bounds()[0], b.bounds()[0]), root.bounds()[1])
            rows.append({
                "id": name, "moves": moves, "root_proof": root.report(),
                "optimal_bounds": [p / 2 for p in best],
                "old": {"move": old_move, "proof": a.report(), "regret_bounds": regret_bounds(best, a.bounds())},
                "new": {"move": new_move, "proof": b.report(), "regret_bounds": regret_bounds(best, b.bounds())},
                "comparison": compare_actions(old_move, new_move, a, b),
            })
    return {
        "positions": len(rows), "certified_optima": len(scores), "proof_coverage": len(scores) / len(rows),
        "old": summarize_regret(rows, "old"), "new": summarize_regret(rows, "new"),
        "value": {"old": value_metrics(old, certified_positions, scores), "new": value_metrics(new, certified_positions, scores)},
        "fixtures": rows,
    }


def promotion(
    lower: float, upper: float, target: float, tactics: dict, *,
    alpha_beta_interval: tuple[float, float] | None = None,
) -> dict:
    fixtures = tactics["fixtures"]
    regressions = [row["id"] for row in fixtures if row["comparison"] == "regression"]
    unresolved = [
        row["id"] for row in fixtures
        if row["root_proof"]["outcome"] is not None and row["comparison"] == "unresolved"
    ]
    if alpha_beta_interval is not None:
        lower = min(lower, alpha_beta_interval[0])
        upper = min(upper, alpha_beta_interval[1])
    if regressions or upper < target:
        decision = "reject"
    elif lower > target and tactics["certified_optima"] and not unresolved:
        decision = "promote"
    else:
        decision = "inconclusive"
    return {"decision": decision, "target_score": target,
            "confirmed_regressions": regressions, "unresolved_certified_fixtures": unresolved}


def checkpoint_info(path: Path) -> dict:
    value = value_path(path)
    policy = value.with_name("policy.pt")
    files = (value, policy) if value.name == "value.pt" and policy.is_file() else (value,)
    return {"path": str(path.resolve()), "sha256": {
        file.name: sha256(file.read_bytes()).hexdigest() for file in files
    }}


class AlphaBetaPair(c.Structure):
    _fields_ = [("black", c.c_int8), ("white", c.c_int8)]


def alpha_beta_arena(
    library: Path, old: Path, new: Path, openings: list[tuple[int, int]],
    time_ms: int, workers: int, seed: int,
) -> dict:
    play = c.CDLL(str(library.resolve())).wuziqi_arena
    opening_type = c.c_uint8 * 2
    play.argtypes = (
        c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t, c.POINTER(opening_type),
        c.POINTER(AlphaBetaPair), c.c_uint32, c.c_uint32, c.c_uint32,
    )
    play.restype = c.c_bool
    reference = value_path(old).read_bytes()
    candidate = value_path(new).read_bytes()
    starts = (opening_type * len(openings))(*(opening_type(*opening) for opening in openings))
    results = (AlphaBetaPair * len(openings))()
    if not play(candidate, len(candidate), reference, len(reference), starts, results,
                len(openings), time_ms, workers):
        raise ValueError("Alpha-Beta arena could not use the supplied Value checkpoints or openings")
    paired = [(result.black, result.white) for result in results]
    scores = [score for pair in paired for score in pair]
    return {
        "time_ms_per_move": time_ms, "workers": min(workers, len(openings)), "games": len(scores),
        "wins": scores.count(1), "draws": scores.count(0), "losses": scores.count(-1),
        "score_rate": (1 + mean(scores)) / 2,
        "paired_credible_interval_95": paired_score_interval(paired, 0.975, seed),
        "openings": openings, "paired_results": paired,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="固定开局换色对弈，检查已证后悔值与 Value")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--parallel-games", type=int, default=16)
    parser.add_argument("--alpha-beta-ms", type=int, help="同时用 Alpha–Beta 评测 Value 的单步毫秒预算")
    parser.add_argument("--alpha-beta-workers", type=int, default=1)
    parser.add_argument("--proof-nodes", type=int, default=20_000)
    parser.add_argument("--proof-micros", type=int, default=30_000)
    parser.add_argument("--target-score", type=float, default=0.5)
    parser.add_argument("--require-promotion", action="store_true", help="非晋级结论时返回退出码 1")
    args = parser.parse_args()
    if args.pairs < 2 or args.parallel_games < 1:
        parser.error("pairs must be at least 2 and parallel games must be positive")
    if not 0.5 <= args.target_score < 1:
        parser.error("target score must be in [0.5, 1)")
    if not all(0 < v <= 2**32 - 1 for v in (args.proof_nodes, args.proof_micros)):
        parser.error("proof budgets must be positive 32-bit integers")
    if args.alpha_beta_ms is not None and not all(
        0 < v <= 2**32 - 1 for v in (args.alpha_beta_ms, args.alpha_beta_workers)
    ):
        parser.error("Alpha-Beta budget and workers must be positive 32-bit integers")
    if args.output.exists():
        parser.error(f"report already exists: {args.output}")
    try:
        config = RunConfig.load(args.config)
        openings = opening_pairs(args.pairs, config.seed)
        fixtures = paired_openings(openings)
        cases = load_positions(args.positions)
        old_info, new_info = checkpoint_info(args.old), checkpoint_info(args.new)
        if not config.rules_lib.is_file():
            raise ValueError("Rust rules library missing; run cargo build --release -p wuziqi-rules")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    torch.set_num_threads(config.torch_threads)
    parallel = min(args.parallel_games, max(len(fixtures), len(cases)))
    with (Rules(config.rules_lib, parallel) as old_rules,
          Rules(config.rules_lib, parallel) as new_rules,
          Rules(config.rules_lib, 1) as proof_rules):
        old = load_engine(old_rules, args.old, exploration=config.exploration)
        new = load_engine(new_rules, args.new, exploration=config.exploration)
        tactics = tactical_report(old, new, Proofs(proof_rules, args.proof_nodes, args.proof_micros),
                                  cases, parallel, config.simulations)
        matches = play_matches(old, new, fixtures, parallel, simulations=config.simulations)
    scores = {"wins": 1, "draws": 0, "losses": -1}
    paired = [(scores[black.result()], scores[white.result()])
              for black, white in zip(matches[::2], matches[1::2], strict=True)]
    interval = paired_score_interval(paired, 0.975, config.seed)
    arena = {**summarize(matches), "paired_credible_interval_95": interval}
    report = {
        "old": old_info, "new": new_info, "pairs": args.pairs, "opening_seed": config.seed,
        "simulations_per_move": config.simulations,
        "exploration": asdict(new.exploration), "positions_file": str(args.positions.resolve()),
        "proof_budget": {"nodes_per_phase": args.proof_nodes, "micros_per_phase": args.proof_micros},
        "arena": arena, "tactics": tactics,
        "matches": [{**asdict(match), "new_result": match.result()} for match in matches],
    }
    alpha_beta_interval = None
    if args.alpha_beta_ms is not None:
        try:
            native = alpha_beta_arena(config.rules_lib, args.old, args.new, openings,
                                      args.alpha_beta_ms, args.alpha_beta_workers, config.seed)
        except (OSError, ValueError, AttributeError) as error:
            parser.error(str(error))
        report["alpha_beta"] = native
        alpha_beta_interval = native["paired_credible_interval_95"]
    report["promotion"] = promotion(*interval, args.target_score, tactics, alpha_beta_interval=alpha_beta_interval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "report.json"
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        link(staged, args.output)
    summary = {key: report[key] for key in ("arena", "alpha_beta", "promotion") if key in report}
    if "alpha_beta" in summary:
        summary["alpha_beta"] = {key: value for key, value in summary["alpha_beta"].items()
                                 if key not in ("openings", "paired_results")}
    print(json.dumps({**summary, "report": str(args.output)}, ensure_ascii=False, indent=2))
    return int(args.require_promotion and report["promotion"]["decision"] != "promote")


if __name__ == "__main__":
    raise SystemExit(main())
