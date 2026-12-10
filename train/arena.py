import ctypes as c
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .evaluate import CENTRAL_OPENINGS
from .rules import SYMMETRIES
from .run_config import ArenaConfig


class PairResult(c.Structure):
    _fields_ = [("candidate_black", c.c_int8), ("candidate_white", c.c_int8)]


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
    raise ValueError(f"arena.max_pairs exceeds {len(openings)} distinct opening symmetries")


@dataclass(frozen=True, slots=True)
class Assessment:
    score: float
    lower: float
    upper: float
    decision: str
    wins: int
    draws: int
    losses: int


def assess(results: list[tuple[int, int]], config: ArenaConfig, seed: int) -> Assessment:
    # One observation is the score across both colors of a single opening.
    counts = [0] * 5
    flat = []
    for black, white in results:
        counts[black + white + 2] += 1
        flat.extend((black, white))
    score = sum(index * count for index, count in enumerate(counts)) / (4 * len(results))
    rng = Random(seed)
    estimates = []
    for _ in range(8192):
        # Jeffreys smoothing keeps unseen results in the posterior, including all-draw samples.
        masses = [rng.gammavariate(count + 0.5, 1) for count in counts]
        estimates.append(sum(index * mass for index, mass in enumerate(masses)) / (4 * sum(masses)))
    estimates.sort()
    lower = estimates[int((1 - config.confidence) * (len(estimates) - 1))]
    upper = estimates[int(config.confidence * (len(estimates) - 1))]
    if lower > config.target_score:
        decision = "above_target"
    elif upper < config.target_score:
        decision = "below_target"
    else:
        decision = "inconclusive"
    return Assessment(score, lower, upper, decision, flat.count(1), flat.count(0), flat.count(-1))


@dataclass(frozen=True, slots=True)
class ArenaResult:
    openings: list[tuple[int, int]]
    pair_results: list[tuple[int, int]]
    assessment: Assessment
    seed: int
    time_ms: int


@dataclass(frozen=True, slots=True)
class ArenaRound:
    config: ArenaConfig
    reference_round: int | None
    stale_rounds: int
    decision: str
    result: ArenaResult | None


class Arena:
    def __init__(self, library: Path, config: ArenaConfig) -> None:
        self.config = config
        opening_pairs(config.max_pairs, 0)
        try:
            lib = c.CDLL(str(library.resolve()))
            native = lib.wuziqi_arena
        except (OSError, AttributeError) as error:
            raise RuntimeError("rebuild the Rust arena with cargo build --release -p wuziqi-rules") from error
        native.argtypes = (
            c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t, c.POINTER(c.c_uint8 * 2),
            c.POINTER(PairResult), c.c_uint32, c.c_uint32, c.c_uint32,
        )
        native.restype = c.c_bool
        self._native = native

    def _play(
        self, candidate: bytes, reference: bytes, openings: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        count = len(openings)
        starts = ((c.c_uint8 * 2) * count)(*((c.c_uint8 * 2)(*opening) for opening in openings))
        results = (PairResult * count)()
        if not self._native(
            candidate, len(candidate), reference, len(reference), starts, results, count,
            self.config.time_ms, min(count, self.config.workers),
        ):
            raise RuntimeError("Rust Alpha-Beta arena rejected the weights or openings")
        return [(pair.candidate_black, pair.candidate_white) for pair in results]

    def evaluate(self, candidate: Path, reference: Path, seed: int) -> ArenaResult:
        openings = opening_pairs(self.config.max_pairs, seed)
        first = self.config.pairs
        weights = candidate.read_bytes(), reference.read_bytes()
        results = self._play(*weights, openings[:first])
        assessment = assess(results, self.config, seed)
        if assessment.decision == "inconclusive" and first < len(openings):
            results.extend(self._play(*weights, openings[first:]))
            assessment = assess(results, self.config, seed)
        return ArenaResult(openings[:len(results)], results, assessment, seed, self.config.time_ms)


@dataclass(slots=True)
class ArenaProgress:
    stale_rounds: int = 0

    def observe(self, reference_round: int | None, result: ArenaResult | None, config: ArenaConfig) -> ArenaRound:
        decision = result.assessment.decision if result is not None else "pending_history"
        self.stale_rounds = self.stale_rounds + 1 if decision == "below_target" else 0
        return ArenaRound(config, reference_round, self.stale_rounds, decision, result)
