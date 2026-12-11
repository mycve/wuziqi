import ctypes as c
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import get_ident

import torch

from .value import SIZE, THREAT_FEATURE_COUNT, WINDOWS

CELL_COUNT = SIZE * SIZE
VALUE_WINDOW_COUNT = len(WINDOWS)
EVALUATION_WIDTH = CELL_COUNT + 3
WIN, DRAW, LOSS = range(3)
OUTCOMES = ("live", "black", "white", "draw")
ABI_VERSION = 14
NO_LOSS_PROVEN, FORCED_LOSS, PROOF_EXHAUSTED = range(3)
POLICY_WEIGHTS = (1 << 16) + ((SIZE + 1) // 2) ** 2
POLICY_EMBEDDING = 8
VECTOR_POLICY_WEIGHTS = POLICY_WEIGHTS + ((1 << 16) + 2) * POLICY_EMBEDDING


def _symmetries() -> list[tuple[int, ...]]:
    current = tuple(range(CELL_COUNT))
    transformations = []
    for _ in range(4):
        rows = [current[row : row + SIZE] for row in range(0, CELL_COUNT, SIZE)]
        transformations.append(current)
        transformations.append(tuple(index for row in rows for index in reversed(row)))
        current = tuple(index for column in zip(*rows, strict=True) for index in reversed(column))
    return transformations


SYMMETRIES = _symmetries()


def rules_library(directory: Path) -> Path:
    if sys.platform == "win32":
        return directory / "wuziqi_rules.dll"
    if sys.platform == "darwin":
        return directory / "libwuziqi_rules.dylib"
    return directory / "libwuziqi_rules.so"


class RulePath(c.Structure):
    _fields_ = [("slot", c.c_uint32), ("length", c.c_uint32), ("moves", c.c_uint8 * CELL_COUNT)]


class RulePosition(c.Structure):
    _fields_ = [
        ("cells", c.c_uint8 * CELL_COUNT),
        ("outcome", c.c_uint8),
        ("to_move", c.c_uint8),
        ("required_block", c.c_uint8),
        ("codes", c.c_int32 * VALUE_WINDOW_COUNT),
        ("priors", c.c_float * CELL_COUNT),
        ("threats", c.c_uint8 * THREAT_FEATURE_COUNT),
    ]


class NativeVctResult(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in (
        "action", "candidate_plies", "verified_plies", "search_nodes", "verification_nodes",
    )]


@dataclass(frozen=True, slots=True)
class VctReview:
    first_move: int | None
    candidate_plies: int | None
    verified_plies: int | None
    search_nodes: int
    verification_nodes: int


@dataclass(frozen=True, slots=True)
class Position:
    stones: bytes
    to_move: int
    outcome: str
    value_codes: bytes | None = None
    sparse_priors: bytes | None = None
    required_block: int | None = None
    value_threats: bytes | None = None

    def result(self) -> int | None:
        if self.outcome == "live":
            return None
        if self.outcome == "draw":
            return DRAW
        return WIN if self.outcome == ("black" if self.to_move == 1 else "white") else LOSS


class VisitRow(c.Structure):
    _fields_ = [("counts", c.c_uint32 * CELL_COUNT), ("greedy", c.c_uint32)]

PlayWeightRow = c.c_double * CELL_COUNT


class SearchParameters(c.Structure):
    _fields_ = [
        ("cpuct", c.c_double),
        ("cpuct_log", c.c_double),
        ("cpuct_base", c.c_double),
        ("cpuct_visit_offset", c.c_double),
        ("fpu_reduction", c.c_double),
        ("root_fpu_reduction", c.c_double),
        ("verified_vct", c.c_uint8),
    ]


class Rules:
    """Own a batch of Rust boards and its reusable C buffers on one thread."""

    def __init__(self, library: Path, slots: int) -> None:
        if not 0 < slots <= 0xFFFF_FFFF:
            raise ValueError("invalid rule slot count")
        lib = c.CDLL(str(library.resolve()))
        lib.wuziqi_rules_version.argtypes = ()
        lib.wuziqi_rules_version.restype = c.c_uint32
        layout = c.sizeof(RulePath), c.sizeof(RulePosition), c.sizeof(VisitRow)
        if lib.wuziqi_rules_version() != ABI_VERSION or layout != (180, 5108, 680):
            raise RuntimeError("incompatible Rust rules ABI")

        lib.wuziqi_rules_create.argtypes = (c.c_uint32,)
        lib.wuziqi_rules_create.restype = c.c_void_p
        lib.wuziqi_rules_destroy.argtypes = (c.c_void_p,)
        lib.wuziqi_rules_destroy.restype = None
        lib.wuziqi_rules_batch.argtypes = (
            c.c_void_p, c.POINTER(RulePath), c.POINTER(RulePosition), c.c_uint32,
        )
        lib.wuziqi_rules_batch.restype = c.c_bool
        lib.wuziqi_search_start.argtypes = (
            c.c_void_p, c.POINTER(RulePath), c.c_void_p, c.c_uint32, c.POINTER(SearchParameters),
        )
        lib.wuziqi_search_start.restype = c.c_bool
        if root_tactics := getattr(lib, "wuziqi_search_root_tactics", None):
            root_tactics.argtypes = (c.c_void_p, c.POINTER(c.c_uint8), c.c_uint32)
            root_tactics.restype = c.c_bool
        lib.wuziqi_mcts_vct_stats.argtypes = (c.c_void_p, c.POINTER(c.c_uint32 * 4), c.c_uint32)
        lib.wuziqi_mcts_vct_stats.restype = c.c_bool
        lib.wuziqi_search_select.argtypes = (c.c_void_p, c.POINTER(RulePosition), c.c_uint32)
        lib.wuziqi_search_select.restype = c.c_int32
        lib.wuziqi_search_submit.argtypes = (c.c_void_p, c.c_void_p, c.c_uint32)
        lib.wuziqi_search_submit.restype = c.c_bool
        lib.wuziqi_search_visits.argtypes = (c.c_void_p, c.POINTER(VisitRow), c.c_uint32)
        lib.wuziqi_search_visits.restype = c.c_bool
        if play_weights := getattr(lib, "wuziqi_search_play_weights", None):
            play_weights.argtypes = (c.c_void_p, c.POINTER(PlayWeightRow), c.c_uint32)
            play_weights.restype = c.c_bool
        lib.wuziqi_sparse_policy.argtypes = (c.c_void_p, c.c_void_p, c.c_uint32)
        lib.wuziqi_sparse_policy.restype = c.c_bool
        lib.wuziqi_value_threats.argtypes = (c.c_void_p,)
        lib.wuziqi_value_threats.restype = None
        lib.wuziqi_sparse_patterns.argtypes = (c.c_void_p, c.c_void_p, c.c_uint32)
        lib.wuziqi_sparse_patterns.restype = c.c_bool
        lib.wuziqi_sampling_proofs.argtypes = (
            c.c_char_p, c.c_uint32, c.c_char_p, c.c_void_p, c.c_uint32,
            c.c_uint8, c.c_uint32, c.c_bool,
        )
        lib.wuziqi_sampling_proofs.restype = c.c_bool
        lib.wuziqi_review_vct.argtypes = (
            c.c_char_p, c.c_uint32, c.c_uint32, c.c_uint32, c.POINTER(NativeVctResult),
        )
        lib.wuziqi_review_vct.restype = c.c_bool

        self._slots = slots
        self._sparse = False
        self._value_threats = False
        self._requests = (RulePath * slots)()
        self._results = (RulePosition * slots)()
        self._visits = (VisitRow * slots)()
        self._play_weights = (PlayWeightRow * slots)()
        self._tactical_actions = (c.c_uint8 * slots)()
        self._vct_stats = ((c.c_uint32 * 4) * slots)()
        self._request_rows = tuple(self._requests)
        self._result_rows = tuple(self._results)
        self._moves_buffers = tuple(c.addressof(row) + RulePath.moves.offset for row in self._request_rows)
        self._lib = lib
        self._owner_thread = get_ident()
        self._handle = lib.wuziqi_rules_create(slots)
        if self._handle is None:
            raise MemoryError("failed to allocate Rust rules")

    def __enter__(self) -> "Rules":
        return self

    def _check_thread(self) -> None:
        if get_ident() != self._owner_thread:
            raise RuntimeError("Rust rules must be used on their owning thread")

    def __exit__(self, *_: object) -> None:
        self._check_thread()
        if self._handle is not None:
            self._lib.wuziqi_rules_destroy(self._handle)
            self._handle = None

    def _open_handle(self) -> int:
        self._check_thread()
        if self._handle is None:
            raise RuntimeError("Rust rules handle is closed")
        return self._handle

    def _write_paths(self, requests: list[tuple[int, list[int]]]) -> None:
        if len(requests) > self._slots:
            raise ValueError("too many positions for the configured rule slots")
        for (slot, moves), row, buffer in zip(requests, self._request_rows, self._moves_buffers):
            if not 0 <= slot < self._slots or len(moves) > CELL_COUNT:
                raise ValueError("invalid rule slot or move count")
            row.slot = slot
            row.length = len(moves)
            c.memmove(buffer, bytes(moves), len(moves))

    @staticmethod
    def _evaluation_address(evaluations: torch.Tensor, count: int) -> int:
        if (evaluations.shape != (count, EVALUATION_WIDTH) or evaluations.device.type != "cpu"
                or evaluations.dtype != torch.float64 or not evaluations.is_contiguous()):
            raise ValueError("expected contiguous float64 CPU evaluations matching the Rust batch")
        return evaluations.data_ptr()

    def _read_positions(self, count: int) -> list[Position]:
        return [
            Position(bytes(row.cells), row.to_move, OUTCOMES[row.outcome],
                     bytes(row.codes) if row.outcome == 0 else None,
                     bytes(row.priors) if self._sparse and row.outcome == 0 else None,
                     row.required_block if row.required_block < CELL_COUNT else None,
                     bytes(row.threats) if self._value_threats and row.outcome == 0 else None)
            for row in self._result_rows[:count]
        ]

    def enable_sparse(self, weights: torch.Tensor) -> None:
        if weights.numel() not in (POLICY_WEIGHTS, VECTOR_POLICY_WEIGHTS):
            raise ValueError("invalid sparse Policy weight count")
        weights = weights.to(device="cpu", dtype=torch.float32).contiguous()
        if not self._lib.wuziqi_sparse_policy(self._open_handle(), weights.data_ptr(), weights.numel()):
            raise ValueError("Rust rejected the sparse Policy weights")
        self._sparse = True

    def enable_value_threats(self) -> None:
        self._lib.wuziqi_value_threats(self._open_handle())
        self._value_threats = True

    def sampling_proofs(
        self, path: list[int], candidates: list[int], *, nodes: int = 24, micros: int = 1000,
        stop_at_escape: bool = True,
    ) -> bytes:
        self._open_handle()
        if not (0 <= nodes <= 255 and 0 <= micros <= 0xFFFF_FFFF):
            raise ValueError("invalid sampling proof budget")
        output = (c.c_uint8 * len(candidates))()
        if not self._lib.wuziqi_sampling_proofs(
            bytes(path), len(path), bytes(candidates), output, len(candidates), nodes, micros, stop_at_escape,
        ):
            raise ValueError("Rust rejected the sampling proof position or candidates")
        return bytes(output)

    def review_vct(self, path: list[int], *, nodes: int = 100_000, micros: int = 200_000) -> VctReview:
        self._open_handle()
        if not (0 <= nodes <= 0xFFFF_FFFF and 0 <= micros <= 0xFFFF_FFFF):
            raise ValueError("invalid VCT proof budget")
        if len(path) > CELL_COUNT or any(type(move) is not int or not 0 <= move < CELL_COUNT for move in path):
            raise ValueError("invalid VCT move sequence")
        result = NativeVctResult()
        if not self._lib.wuziqi_review_vct(bytes(path), len(path), nodes, micros, c.byref(result)):
            raise ValueError("VCT requires a legal live position")
        return VctReview(
            None if result.action == 255 else result.action,
            result.candidate_plies or None,
            result.verified_plies or None,
            result.search_nodes,
            result.verification_nodes,
        )

    def sparse_patterns(self, cells: torch.Tensor) -> torch.Tensor:
        self._open_handle()
        if cells.ndim != 2 or cells.shape[1] != CELL_COUNT:
            raise ValueError("expected a batch of mover-relative boards")
        cells = cells.to(device="cpu", dtype=torch.uint8).contiguous()
        output = torch.empty((len(cells), CELL_COUNT, 4), dtype=torch.uint16)
        if not self._lib.wuziqi_sparse_patterns(cells.data_ptr(), output.data_ptr(), len(cells)):
            raise ValueError("Rust rejected the sparse Policy training boards")
        return output.long()

    def positions(self, requests: list[tuple[int, list[int]]]) -> list[Position]:
        handle = self._open_handle()
        if not requests:
            return []
        self._write_paths(requests)
        if not self._lib.wuziqi_rules_batch(handle, self._requests, self._results, len(requests)):
            raise RuntimeError("Rust rules rejected the batch")
        for (_, moves), row in zip(requests, self._result_rows):
            if row.outcome >= len(OUTCOMES):
                raise ValueError(f"Rust rules rejected the move sequence: {moves}")
        return self._read_positions(len(requests))

    def search_start(
        self, requests: list[tuple[int, list[int]]], evaluations: torch.Tensor,
        parameters: SearchParameters | None = None,
    ) -> None:
        handle = self._open_handle()
        count = len(requests)
        self._write_paths(requests)
        address = self._evaluation_address(evaluations, count)
        if not self._lib.wuziqi_search_start(handle, self._requests, address, count, parameters):
            raise RuntimeError("Rust PUCT rejected the search roots")

    def search_root_tactics(self, roots: int) -> list[int | None]:
        if not 0 <= roots <= self._slots:
            raise ValueError("invalid root count")
        query = getattr(self._lib, "wuziqi_search_root_tactics", None)
        if query is None:
            raise RuntimeError("rebuild wuziqi-rules to enable root tactics")
        if not query(self._open_handle(), self._tactical_actions, roots):
            raise RuntimeError("Rust failed to evaluate root tactics")
        return [None if cell >= CELL_COUNT else cell for cell in self._tactical_actions[:roots]]

    def search_vct_stats(self, roots: int) -> list[tuple[int, int, int, int]]:
        if not 0 <= roots <= self._slots:
            raise ValueError("invalid VCT stats count")
        if not self._lib.wuziqi_mcts_vct_stats(self._open_handle(), self._vct_stats, roots):
            raise RuntimeError("Rust failed to read MCTS VCT statistics")
        return [(probes, proofs, solved, visits)
                for probes, proofs, solved, visits in self._vct_stats[:roots]]

    def search_select(self) -> list[Position]:
        count = self._lib.wuziqi_search_select(self._open_handle(), self._results, self._slots)
        if count < 0:
            raise RuntimeError("Rust PUCT failed to select a leaf batch")
        return self._read_positions(count)

    def search_submit(self, evaluations: torch.Tensor) -> None:
        count = len(evaluations)
        address = self._evaluation_address(evaluations, count)
        if not self._lib.wuziqi_search_submit(self._open_handle(), address, count):
            raise RuntimeError("Rust PUCT rejected the leaf evaluations")

    def search_visits(self, roots: int) -> list[tuple[int, tuple[int, ...]]]:
        if not 0 <= roots <= self._slots:
            raise ValueError("invalid number of PUCT roots")
        if not self._lib.wuziqi_search_visits(self._open_handle(), self._visits, roots):
            raise RuntimeError("Rust PUCT has no completed search for these roots")
        return [(row.greedy, tuple(row.counts)) for row in self._visits[:roots]]

    def search_play_weights(self, roots: int) -> list[tuple[float, ...]]:
        if not 0 <= roots <= self._slots:
            raise ValueError("invalid number of PUCT roots")
        query = getattr(self._lib, "wuziqi_search_play_weights", None)
        if query is None:
            raise RuntimeError("rebuild wuziqi-rules for KataGomo-style root selection")
        if not query(self._open_handle(), self._play_weights, roots):
            raise RuntimeError("Rust PUCT has no completed search for these roots")
        return [tuple(row) for row in self._play_weights[:roots]]
