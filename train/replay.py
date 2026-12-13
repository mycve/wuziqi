from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from struct import Struct
from threading import Lock

from .rules import CELL_COUNT


@dataclass(frozen=True, slots=True)
class Sample:
    stones: tuple[int, ...]
    to_move: int
    visits: tuple[int, ...]
    wdl: int
    td: float | None = None
    pair: tuple[int, int, float] | None = None


_RECORD = Struct(f"<{CELL_COUNT}sBBdBBd{CELL_COUNT}H")


class Replay:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self._records = bytearray()
        self._next = 0
        self._lock = Lock()

    def __len__(self) -> int:
        return len(self._records) // _RECORD.size

    def extend(self, samples: Iterable[Sample]) -> None:
        with self._lock:
            for sample in samples:
                record = _RECORD.pack(
                    bytes(sample.stones), sample.to_move, sample.wdl,
                    -1.0 if sample.td is None else sample.td, *(sample.pair or (0, 0, 0.0)), *sample.visits,
                )
                offset = self._next * _RECORD.size
                self._records[offset : offset + _RECORD.size] = record
                self._next = (self._next + 1) % self.capacity

    def sample(self, rng: Random) -> Sample:
        with self._lock:
            return self._sample(rng)

    def sample_batch(self, rng: Random, size: int) -> list[Sample]:
        with self._lock:
            return [self._sample(rng) for _ in range(size)]

    def _sample(self, rng: Random) -> Sample:
        size = len(self)
        index = rng.randrange(size)
        if size == self.capacity:
            index = (self._next + index) % size
        stones, turn, wdl, td, a, b, gap, *visits = _RECORD.unpack_from(self._records, index * _RECORD.size)
        return Sample(tuple(stones), turn, tuple(visits), wdl, None if td < 0 else td,
                      (a, b, gap) if gap > 0 else None)


def read_samples(path: Path) -> Iterator[Sample]:
    with path.open(encoding="utf-8") as records:
        for line in records:
            yield from game_samples(json.loads(line))


def game_samples(record: dict) -> Iterator[Sample]:
    for row in record["samples"]:
        pair = row.get("pair")
        td = row.get("td")
        stones = tuple(row["stones"])
        if td is not None and not 0 <= td <= 1:
            raise ValueError("TD target outside [0, 1]")
        if pair is not None:
            a, b, gap = pair
            if (a == b or not 0 < gap <= 1 or
                    any(type(i) is not int or not 0 <= i < CELL_COUNT or stones[i] for i in (a, b))):
                raise ValueError("invalid candidate pair")
        yield Sample(stones, row["to_move"], tuple(row["visits"]), row["wdl"], td,
                     tuple(pair) if pair is not None else None)
