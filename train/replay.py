from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from struct import Struct

from .rules import CELL_COUNT


@dataclass(frozen=True, slots=True)
class Sample:
    stones: tuple[int, ...]
    to_move: int
    visits: tuple[int, ...]
    wdl: int

    def transformed(self, indices: tuple[int, ...]) -> "Sample":
        return Sample(
            tuple(self.stones[index] for index in indices),
            self.to_move,
            tuple(self.visits[index] for index in indices),
            self.wdl,
        )


_RECORD = Struct(f"<{CELL_COUNT}sBB{CELL_COUNT}H")


class Replay:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self._records = bytearray()
        self._next = 0

    def __len__(self) -> int:
        return len(self._records) // _RECORD.size

    def extend(self, samples: Iterable[Sample]) -> None:
        for sample in samples:
            record = _RECORD.pack(
                bytes(sample.stones), sample.to_move, sample.wdl, *sample.visits
            )
            offset = self._next * _RECORD.size
            self._records[offset : offset + _RECORD.size] = record
            self._next = (self._next + 1) % self.capacity

    def sample(self, rng: Random) -> Sample:
        size = len(self)
        index = rng.randrange(size)
        if size == self.capacity:
            index = (self._next + index) % size
        stones, turn, wdl, *visits = _RECORD.unpack_from(self._records, index * _RECORD.size)
        return Sample(tuple(stones), turn, tuple(visits), wdl)


def read_samples(path: Path) -> Iterator[Sample]:
    with path.open(encoding="utf-8") as records:
        for line in records:
            for row in json.loads(line)["samples"]:
                yield Sample(
                    tuple(row["stones"]), row["to_move"], tuple(row["visits"]),
                    row["wdl"],
                )
