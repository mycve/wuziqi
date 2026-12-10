from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from multiprocessing.synchronize import Event
from pathlib import Path
from queue import Empty
import sys
from tempfile import mkdtemp
from threading import Condition, Thread
from time import perf_counter

from .replay import Replay, game_samples
from .selfplay_games import Game, game_json


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    with (output / ".training.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"cannot lock training output {output}: {error}") from error
        yield


@dataclass
class BatchStats:
    started: float = field(default_factory=perf_counter)
    previous_elapsed: float = 0.0
    lengths: list[int] = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)
    first_versions: Counter = field(default_factory=Counter)
    final_versions: Counter = field(default_factory=Counter)
    seeded: int = 0
    positions: int = 0
    cpu_seconds: float = 0.0

    def add(self, game: Game, cpu: float) -> None:
        self.lengths.append(len(game.moves))
        self.outcomes[game.outcome] += 1
        self.first_versions[game.source_round] += 1
        self.final_versions[game.final_source_round] += 1
        self.seeded += game.opening_plies > 0
        self.positions += len(game.samples)
        self.cpu_seconds += cpu

    def metadata(self) -> dict:
        seconds = self.elapsed()
        return {
            "continuous_selfplay": True,
            "games": len(self.lengths),
            "seeded_opening_games": self.seeded,
            "average_game_plies": sum(self.lengths) / len(self.lengths),
            "min_game_plies": min(self.lengths),
            "max_game_plies": max(self.lengths),
            "black_wins": self.outcomes["black"],
            "white_wins": self.outcomes["white"],
            "draws": self.outcomes["draw"],
            "positions": self.positions,
            "source_round": min(self.first_versions),
            "latest_source_round": max(self.final_versions),
            "selfplay_start_rounds": dict(self.first_versions),
            "selfplay_finish_rounds": dict(self.final_versions),
            "selfplay_cpu_seconds": self.cpu_seconds,
            "selfplay_seconds": seconds,
            "selfplay_cpu_cores": self.cpu_seconds / seconds,
        }

    def elapsed(self) -> float:
        return self.previous_elapsed + perf_counter() - self.started


class SelfplayPipeline:
    """Drain continuous play into replay and persist each training interval."""

    def __init__(
        self, output: Path, completed: int, stop: Event, games_per_round: int,
        replay: Replay, inbox, workers: list[Future],
    ) -> None:
        self.folder = output / "pending"
        self.folder.mkdir(exist_ok=True)
        self.stop = stop
        self.games_per_round = games_per_round
        self.replay = replay
        self.inbox = inbox
        self.workers = workers
        self.condition = Condition()
        self.ready: dict[int, tuple[Path, dict]] = {}
        self.error: BaseException | None = None
        self.received = 0
        self.index = completed + 1
        self.batch = BatchStats()
        self.restore(completed)
        self.thread = Thread(target=self.drain, name="selfplay-collector")

    def restore(self, completed: int) -> None:
        candidates = []
        for path in self.folder.iterdir():
            if not path.is_dir() or path.is_symlink():
                continue
            if path.name.startswith(".stage-"):
                self.archive(path)
            elif path.name.startswith("round-") and path.name[6:].isascii() and path.name[6:].isdigit():
                candidates.append((int(path.name[6:]), path))
        for index, path in sorted(candidates):
            if index <= completed:
                self.remove(path)
                continue
            metadata_file = path / "metadata.json"
            metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else None
            if metadata is not None and not metadata.get("continuous_selfplay"):
                self.archive(path)
                continue
            if index != self.index or self.batch.lengths:
                raise RuntimeError(f"unexpected pending round {path}")
            self.restore_games(path / "games.jsonl", complete=metadata is not None)
            if metadata is not None:
                if len(self.batch.lengths) != metadata["games"]:
                    raise RuntimeError(f"incomplete saved self-play batch {path}")
                self.ready[index] = path, metadata
                self.index += 1
                self.batch = BatchStats()
            elif len(self.batch.lengths) >= self.games_per_round:
                self.seal(path)

    def restore_games(self, path: Path, *, complete: bool) -> None:
        if not path.is_file() and not complete:
            return
        with path.open("r+b") as f:
            while line := f.readline():
                if not line.endswith(b"\n") and not complete:
                    f.truncate(f.tell() - len(line))
                    break
                record = json.loads(line)
                game = Game(record["moves"], record["outcome"], list(game_samples(record)),
                            record["opening_plies"], record["source_round"], record["final_source_round"])
                self.replay.extend(game.samples)
                self.batch.add(game, record["selfplay_cpu_seconds"])
                self.batch.previous_elapsed = record.get("selfplay_elapsed_seconds", 0.0)
                self.received += 1
        self.batch.started = perf_counter()

    def archive(self, path: Path) -> None:
        archive = Path(mkdtemp(prefix="stale-", dir=self.folder))
        path.rename(archive / path.name)

    @staticmethod
    def remove(path: Path) -> None:
        (path / "games.jsonl").unlink(missing_ok=True)
        (path / "metadata.json").unlink(missing_ok=True)
        path.rmdir()

    def __enter__(self) -> "SelfplayPipeline":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()

    def seal(self, path: Path) -> None:
        metadata = self.batch.metadata()
        draft = path / "metadata.tmp"
        draft.write_text(json.dumps(metadata), encoding="utf-8")
        draft.replace(path / "metadata.json")
        with self.condition:
            self.ready[self.index] = path, metadata
            self.index += 1
            self.batch = BatchStats()
            self.condition.notify_all()

    def append(self, game: Game, cpu: float) -> None:
        path = self.folder / f"round-{self.index:03d}"
        path.mkdir(exist_ok=True)
        with (path / "games.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(game_json(game, cpu, self.batch.elapsed()) + "\n")
        self.replay.extend(game.samples)
        self.batch.add(game, cpu)
        with self.condition:
            self.received += 1
        if len(self.batch.lengths) >= self.games_per_round:
            self.seal(path)

    def drain(self) -> None:
        try:
            while True:
                if not self.stop.is_set():
                    for worker in self.workers:
                        if worker.done():
                            worker.result()
                            raise RuntimeError("self-play worker exited early")
                try:
                    game, cpu = self.inbox.get(timeout=0.25)
                except Empty:
                    if self.stop.is_set() and all(worker.done() for worker in self.workers):
                        return
                else:
                    self.append(game, cpu)
        except BaseException as error:
            self.stop.set()
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def games_received(self) -> int:
        with self.condition:
            return self.received

    def get(self, index: int) -> tuple[Path, dict]:
        with self.condition:
            while index not in self.ready and self.error is None:
                self.condition.wait(timeout=0.5)
            if self.error is not None:
                raise RuntimeError("continuous self-play failed") from self.error
            path, metadata = self.ready[index]
        return path / "games.jsonl", metadata

    def committed(self, index: int) -> None:
        with self.condition:
            path, _ = self.ready.pop(index)
        self.remove(path)
