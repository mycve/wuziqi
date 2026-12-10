from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
from multiprocessing.synchronize import Event
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Thread

from .selfplay_games import Game, summarize_games, write_games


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


class SelfplayPipeline:
    """One producer and one trainer sharing two durable batches."""

    def __init__(
        self, output: Path, completed: int, stop: Event, max_rounds: int | None,
        collect: Callable[[int, int], tuple[list[Game], float, float]],
    ) -> None:
        self.folder = output / "pending"
        self.folder.mkdir(exist_ok=True)
        self.stop = stop
        self.latest = completed
        self.maximum = max_rounds
        self.collect = collect
        self.condition = Condition()
        self.ready: dict[int, Path] = {}
        self.error: BaseException | None = None
        for path in self.folder.iterdir():
            if not path.is_dir() or path.is_symlink():
                continue
            if path.name.startswith(".stage-"):
                draft = path / "batch"
                if draft.is_dir() and not draft.is_symlink():
                    self.remove(draft)
                path.rmdir()
            elif path.name.startswith("round-") and path.name[6:].isascii() and path.name[6:].isdigit():
                index = int(path.name[6:])
                if index <= completed:
                    self.remove(path)
                else:
                    self.ready[index] = path
        expected = list(range(completed + 1, completed + 1 + len(self.ready)))
        if sorted(self.ready) != expected or len(self.ready) > 2:
            raise RuntimeError(f"unexpected pending rounds in {self.folder}")
        self.next_round = completed + 1 + len(self.ready)
        self.thread = Thread(target=self.produce, name="selfplay-producer")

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
        with self.condition:
            self.condition.notify_all()
        self.thread.join()

    def produce(self) -> None:
        try:
            while self.maximum is None or self.next_round <= self.maximum:
                with self.condition:
                    self.condition.wait_for(lambda: self.stop.is_set() or len(self.ready) < 2)
                    if self.stop.is_set():
                        return
                    index, source = self.next_round, self.latest
                games, seconds, cores = self.collect(index, source)
                if self.stop.is_set():
                    return
                metadata = {**summarize_games(games), "source_round": source,
                            "selfplay_seconds": seconds, "selfplay_cpu_cores": cores}
                path = self.folder / f"round-{index:03d}"
                with TemporaryDirectory(prefix=".stage-", dir=self.folder) as temp:
                    draft = Path(temp) / "batch"
                    draft.mkdir()
                    write_games(draft / "games.jsonl", games)
                    (draft / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                    draft.rename(path)
                del games
                with self.condition:
                    self.ready[index] = path
                    self.next_round += 1
                    print(f"自博弈第 {index:03d} 批已入队 | {metadata['games']:,} 局 | "
                          f"使用第 {source:03d} 轮权重", flush=True)
                    self.condition.notify_all()
        except BaseException as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def get(self, index: int) -> tuple[Path, dict[str, int | float]]:
        with self.condition:
            # A finite wait keeps Ctrl+C responsive on Windows as well.
            while index not in self.ready and self.error is None:
                self.condition.wait(timeout=0.5)
            if index not in self.ready:
                raise RuntimeError("self-play producer failed") from self.error
            path = self.ready[index]
        return path / "games.jsonl", json.loads((path / "metadata.json").read_text(encoding="utf-8"))

    def committed(self, index: int) -> None:
        with self.condition:
            self.remove(self.ready.pop(index))
            self.latest = index
            self.condition.notify_all()
