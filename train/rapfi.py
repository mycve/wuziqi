import argparse
from contextlib import suppress
from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
from threading import Thread
from time import monotonic, perf_counter
from urllib.request import Request, urlopen

from .evaluate import Fixture, Match, fixtures_for, paired_openings, summarize
from .rules import Rules, rules_library
from .value import SIZE


class Rapfi:
    def __init__(self, executable: Path, time_ms: int) -> None:
        self.time_ms = time_ms
        self.process = subprocess.Popen(
            [str(executable)], cwd=executable.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.lines: Queue[str | None] = Queue()
        self.nnue_weights: str | None = None
        Thread(target=self._read_output, daemon=True).start()

    def _read_output(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def __enter__(self) -> "Rapfi":
        return self

    def __exit__(self, *_: object) -> None:
        with suppress(BrokenPipeError):
            self.send(["END"])
        self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def send(self, lines: list[str]) -> None:
        self.process.stdin.write("\n".join(lines) + "\n")
        self.process.stdin.flush()

    def command(self, lines: list[str], timeout: float) -> str:
        self.send(lines)
        deadline = monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - monotonic()))
            except Empty as error:
                raise RuntimeError(f"Rapfi timed out on {lines[0]}") from error
            if line is None:
                raise RuntimeError("Rapfi exited before responding")
            if "disabled: no compatible weight" in line:
                raise RuntimeError(f"Rapfi has no compatible {SIZE}×{SIZE} freestyle NNUE weights: {line}")
            if line.startswith("MESSAGE ") and " nnue: load weight from " in line:
                self.nnue_weights = line.split(" nnue: load weight from ", 1)[1]
            if not line.startswith(("MESSAGE ", "DEBUG ")):
                return line
            if monotonic() >= deadline:
                raise RuntimeError(f"Rapfi timed out on {lines[0]}")

    @staticmethod
    def coordinates(cell: int) -> str:
        return f"{cell % SIZE},{cell // SIZE}"

    def move(self, moves: list[int], color: str, first_turn: bool) -> int:
        lines = ["INFO time_left 2147483647"]
        if first_turn:
            own_parity = 0 if color == "black" else 1
            lines.append("BOARD")
            lines.extend(
                f"{self.coordinates(cell)},{1 if ply % 2 == own_parity else 2}"
                for ply, cell in enumerate(moves)
            )
            lines.append("DONE")
        else:
            lines.append(f"TURN {self.coordinates(moves[-1])}")
        response = self.command(lines, self.time_ms / 1000 + 2)
        if self.nnue_weights is None:
            raise RuntimeError("Rapfi did not confirm loading NNUE weights; enable normal messages in config.toml")
        match = re.fullmatch(r"(\d+)\s*,\s*(\d+)", response)
        if match:
            column, row = map(int, match.groups())
            if column < SIZE and row < SIZE:
                return row * SIZE + column
        raise RuntimeError(f"invalid Rapfi move: {response!r}")


def web_json(port: int, route: str, timeout: float, payload: dict | None = None) -> dict:
    request = Request(f"http://127.0.0.1:{port}/api/{route}")
    if payload is not None:
        request.data = json.dumps(payload).encode("utf-8")
        request.add_header("Content-Type", "application/json")
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def play(rules: Rules, fixture: Fixture, executable: Path, port: int, time_ms: int) -> tuple[Match, dict]:
    moves = list(fixture.opening)
    position = rules.positions([(0, moves)])[0]
    timing = {"alpha_beta": [], "rapfi": []}
    searches = []
    rapfi_color = "white" if fixture.new_color == "black" else "black"
    with Rapfi(executable, time_ms) as rapfi:
        reply = rapfi.command([f"START {SIZE}"], 15)
        if reply != "OK":
            raise RuntimeError(f"Rapfi did not accept {SIZE}×{SIZE}: {reply}")
        rapfi.send(["INFO rule 0", f"INFO timeout_turn {time_ms}", "INFO timeout_match 0"])
        while position.outcome == "live":
            start = perf_counter()
            if position.to_move == fixture.new_player:
                side = "alpha_beta"
                game = web_json(port, "play", time_ms / 1000 + 2, {
                    "moves": moves, "human": rapfi_color,
                })
                move = game["reply"]["cell"]
                searches.append({"ply": len(moves) + 1, **game["reply"]})
            else:
                side = "rapfi"
                move = rapfi.move(moves, rapfi_color, first_turn=not timing["rapfi"])
            timing[side].append((perf_counter() - start) * 1000)
            moves.append(move)
            position = rules.positions([(0, moves)])[0]
        return Match(fixture, moves, position.outcome), {
            "elapsed_ms": timing, "rapfi_nnue_weights": rapfi.nnue_weights, "searches": searches,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Web Alpha-Beta against Rapfi in paired games")
    parser.add_argument("--rapfi", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7878)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--openings", type=Path, help="JSON list of two-move opening pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        fixtures = (fixtures_for(args.pairs, args.seed) if args.openings is None else
                    paired_openings([tuple(row) for row in json.loads(args.openings.read_text(encoding="utf-8"))]))
        executable = args.rapfi.resolve(strict=True)
        if args.output.exists():
            raise FileExistsError(f"report already exists: {args.output}")
        settings = web_json(args.port, "settings", 5)
        time_ms = settings.get("time_ms")
        if not isinstance(time_ms, int) or time_ms <= 0:
            raise ValueError("restart the Web engine to expose its turn time limit")
        model = settings.get("model_label")
        if not model:
            raise ValueError("launch the Web engine with --value <value.pt|value.bin>")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    matches = []
    records = []
    repo = Path(__file__).resolve().parent.parent
    try:
        with Rules(rules_library(repo / "target" / "release"), 1) as rules:
            for fixture in fixtures:
                match, details = play(rules, fixture, executable, args.port, time_ms)
                matches.append(match)
                records.append({**asdict(match), "alpha_beta_result": match.result(), **details})
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    summary = summarize(matches)
    summary["signed_score"] = (summary["wins"] - summary["losses"]) / summary["games"]
    average_ms = {}
    for side in ("alpha_beta", "rapfi"):
        times = [ms for record in records for ms in record["elapsed_ms"][side]]
        average_ms[side] = sum(times) / len(times)
    report = {
        "rapfi": str(executable), "model": model,
        "board_size": SIZE, "rule": "freestyle", "turn_time_ms": time_ms,
        "opening_seed": args.seed if args.openings is None else None,
        "pairs": len(fixtures) // 2, "average_wall_ms": average_ms, **summary,
    }
    report["rapfi_nnue_weights"] = sorted({record["rapfi_nnue_weights"] for record in records})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({**report, "matches": records}, output, indent=2)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
