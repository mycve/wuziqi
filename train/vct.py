"""Review positions or candidate moves with bounded Rust VCT and verification."""

import argparse
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
import sys

from .rules import CELL_COUNT, Rules, rules_library


def move_list(value: object) -> list[int]:
    if not isinstance(value, list) or any(type(move) is not int or not 0 <= move < CELL_COUNT for move in value):
        raise ValueError("moves and candidates must be lists of board indices from 0 through 168")
    return value


def jobs(lines: Iterable[str]) -> Iterable[tuple[int, list[int], list[int]]]:
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if isinstance(row, list):
                yield line_number, move_list(row), []
                continue
            if not isinstance(row, dict):
                raise ValueError("expected a move list or an object with a moves field")
            moves = move_list(row.get("moves"))
            ply = row.get("ply", len(moves))
            if type(ply) is not int or not 0 <= ply <= len(moves):
                raise ValueError("ply must refer to a prefix of moves")
            candidates = move_list(row.get("candidates", []))
            yield line_number, moves[:ply], list(dict.fromkeys(candidates))
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error


def initialize(library: Path, nodes: int, micros: int) -> None:
    global _rules, _nodes, _micros
    _rules = Rules(library, 1)
    _nodes, _micros = nodes, micros


def review(job: tuple[int, list[int], list[int]]) -> dict:
    line, moves, candidates = job
    try:
        rows = []
        for candidate in candidates or [None]:
            path = moves if candidate is None else [*moves, candidate]
            position, = _rules.positions([(0, path)])
            result = {"candidate": candidate, "outcome": position.outcome}
            if position.outcome == "live":
                result["attacker"] = "black" if position.to_move == 1 else "white"
                result.update(asdict(_rules.review_vct(path, nodes=_nodes, micros=_micros)))
            rows.append(result)
        return {"line": line, "moves": moves, "results": rows}
    except ValueError as error:
        raise ValueError(f"line {line}: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL file of positions and optional candidates")
    parser.add_argument("--output", type=Path, help="write result JSONL instead of stdout")
    parser.add_argument("--rules-lib", type=Path, default=rules_library(Path("target/release")))
    parser.add_argument("--nodes", type=int, default=100_000, help="node budget per phase")
    parser.add_argument("--time-ms", type=int, default=200, help="time budget per phase")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not (1 <= args.nodes <= 0xFFFF_FFFF and 1 <= args.time_ms <= 0xFFFF_FFFF // 1000):
        parser.error("nodes and time-ms must be positive and fit the Rust interface")
    if not 1 <= args.workers <= 61:
        parser.error("workers must be between 1 and 61")
    if args.output is not None and args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ")
    init_args = args.rules_lib.resolve(), args.nodes, args.time_ms * 1000
    try:
        with args.input.open(encoding="utf-8") as lines, (
            args.output.open("w", encoding="utf-8") if args.output is not None else nullcontext(sys.stdout)
        ) as output:
            if args.workers == 1:
                initialize(*init_args)
                with _rules:
                    for job in jobs(lines):
                        print(json.dumps(review(job)), file=output)
            else:
                with ProcessPoolExecutor(
                    max_workers=args.workers, mp_context=get_context("spawn"),
                    initializer=initialize, initargs=init_args,
                ) as pool:
                    for result in pool.map(review, jobs(lines), chunksize=4):
                        print(json.dumps(result), file=output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
