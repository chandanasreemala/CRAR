#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crar.io_utils import atomic_json, read_json
from crar.metrics import cover_em_f1
from evaluate import gold, prediction, question


def parse_system(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("use LABEL=PATH")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("use a non-empty LABEL=PATH")
    return label.strip(), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create one aligned Cover-EM/F1 table for multiple systems."
    )
    parser.add_argument(
        "--system", action="append", type=parse_system, required=True,
        metavar="LABEL=PATH",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len({label for label, _ in args.system}) != len(args.system):
        parser.error("system labels must be unique")

    loaded = []
    for label, path in args.system:
        rows = read_json(path)
        if args.limit is not None:
            rows = rows[: args.limit]
        loaded.append((label, path, rows))
    expected_questions = [question(row) for row in loaded[0][2]]
    for label, _, rows in loaded[1:]:
        if len(rows) != len(expected_questions):
            raise ValueError(
                f"Row-count mismatch for {label}: {len(rows)} != {len(expected_questions)}"
            )
        mismatches = [
            index for index, row in enumerate(rows)
            if question(row) != expected_questions[index]
        ]
        if mismatches:
            raise ValueError(f"Question order differs for {label} at {mismatches[:10]}")

    systems = {}
    for label, path, rows in loaded:
        scores = [cover_em_f1(prediction(row), gold(row)) for row in rows]
        systems[label] = {
            "path": str(path),
            "questions": len(rows),
            "cover_em": sum(score["cover_em"] for score in scores) / len(scores),
            "f1": sum(score["f1"] for score in scores) / len(scores),
        }
    report = {"systems": systems}
    if args.output:
        atomic_json(args.output, report)
    print("| System | Questions | Cover-EM | Token F1 |")
    print("|---|---:|---:|---:|")
    for label, metrics in systems.items():
        print(
            f"| {label} | {metrics['questions']} | "
            f"{100 * metrics['cover_em']:.2f} | {100 * metrics['f1']:.2f} |"
        )
    if args.output:
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
