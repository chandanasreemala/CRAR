#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crar.io_utils import atomic_json, read_json
from crar.metrics import cover_em_f1


def prediction(row: dict) -> str:
    for key in ("meta_reasoner_answer", "answer", "model_response"):
        if key in row:
            return str(row[key])
    raise KeyError("No recognized prediction field")


def gold(row: dict) -> list[str]:
    if "correct_answer" in row:
        return [str(row["correct_answer"])]
    if "gold_answers" in row:
        return list(row["gold_answers"])
    if "gold_answer" in row:
        return [str(row["gold_answer"])]
    raise KeyError("No recognized gold-answer field")


def question(row: dict) -> str:
    return str(row.get("query", row.get("question", "")))


def summarize(rows: list[dict]) -> dict:
    scores = [cover_em_f1(prediction(row), gold(row)) for row in rows]
    return {
        "questions": len(rows),
        "cover_em": sum(score["cover_em"] for score in scores) / len(scores),
        "f1": sum(score["f1"] for score in scores) / len(scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare aligned SUNAR and adaptive results.")
    parser.add_argument("--sunar", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = read_json(args.sunar)
    adaptive = read_json(args.adaptive)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("limit must be positive")
        baseline, adaptive = baseline[:args.limit], adaptive[:args.limit]
    if len(baseline) != len(adaptive):
        raise ValueError(f"Row-count mismatch: SUNAR={len(baseline)}, adaptive={len(adaptive)}")
    mismatches = [
        index for index, (left, right) in enumerate(zip(baseline, adaptive))
        if question(left) != question(right)
    ]
    if mismatches:
        raise ValueError(f"Question order differs at rows {mismatches[:10]}")
    sunar_summary = summarize(baseline)
    adaptive_summary = summarize(adaptive)
    report = {
        "sunar": sunar_summary,
        "calibrated_rank_aware": adaptive_summary,
        "delta": {
            "cover_em": adaptive_summary["cover_em"] - sunar_summary["cover_em"],
            "f1": adaptive_summary["f1"] - sunar_summary["f1"],
        },
    }
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
