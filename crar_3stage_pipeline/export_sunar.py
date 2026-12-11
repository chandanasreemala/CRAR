#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from crar.io_utils import atomic_json, read_jsonl


HERE = Path(__file__).resolve().parent


def sunar_row(row: dict) -> dict:
    return {
        "query": row["question"],
        "evidences": [item["text"] for item in row["selected_evidence"]],
        "meta_reasoner_answer": row["answer"],
        "sequential_reasoner_answer": row["response"],
        "sequential_reasoner_path": row["reasoning_path"],
        "correct_answer": row["gold_answers"][0],
        "model_confidence": row["model_confidence"],
        "variant": row.get("variant", "plain-crar"),
        "crar_answer": row.get("crar_answer", row["answer"]),
        "mer_response": row.get("mer_response"),
        "selected_stage": row.get("selected_stage"),
        "stop_reason": row.get("stop_reason"),
    }


def export(input_path: Path, output_path: Path) -> int:
    rows = sorted(read_jsonl(input_path), key=lambda row: row["question_index"])
    atomic_json(output_path, [sunar_row(row) for row in rows])
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export resumable results in SUNAR JSON format.")
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = export(args.results, args.output)
    print(f"Exported {count} rows to {args.output}")


if __name__ == "__main__":
    main()
