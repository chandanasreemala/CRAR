#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crar.io_utils import atomic_json, digest, fingerprint, read_json


HERE = Path(__file__).resolve().parent
DATA = HERE / "assets/data"


def local_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(HERE.resolve()))
    except ValueError:
        return str(resolved)


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array or JSONL records in {path}")
    return rows


def question_id(item: dict) -> str:
    value = item.get("_id", item.get("id"))
    if value is None:
        raise KeyError("Calibration question has neither '_id' nor 'id'")
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-free confidence-calibration questions."
    )
    parser.add_argument(
        "--raw-questions", "--raw-wqa", dest="raw_questions", type=Path,
        default=DATA / "2wikimultihopQA/dev.json",
    )
    parser.add_argument(
        "--evaluation-questions", type=Path,
        help="Optional raw evaluation file used only to verify ID disjointness.",
    )
    parser.add_argument(
        "--corpus", type=Path, default=DATA / "wiki_musique_corpus.json"
    )
    parser.add_argument("--evaluation-size", type=int, default=1200)
    parser.add_argument("--start", type=int, default=1200)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--output", type=Path, default=HERE / "prepared/calibration.json")
    args = parser.parse_args()
    if args.start < 0 or args.size < 1:
        parser.error("start must be non-negative and size must be positive")

    raw = read_rows(args.raw_questions)
    selected = raw[args.start: args.start + args.size]
    if len(selected) != args.size:
        raise ValueError(f"Requested {args.size} calibration rows, found {len(selected)}")
    evaluation_rows = (
        read_rows(args.evaluation_questions)
        if args.evaluation_questions else raw
    )
    evaluation_ids = {
        question_id(item) for item in evaluation_rows[:args.evaluation_size]
    }
    overlap = evaluation_ids & {question_id(item) for item in selected}
    if overlap:
        raise ValueError(f"Calibration/evaluation leakage for IDs: {sorted(overlap)[:5]}")
    manifest = {
        "dataset": "calibration",
        "source": local_path(args.raw_questions),
        "source_sha256": digest(args.raw_questions),
        "selection": {"start": args.start, "size": args.size},
        "corpus": {
            "path": local_path(args.corpus),
            "sha256": digest(args.corpus),
            "documents": len(read_json(args.corpus)),
        },
        "questions": [
            {
                "qid": question_id(item),
                "question": item["question"],
                "answers": list(dict.fromkeys(
                    [str(item["answer"])]
                    + [str(answer) for answer in item.get("answer_aliases", [])]
                )),
                "gold_doc_ids": None,
            }
            for item in selected
        ],
    }
    manifest["fingerprint"] = fingerprint(manifest)
    atomic_json(args.output, manifest)
    print(f"Wrote {len(selected)} held-out calibration questions to {args.output}")


if __name__ == "__main__":
    main()
