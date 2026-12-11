#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def build_manifest(dataset: str, raw_path: Path, reference_path: Path, corpus: Path) -> dict:
    raw = read_json(raw_path)
    reference = read_json(reference_path)
    expected = 1200 if dataset == "wqa" else 1252
    selected = raw[:expected] if dataset == "wqa" else raw
    if len(selected) != expected or len(reference) != expected:
        raise ValueError(
            f"{dataset}: expected {expected} raw/reference rows; "
            f"found {len(selected)}/{len(reference)}"
        )
    if [row["question"] for row in selected] != [row["query"] for row in reference]:
        raise ValueError(f"{dataset}: raw questions differ from SUNAR's saved question order")
    questions = []
    for raw_row, reference_row in zip(selected, reference):
        answers = [reference_row["correct_answer"]]
        raw_answer = str(raw_row.get("answer", "")).strip()
        if raw_answer and raw_answer != str(reference_row["correct_answer"]).strip():
            answers.append(raw_answer)
        questions.append(
            {
                "qid": str(raw_row.get("_id", raw_row.get("id"))),
                "question": raw_row["question"],
                "answers": answers,
                "gold_doc_ids": None,
            }
        )
    manifest = {
        "dataset": dataset,
        "corpus": {
            "path": local_path(corpus),
            "sha256": digest(corpus),
            "documents": len(read_json(corpus)),
        },
        "raw_questions": local_path(raw_path),
        "raw_questions_sha256": digest(raw_path),
        "reference": local_path(reference_path),
        "reference_sha256": digest(reference_path),
        "questions": questions,
    }
    manifest["fingerprint"] = fingerprint(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare exact SUNAR WQA/MQA manifests from this folder's copied assets."
    )
    parser.add_argument("--corpus", type=Path, default=DATA / "wiki_musique_corpus.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    sources = {
        "wqa": (
            DATA / "2wikimultihopQA/dev.json",
            DATA / "sunar_searchain_saved_evidences.json",
        ),
        "mqa": (
            DATA / "musique/dev.json",
            DATA / "sunar_searchchain_saved_evidences_mqa.json",
        ),
    }
    for dataset, (raw_path, reference_path) in sources.items():
        manifest = build_manifest(dataset, raw_path, reference_path, args.corpus)
        output = args.output_dir / f"{dataset}.json"
        atomic_json(output, manifest)
        print(f"Wrote {len(manifest['questions'])} {dataset.upper()} questions to {output}")


if __name__ == "__main__":
    main()
