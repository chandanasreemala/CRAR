#!/usr/bin/env python3
"""Create deterministic, query-group-disjoint experiment manifests.

The first 1,200 WQA development questions and first 1,252 MQA development
questions are immutable test sets.  Train/calibration/dev/validation groups are
allocated as whole connected components, so a related group can never be split.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from crar.io_utils import atomic_json, digest, fingerprint, read_json


HERE = Path(__file__).resolve().parent
DATA = HERE / "assets/data"
SPLIT_SIZES = {"train": 2000, "calibration": 500, "dev": 500, "validation": 500}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "what", "when", "where", "which", "who", "why", "with",
}


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array or JSONL records in {path}")
    return rows


def qid(row: dict) -> str:
    value = row.get("_id", row.get("id"))
    if value is None:
        raise KeyError("Question has neither '_id' nor 'id'")
    return str(value)


def normalized_tokens(question: str) -> tuple[str, ...]:
    words = re.findall(r"[a-z0-9]+", question.casefold())
    content = tuple(word for word in words if word not in STOP_WORDS)
    return content or tuple(words)


def relation_keys(dataset: str, row: dict) -> set[str]:
    """Dataset-native identifiers defining question families."""
    keys = {
        f"id:{qid(row)}",
        f"text:{' '.join(normalized_tokens(row['question']))}",
    }
    if dataset == "wqa":
        entity_ids = row.get("entity_ids", "")
        if isinstance(entity_ids, str):
            keys.update(f"entity:{value}" for value in entity_ids.split("_") if value)
        for fact in row.get("evidences_id", []):
            if isinstance(fact, list):
                keys.update(
                    f"entity:{value}" for value in (fact[:1] + fact[2:3]) if value
                )
    else:
        for part in row.get("question_decomposition", []):
            if part.get("id") is not None:
                keys.add(f"decomposition:{part['id']}")
    return keys


class Components:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left


def query_groups(dataset: str, rows: list[dict], near_duplicate_jaccard: float) -> list[list[int]]:
    components = Components(len(rows))
    key_owner: dict[str, int] = {}
    token_sets: list[frozenset[str]] = []
    pair_postings: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        for key in relation_keys(dataset, row):
            owner = key_owner.setdefault(key, index)
            components.union(index, owner)
        tokens = frozenset(normalized_tokens(row["question"]))
        token_sets.append(tokens)
        # Two shared content words are a cheap, complete candidate filter for
        # Jaccard >= 0.8 (except one-word questions, handled by the text key).
        for pair in combinations(sorted(tokens), 2):
            pair_postings[pair].append(index)

    checked: set[tuple[int, int]] = set()
    for postings in pair_postings.values():
        for left, right in combinations(postings, 2):
            pair = (left, right)
            if pair in checked:
                continue
            checked.add(pair)
            union = token_sets[left] | token_sets[right]
            similarity = len(token_sets[left] & token_sets[right]) / len(union)
            if similarity >= near_duplicate_jaccard:
                components.union(left, right)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        grouped[components.find(index)].append(index)
    return list(grouped.values())


def choose_exact_groups(groups: list[list[int]], target: int) -> tuple[list[list[int]], list[list[int]]]:
    """Select whole groups totalling target using bounded subset-sum."""
    parents: dict[int, tuple[int, int] | None] = {0: None}
    for group_index, group in enumerate(groups):
        size = len(group)
        for total in sorted(list(parents), reverse=True):
            new_total = total + size
            if new_total <= target and new_total not in parents:
                parents[new_total] = (total, group_index)
        if target in parents:
            break
    if target not in parents:
        raise ValueError(
            f"Cannot allocate exactly {target} queries without splitting a related-query group"
        )
    selected_indices = set()
    total = target
    while total:
        previous, group_index = parents[total]  # type: ignore[misc]
        selected_indices.add(group_index)
        total = previous
    return (
        [group for index, group in enumerate(groups) if index in selected_indices],
        [group for index, group in enumerate(groups) if index not in selected_indices],
    )


def answers(row: dict, reference_answer: str | None = None) -> list[str]:
    values = []
    if reference_answer:
        values.append(str(reference_answer))
    if row.get("answer") is not None:
        values.append(str(row["answer"]))
    values.extend(str(value) for value in row.get("answer_aliases", []))
    return list(dict.fromkeys(value for value in values if value.strip()))


def manifest(dataset: str, split: str, rows: list[dict], corpus: Path, sources: list[Path],
             group_ids: dict[str, str], reference_answers: dict[str, str] | None = None) -> dict:
    payload = {
        "dataset": dataset,
        "split": split,
        "split_policy": "query_group_connected_components",
        "sources": [{"path": str(path.resolve()), "sha256": digest(path)} for path in sources],
        "corpus": {
            "path": str(corpus.resolve()),
            "sha256": digest(corpus),
            "documents": len(read_json(corpus)),
        },
        "questions": [
            {
                "qid": qid(row),
                "question": row["question"],
                "answers": answers(row, (reference_answers or {}).get(qid(row))),
                "gold_doc_ids": None,
                "query_group": group_ids[qid(row)],
            }
            for row in rows
        ],
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def prepare_dataset(dataset: str, pool_path: Path, test_path: Path, reference_path: Path,
                    corpus: Path, output_dir: Path, test_size: int, seed: int,
                    near_duplicate_jaccard: float) -> None:
    pool_rows, test_source = read_rows(pool_path), read_rows(test_path)
    if len(test_source) < test_size:
        raise ValueError(f"{dataset}: test source has only {len(test_source)} rows")
    test_rows = test_source[:test_size]
    combined = test_rows + pool_rows
    groups = query_groups(dataset, combined, near_duplicate_jaccard)
    test_indices = set(range(test_size))
    test_group_roots = {number for number, group in enumerate(groups) if test_indices & set(group)}
    eligible_groups = []
    excluded = 0
    for number, group in enumerate(groups):
        pool_members = [index - test_size for index in group if index >= test_size]
        if not pool_members:
            continue
        if number in test_group_roots:
            excluded += len(pool_members)
        else:
            eligible_groups.append(pool_members)
    random.Random(seed).shuffle(eligible_groups)

    selected: dict[str, list[list[int]]] = {}
    remaining = eligible_groups
    for split, size in SPLIT_SIZES.items():
        selected[split], remaining = choose_exact_groups(remaining, size)

    group_ids: dict[str, str] = {}
    for number, group in enumerate(groups):
        for index in group:
            group_ids[qid(combined[index])] = f"{dataset}-group-{number:06d}"
    reference = read_json(reference_path)
    if len(reference) != test_size:
        raise ValueError(f"{dataset}: expected {test_size} reference rows, found {len(reference)}")
    if [row["question"] for row in test_rows] != [row["query"] for row in reference]:
        raise ValueError(f"{dataset}: test source order differs from the SUNAR reference")
    reference_answers = {qid(row): str(ref["correct_answer"]) for row, ref in zip(test_rows, reference)}

    test_manifest = manifest(
        dataset, "test", test_rows, corpus, [test_path, reference_path], group_ids,
        reference_answers,
    )
    atomic_json(output_dir / f"{dataset}_test.json", test_manifest)
    for split, split_groups in selected.items():
        indices = [index for group in split_groups for index in group]
        split_rows = [pool_rows[index] for index in indices]
        atomic_json(
            output_dir / f"{dataset}_{split}.json",
            manifest(dataset, split, split_rows, corpus, [pool_path, test_path], group_ids),
        )
    print(
        f"{dataset}: test={test_size}, train=2000, calibration=500, dev=500, "
        f"validation=500; excluded {excluded} pool queries related to test"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-duplicate-jaccard", type=float, default=0.80)
    parser.add_argument("--corpus", type=Path, default=DATA / "wiki_musique_corpus.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "prepared/splits")
    args = parser.parse_args()
    if not 0 < args.near_duplicate_jaccard <= 1:
        parser.error("--near-duplicate-jaccard must be in (0, 1]")
    prepare_dataset(
        "wqa", DATA / "2wikimultihopQA/dev.json", DATA / "2wikimultihopQA/dev.json",
        HERE / "assets/reference_results/searchain_sunar_wqa.json", args.corpus,
        args.output_dir, 1200, args.seed, args.near_duplicate_jaccard,
    )
    prepare_dataset(
        "mqa", DATA / "musique/musique_ans_v1.0_train.jsonl", DATA / "musique/dev.json",
        HERE / "assets/reference_results/searchain_sunar_mqa.json", args.corpus,
        args.output_dir, 1252, args.seed, args.near_duplicate_jaccard,
    )


if __name__ == "__main__":
    main()
