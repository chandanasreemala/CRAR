#!/usr/bin/env python3
"""Rebuild the results tables in README.md from results_registry.json.

Every source, old or new, is rescored here with nar_pipeline/metrics.py against
the frozen test sets in data/, so all numbers use the same Cover-EM and F1.
A row whose run does not exist yet is printed with "not run".

Usage:  python scripts/results_table.py          (rewrites the block between the RESULTS markers)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SUNAR = PROJECT.parent
sys.path.insert(0, str(PROJECT))

from nar_pipeline.data import read_json, test_set  # noqa: E402
from nar_pipeline.metrics import extract_answer, generation_metrics  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
MODEL_NAMES = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "gpt35": "GPT-3.5-turbo"}


def resolve(path: str) -> Path:
    return SUNAR / path[len("SUNAR/"):] if path.startswith("SUNAR/") else PROJECT / path


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score(dataset: str, spec: dict | None) -> dict | None:
    """{'n', 'total', 'cover_em', 'f1', optional cost fields} or None if not run."""
    if not spec:
        return None
    questions = test_set(dataset)
    total = len(questions)
    gold = {q["qid"]: q["answers"] for q in questions}
    kind = spec["kind"]
    if kind == "reported":
        return {"reported": True, "cover_em": spec["cover_em"], "f1": spec.get("f1"), "n": None, "total": total}
    if kind == "dragin_family":
        path = resolve(spec["path"]) / "results.jsonl"
        if not path.exists():
            return None
        preds = [(r["qid"], r["model_response"]) for r in jsonl(path)]
    elif kind == "crar3":
        path = resolve(spec["path"]) / "results.jsonl"
        if not path.exists():
            return None
        preds = [(r["qid"], r["answer"]) for r in jsonl(path)]
    elif kind == "sunar_json":
        path = resolve(spec["path"])
        if not path.exists():
            return None
        rows = read_json(path)
        if len(rows) > total:
            raise ValueError(f"{path}: more rows than the test set")
        for row, q in zip(rows, questions):  # SUNAR files carry no ids; they follow the test-set order
            if row["query"].strip().lower() != q["question"].strip().lower():
                raise ValueError(f"{path}: order differs from the test set at {q['qid']}")
        preds = [(q["qid"], extract_answer(str(row[spec["field"]]))) for row, q in zip(rows, questions)]
    elif kind == "nar":
        path = PROJECT / "results" / spec["run"] / "results.jsonl"
        if not path.exists():
            return None
        rows = jsonl(path)
        if not rows:
            return None
        variant = spec["prediction"]
        result = _mean_metrics([(r["qid"], r["predictions"][variant]["answer"]) for r in rows], gold, total)
        result["docs"] = statistics.mean(r["docs_scored"] for r in rows)
        result["llm_calls"] = statistics.mean(r["llm_calls"] for r in rows)
        loops = [s for r in rows for s in r["stopped_early"]]
        result["early_stop"] = 100 * sum(loops) / len(loops) if loops else None
        return result
    else:
        raise ValueError(f"unknown kind {kind}")
    return _mean_metrics(preds, gold, total)


def _mean_metrics(preds, gold, total):
    scores = [generation_metrics(p, gold[qid]) for qid, p in preds]
    return {"n": len(scores), "total": total,
            "cover_em": 100 * statistics.mean(s["cover_em"] for s in scores),
            "f1": 100 * statistics.mean(s["f1"] for s in scores)}


def cell(result):
    if result is None:
        return "not run"
    text = f"{result['cover_em']:.2f}"
    text += f" / {result['f1']:.2f}" if result.get("f1") is not None else " / –"
    if result.get("reported"):
        text += " (paper)"
    elif result["n"] != result["total"]:
        text += f" (n={result['n']}/{result['total']})"
    return text


def cost(result):
    if not result or result.get("docs") is None:
        return "–"
    stop = f", stop {result['early_stop']:.0f}%" if result.get("early_stop") is not None else ""
    return f"{result['docs']:.1f} docs, {result['llm_calls']:.1f} calls{stop}"


def build() -> str:
    registry = read_json(PROJECT / "results_registry.json")
    out = ["Cover-EM / F1 in %. Each cell: WQA test (1,200 questions) or MQA test (1,252). "
           "\"docs\" = documents scored per question, \"calls\" = LLM generation calls per question, "
           "\"stop\" = share of NAR loops that stopped early. Regenerate with `python scripts/results_table.py`.", ""]
    for group in registry["groups"]:
        out += [f"#### {group['title']}", "",
                "| Method | Model | WQA | MQA | WQA cost | MQA cost | Note |", "|---|---|---|---|---|---|---|"]
        for row in group["rows"]:
            wqa, mqa = score("wqa", row.get("wqa")), score("mqa", row.get("mqa"))
            if row.get("wqa") is None and row.get("mqa") is None:
                wqa_cell = mqa_cell = "–"
            else:
                wqa_cell = cell(wqa) if row.get("wqa") else "not run"
                mqa_cell = cell(mqa) if row.get("mqa") else "not run"
            out.append(f"| {row['method']} | {MODEL_NAMES[row['model']]} | {wqa_cell} | {mqa_cell} | "
                       f"{cost(wqa)} | {cost(mqa)} | {row.get('note', '')} |")
        out.append("")
    return "\n".join(out)


def main():
    table = build()
    readme = PROJECT / "README.md"
    text = readme.read_text()
    if START not in text or END not in text:
        raise SystemExit("README.md has no RESULTS markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{table}\n{END}{tail}")
    print(table)


if __name__ == "__main__":
    main()
