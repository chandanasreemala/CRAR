#!/usr/bin/env python3
"""Replay our stopping rule on a finished SUNAR plain run (no GPU).

Why this is exact: our method processes the same batches as SUNAR, in the same
order, with the same per-question seed, and simply stops earlier
(tests/test_sunar_equivalence.py checks the prefix property). A SUNAR run
records every batch's sampled answers, so "ours" can be read off it: take the
first batch that answers; if none does, ours falls back to SUNAR's final step,
whose answer is SUNAR's own answer.

The script also compares rule variants on the same run, e.g. the refusal word
limit (the rule counts a refusal only if it has at most 12 words).

Usage:
  python scripts/replay_stopping.py logs/pilot/qwen2.5-7b-instruct/wqa/sunar-plain
  python scripts/replay_stopping.py RUN_DIR --max-words 12 20 1000
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from nar_pipeline.metrics import generation_metrics, normalize  # noqa: E402
from nar_pipeline.stopping import is_refusal  # noqa: E402


def refusal(answer: str, max_words: int) -> bool:
    """is_refusal() with a word limit; 1000 stands for 'no limit'."""
    return is_refusal(answer, None if max_words >= 1000 else max_words)


def decide(sample_answers: list[str], max_words: int, per_sample: bool = True):
    """Same decision as stopping.batch_answer, with a word-limit parameter."""
    if not per_sample:  # ablation: plain majority over texts, then check that one answer
        keys = [normalize(a) for a in sample_answers]
        best = max(Counter(keys).values())
        answer = next(a for a, k in zip(sample_answers, keys) if Counter(keys)[k] == best)
        return answer, refusal(answer, max_words)
    answering = [a for a in sample_answers if not refusal(a, max_words)]
    if 2 * len(answering) <= len(sample_answers):
        return "", True
    counts = Counter(normalize(a) for a in answering)
    best = max(counts.values())
    return next(a for a in answering if counts[normalize(a)] == best), False


def replay(rows, max_words, per_sample=True):
    out = []
    for row in rows:
        batches = row["nar"][0]["batches"]
        stop = None
        for b in batches:
            answer, is_refusal = decide(b["sample_answers"], max_words, per_sample)
            if not is_refusal:
                stop = (b, answer)
                break
        if stop:
            b, answer = stop
            out.append({"answer": answer, "docs": b["docs_scored"], "calls": b["batch"], "stopped": True,
                        "stop_batch": b["batch"], **generation_metrics(answer, row["gold_answers"])})
        else:  # fallback = SUNAR's final step = SUNAR's answer
            sunar = row["predictions"]["plain"]
            out.append({"answer": sunar["answer"], "docs": row["docs_scored"], "calls": row["llm_calls"],
                        "stopped": False, "stop_batch": None, "cover_em": sunar["cover_em"], "f1": sunar["f1"]})
    return out


def summary(name, items):
    stops = [x["stop_batch"] for x in items if x["stopped"]]
    return (f"{name:42s} CoverEM {100 * statistics.mean(x['cover_em'] for x in items):6.2f}  "
            f"F1 {100 * statistics.mean(x['f1'] for x in items):6.2f}  docs {statistics.mean(x['docs'] for x in items):6.1f}  "
            f"LLM calls {statistics.mean(x['calls'] for x in items):5.2f}  stopped {100 * len(stops) / len(items):5.1f}%  "
            f"stop batches {dict(sorted(Counter(stops).items()))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="a sunar-plain run folder (with results.jsonl)")
    p.add_argument("--max-words", type=int, nargs="+", default=[1000, 12, 20, 30],
                   help="refusal word limits to compare; 1000 = no limit (the chosen rule)")
    args = p.parse_args()
    rows = [json.loads(line) for line in (args.run_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    config = json.loads((args.run_dir / "config.json").read_text())
    if config["method"] != "sunar" or config["reasoning"] != "plain":
        raise SystemExit("replay needs a sunar-plain run")
    print(f"{args.run_dir}  ({len(rows)} questions, prompt={config['batch_prompt']}, samples={config['samples_per_batch']})\n")
    sunar = [{"cover_em": r["predictions"]["plain"]["cover_em"], "f1": r["predictions"]["plain"]["f1"],
              "docs": r["docs_scored"], "calls": r["llm_calls"], "stopped": False, "stop_batch": None} for r in rows]
    print(summary("SUNAR plain (full budget)", sunar))
    first = [r["nar"][0]["batches"][0] for r in rows]
    print(summary("Batch 1 only (majority answer)",
                  [{"answer": a, "docs": b["docs_scored"], "calls": 1, "stopped": True, "stop_batch": 1,
                    **generation_metrics(a, r["gold_answers"])}
                   for r, b in zip(rows, first) for a in [decide(b["sample_answers"], 10**6)[0] or b["sample_answers"][0]]]))
    for w in args.max_words:
        label = "no limit" if w >= 1000 else f"<= {w} words"
        print(summary(f"Ours, refusal {label}, per-sample vote", replay(rows, w)))
    print(summary("Ours, no limit, text majority (ablation)", replay(rows, 1000, per_sample=False)))

    all_batches = [b for r in rows for b in r["nar"][0]["batches"]]
    samples = [a for b in all_batches for a in b["sample_answers"]]
    no_marker = sum(b.get("samples_without_final_answer", 0) for b in all_batches)
    print(f"\nsamples: {len(samples)}; without a [Final Answer] line: {no_marker} ({100 * no_marker / len(samples):.1f}%)")
    for w in args.max_words:
        print(f"  refusal rate per sample, <= {w} words: {100 * sum(refusal(a, w) for a in samples) / len(samples):.1f}%")
    long_refusals = [a for a in samples if refusal(a, 10**6) and not refusal(a, 12)]
    print(f"  refusals longer than 12 words: {len(long_refusals)}; examples:")
    for a in long_refusals[:5]:
        print("   -", a[:140])


if __name__ == "__main__":
    main()
