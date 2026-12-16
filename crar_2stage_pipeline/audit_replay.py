#!/usr/bin/env python3
"""Offline feature audit and policy replay on forced-collection traces (no GPU).

Parameters (delta, tau, weights) are chosen on ``--tune`` traces and reported on
``--eval`` traces, so the numbers are never tuned on the data they are reported on.

Example:
  python audit_replay.py \
    --tune calibration_runs/wqa_train/$RUN/calibration/results.jsonl \
    --eval calibration_runs/wqa_calibration/$RUN/calibration/results.jsonl \
    --output replay_wqa.json
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from adaptive_retrieval import replay as R


def load(paths: list[str], consistency: str) -> list[list[dict]]:
    rows = []
    for path in paths:
        rows.extend(R.annotate(row, consistency) for row in R.read_jsonl(path))
    return [cands for cands in rows if cands]


def fmt(value) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", nargs="+", required=True, help="traces used to choose parameters")
    parser.add_argument("--eval", nargs="+", required=True, help="held-out traces used for reporting")
    parser.add_argument("--consistency", choices=R.CONSISTENCY_VARIANTS, default="original",
                        help="how answer_consistency is computed (same feature name either way)")
    parser.add_argument("--output", help="write the full report as JSON")
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    args = parser.parse_args()

    tune, test = load(args.tune, args.consistency), load(args.eval, args.consistency)
    report: dict = {"tune_questions": len(tune), "eval_questions": len(test)}

    # 1. Feature audit (reported on the eval traces).
    audit = R.audit_features(test)
    report["feature_audit"] = audit
    print(f"\n== Feature audit on eval ({len(test)} questions): AUROC vs. Cover-EM correctness")
    print(f"{'feature':20s} batch1  later   all    within-question")
    for name, value in audit.items():
        print(f"{name:20s} {fmt(value['pooled_batch1'])}  {fmt(value['pooled_later'])}  "
              f"{fmt(value['pooled_all'])}  {fmt(value['within_question'])} (n={value['within_question_n']})")

    # 2. Scorers. Weights are data-driven but unlearned: max(AUROC - 0.5, 0) on the tune split.
    tune_audit = R.audit_features(tune)
    weights = {n: max((v["pooled_all"] or 0.5) - 0.5, 0.0) for n, v in tune_audit.items()}
    weights = {n: w for n, w in weights.items() if w > 0}
    stats = R.feature_stats(tune, list(weights)) if weights else {}
    scorers = {"token_confidence*answer_consistency": R.raw_scorer}
    if weights:
        scorers["auroc_weighted_z"] = R.fixed_weight_scorer(weights, stats)
    report["auroc_weights"] = weights

    # 3. Selection policies (all batches processed).
    print("\n== Selection (all batches processed)")
    selection = {
        "batch1": R.evaluate_selection(test, R.select_first),
        "oracle_any_batch": {"cover_em": R.oracle(test)},
    }
    for name, scorer in scorers.items():
        selection[f"max[{name}]"] = R.evaluate_selection(test, partial(R.select_max, scorer=scorer))
        best_delta = max(
            args.deltas,
            key=lambda d: R.evaluate_selection(tune, partial(R.select_incumbent, scorer=scorer, delta=d))["cover_em"],
        )
        selection[f"incumbent[{name}] delta={best_delta}"] = R.evaluate_selection(
            test, partial(R.select_incumbent, scorer=scorer, delta=best_delta))
        offset = 3.0 if name.startswith("auroc") else 0.0
        selection[f"vote[{name}]"] = R.evaluate_selection(
            test, partial(R.select_vote, scorer=scorer, offset=offset))
    report["selection"] = selection
    for name, value in selection.items():
        print(f"  {name:55s} Cover-EM {value['cover_em']:.4f}")

    # 4. Early-stopping sweep: accuracy vs. documents processed.
    print("\n== Early stopping: tau sweep (fallback = batch-1 answer when no batch is confident)")
    sweeps = {}
    for name, scorer in scorers.items():
        values = sorted({scorer(c) for cands in tune for c in cands})
        taus = [values[int(q * (len(values) - 1))] for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)]
        fallback = partial(R.select_first)
        sweeps[name] = [R.evaluate_stopping(test, scorer, tau, fallback) for tau in taus]
        print(f"  scorer={name}")
        for point in sweeps[name]:
            print(f"    tau={point['tau']:.3f} Cover-EM {point['cover_em']:.4f} "
                  f"docs {point['mean_docs']:.1f} early {point['early_stop_rate']:.2%} "
                  f"early-precision {fmt(point['early_precision'])}")
    report["stopping"] = sweeps
    print("\n  reference: batch1-only costs 10 docs; full budget costs "
          f"{sum(c[-1]['docs'] for c in test) / len(test):.1f} docs")

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
