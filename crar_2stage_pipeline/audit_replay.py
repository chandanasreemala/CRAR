#!/usr/bin/env python3
"""Offline feature audit and abstention-aware policy replay on forced-collection traces.

No GPU and no model calls. Parameters (delta, tau, feature weights) are chosen on
``--tune`` traces and reported on ``--eval`` traces. Run it a second time with the
two arguments swapped as a robustness check.

The four feature names are unchanged: token_confidence, answer_consistency,
evidence_support, max_ranker_relevance. An abstaining batch (a short refusal such as
"insufficient information") is treated as a non-answer: never selected, never a stop
trigger, never a vote.

Example:
  python audit_replay.py \
    --tune calibration_runs/wqa_train/$RUN/calibration/results.jsonl \
    --eval calibration_runs/wqa_calibration/$RUN/calibration/results.jsonl \
    --output replay_results/wqa.json
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from adaptive_retrieval import replay as R

PRIMARY = "aware max[weighted z]"  # fixed in advance; everything else is exploratory


def load(paths: list[str], consistency: str) -> list[list[dict]]:
    rows = []
    for path in paths:
        rows.extend(R.annotate(row, consistency) for row in R.read_jsonl(path))
    return [cands for cands in rows if cands]


def fmt(value) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def print_audit(title: str, audit: dict) -> None:
    print(f"\n== {title}")
    print(f"{'feature':22s} batch1  later   all    within-question")
    for name, v in audit.items():
        print(f"{name:22s} {fmt(v['pooled_batch1'])}  {fmt(v['pooled_later'])}  "
              f"{fmt(v['pooled_all'])}  {fmt(v['within_question'])} (n={v['within_question_n']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", nargs="+", required=True, help="traces used to choose parameters")
    parser.add_argument("--eval", nargs="+", required=True, help="held-out traces used for reporting")
    parser.add_argument("--consistency", choices=R.CONSISTENCY_VARIANTS, default="original",
                        help="how answer_consistency is computed (same feature name either way)")
    parser.add_argument("--output", help="write the full report as JSON")
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.8])
    args = parser.parse_args()

    tune, test = load(args.tune, args.consistency), load(args.eval, args.consistency)
    report: dict = {"tune_questions": len(tune), "eval_questions": len(test),
                    "consistency": args.consistency, "primary_rule": PRIMARY}

    # 1. Abstentions.
    report["abstentions"] = {"tune": R.abstention_stats(tune), "eval": R.abstention_stats(test)}
    print("\n== Abstentions (short refusals such as 'insufficient information')")
    for split, st in report["abstentions"].items():
        print(f"  {split}: {st['abstained_rate']:.1%} of batches; correct among them "
              f"{st['abstained_correct']}; batch 1 abstains {st['batch1_abstained_rate']:.1%}; "
              f"questions where every batch abstains: {st['questions_all_abstained']}")

    # 2. Feature audit on all batches and on answering batches only.
    audit_all = R.audit_features(test)
    audit_ans = R.audit_features(test, exclude_abstentions=True)
    report["feature_audit_all"], report["feature_audit_answering_only"] = audit_all, audit_ans
    print_audit(f"Feature audit on eval ({len(test)} q), ALL batches", audit_all)
    print_audit("Feature audit on eval, ANSWERING batches only (abstentions removed)", audit_ans)

    # 3. Scorers; weights = max(AUROC - 0.5, 0) per feature on tune answering batches (no learning).
    tune_audit = R.audit_features(tune, exclude_abstentions=True)
    weights = {n: max((v["pooled_all"] or 0.5) - 0.5, 0.0) for n, v in tune_audit.items()}
    weights = {n: w for n, w in weights.items() if w > 0}
    answering_tune = [[c for c in q if not c["abstained"]] for q in tune]
    stats = R.feature_stats([q for q in answering_tune if q], list(weights)) if weights else {}
    zscore = R.fixed_weight_scorer(weights, stats) if weights else R.raw_scorer
    report["weights"] = weights
    print(f"\n  weights chosen on tune (AUROC-0.5, answering batches): "
          f"{ {k: round(v, 3) for k, v in weights.items()} }")
    raw = R.raw_scorer

    # 4. Selection (all batches processed), with paired bootstrap against batch 1.
    def outcome(chooser, rows):
        return [chooser(c)["label"] for c in rows]

    batch1_labels = outcome(R.select_first, test)
    rules = {
        "batch 1": R.select_first,
        "batch 1, else first answering batch": R.aware(R.select_first),
        "max[raw]": partial(R.select_max, scorer=raw),
        "aware max[raw]": R.aware(partial(R.select_max, scorer=raw)),
        "max[weighted z]": partial(R.select_max, scorer=zscore),
        PRIMARY: R.aware(partial(R.select_max, scorer=zscore)),
        "aware vote[weighted z]": R.aware(partial(R.select_vote, scorer=zscore, offset=3.0)),
    }
    for scorer_name, scorer in (("raw", raw), ("weighted z", zscore)):
        best = max(args.deltas, key=lambda d: sum(outcome(
            R.aware(partial(R.select_incumbent, scorer=scorer, delta=d)), tune)))
        rules[f"aware incumbent[{scorer_name}] delta={best}"] = R.aware(
            partial(R.select_incumbent, scorer=scorer, delta=best))
    selection = {}
    print(f"\n== Selection, all batches processed, {len(test)} eval questions "
          f"(paired bootstrap vs batch 1)")
    for name, chooser in rules.items():
        labels = outcome(chooser, test)
        diff = R.paired_bootstrap(batch1_labels, labels)
        selection[name] = {"cover_em": sum(labels) / len(labels), **diff}
        print(f"  {name:48s} Cover-EM {sum(labels) / len(labels):.4f}  "
              f"vs batch1 {diff['diff']:+.4f} [{diff['lo']:+.4f}, {diff['hi']:+.4f}]")
    selection["oracle (any batch correct)"] = {"cover_em": R.oracle(test)}
    print(f"  {'oracle (any batch correct)':48s} Cover-EM {R.oracle(test):.4f}")
    report["selection"] = selection

    # 5. Fixed-budget reference vs. early stopping, both with the primary selection rule.
    primary = rules[PRIMARY]
    n_batches = max(len(q) for q in test)
    fixed = [R.evaluate_fixed_budget(test, k, primary) for k in (1, 2, 3, 5, n_batches)]
    report["fixed_budget"] = fixed
    print(f"\n== Fixed budget, first k batches then '{PRIMARY}'")
    for point in fixed:
        print(f"  k={point['batches']:2d}  docs {point['mean_docs']:5.1f}  Cover-EM {point['cover_em']:.4f}")

    sweeps = {}
    for name, scorer in (("raw", raw), ("weighted z", zscore)):
        values = sorted({scorer(c) for q in tune for c in q if not c["abstained"]})
        taus = sorted({values[int(q * (len(values) - 1))] for q in
                       (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98)})
        sweeps[name] = [R.evaluate_stopping(test, scorer, tau, R.aware(R.select_first),
                                            skip_abstentions=True) for tau in taus]
        print(f"\n== Early stopping, scorer={name}: stop at first answering batch with score >= tau;"
              f" fallback = first answering batch")
        for p in sweeps[name]:
            print(f"  tau={p['tau']:+.3f}  docs {p['mean_docs']:5.1f}  Cover-EM {p['cover_em']:.4f}  "
                  f"early {p['early_stop_rate']:.1%}  early-precision {fmt(p['early_precision'])}")
    report["stopping"] = sweeps

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
