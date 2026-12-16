#!/usr/bin/env python3
"""P3: is there a feature signal among answering batches that beats "stop at the first answering batch"?

No GPU, no training, no parameters tuned (every number is a plain evaluation on one split).
Each split is evaluated on its own so a result has to hold on both.

Pass criterion, fixed before looking at the numbers. A candidate signal is kept only if, on EVERY
split given:
  (1) its mean within-question AUROC among answering batches has a 95% bootstrap interval above 0.5, and
  (2) choosing the answering batch with the highest value beats the first answering batch, with a
      paired-bootstrap 95% interval for the Cover-EM difference above 0.

The four feature names are unchanged. Two optional formulations keep their feature's name and are
shown as `name[variant]`: answer_consistency[soft] and evidence_support[exact].

Example:
  python p3_signal.py \
    calibration_runs/wqa_train/$RUN/calibration/results.jsonl \
    calibration_runs/wqa_calibration/$RUN/calibration/results.jsonl \
    --output replay_results/wqa_p3_signal.json
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from adaptive_retrieval import replay as R

CANDIDATES = [
    "token_confidence",
    "answer_consistency",
    "answer_consistency[soft]",
    "evidence_support",
    "evidence_support[exact]",
    "max_ranker_relevance",
]


def load(path: str) -> list[list[dict]]:
    rows = []
    for row in R.read_jsonl(path):
        base = R.annotate(row)
        variant = R.annotate(row, "soft", "exact")
        for c, v in zip(base, variant):
            c["features"]["answer_consistency[soft]"] = v["features"]["answer_consistency"]
            c["features"]["evidence_support[exact]"] = v["features"]["evidence_support"]
        rows.append(base)
    return [r for r in rows if r]


def first_answering(cands):
    return R.usable(cands)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+", help="results.jsonl files; each is evaluated separately")
    parser.add_argument("--output")
    args = parser.parse_args()

    report: dict = {"splits": {}, "criterion": "kept only if both (1) and (2) hold on every split"}
    passed: dict[str, list[bool]] = {name: [] for name in CANDIDATES}

    for path in args.splits:
        rows = load(path)
        n = len(rows)
        s0 = [first_answering(q)["label"] for q in rows]
        s0_stop = [R.replay_stopping(q, lambda c: 0.0, float("-inf"), R.aware(R.select_first),
                                     skip_abstentions=True) for q in rows]
        out: dict = {"questions": n}
        print(f"\n######## {path}  ({n} questions)")

        # Headroom among answering batches.
        ans_oracle = sum(any(c["label"] for c in R.answering(q)) for q in rows) / n
        s0_wrong_later_right = sum(
            1 for q in rows if not first_answering(q)["label"] and any(c["label"] for c in R.answering(q)))
        distinct = [len({R.normalize(c["answer"]) for c in R.answering(q)}) for q in rows]
        out["reference"] = {
            "first_answering_em": sum(s0) / n,
            "stop_first_answering_docs": sum(o[1] for o in s0_stop) / n,
            "oracle_any_answering_em": ans_oracle,
            "oracle_any_batch_em": R.oracle(rows),
            "first_answer_wrong_but_later_answering_right": s0_wrong_later_right / n,
            "questions_with_2plus_distinct_answers": sum(d >= 2 for d in distinct) / n,
        }
        ref = out["reference"]
        print(f"  first answering batch: Cover-EM {ref['first_answering_em']:.4f} at "
              f"{ref['stop_first_answering_docs']:.1f} docs (stop rule)")
        print(f"  headroom: oracle over answering batches {ans_oracle:.4f}; first answer wrong but a "
              f"later answering batch right on {ref['first_answer_wrong_but_later_answering_right']:.1%} of questions; "
              f"{ref['questions_with_2plus_distinct_answers']:.1%} of questions have 2+ distinct answers")

        # Candidate signals.
        out["signals"] = {}
        print(f"\n  {'signal':26s} within-q AUROC [95% CI]   pooled   select-by-max vs first answer      keep?")
        for name in CANDIDATES:
            aucs = R.within_question_aucs(rows, name)
            mean, lo, hi = R.bootstrap_mean_ci(aucs)
            answering_cands = [c for q in rows for c in R.answering(q)]
            pooled = R.auroc([c["features"][name] for c in answering_cands],
                             [c["label"] for c in answering_cands])
            chooser = R.aware(partial(R.select_max, scorer=lambda c, name=name: c["features"][name]))
            labels = [chooser(q)["label"] for q in rows]
            diff = R.paired_bootstrap(s0, labels)
            ok = lo > 0.5 and diff["lo"] > 0
            passed[name].append(ok)
            out["signals"][name] = {
                "within_question_auroc": mean, "ci": [lo, hi], "n_questions": len(aucs),
                "pooled_auroc": pooled, "select_max_em": sum(labels) / n, "diff_vs_first_answer": diff,
                "passes": ok,
            }
            print(f"  {name:26s} {mean:.3f} [{lo:.3f}, {hi:.3f}] (n={len(aucs)})  {pooled:.3f}   "
                  f"{sum(labels) / n:.4f} ({diff['diff']:+.4f} [{diff['lo']:+.4f}, {diff['hi']:+.4f}])   "
                  f"{'yes' if ok else 'no'}")

        # Feature-free idea: stop once two answering batches agree.
        ag = [R.stop_on_agreement(q, 2) for q in rows]
        ag_labels = [a[0]["label"] for a in ag]
        diff = R.paired_bootstrap(s0, ag_labels)
        stopped = [a for a in ag if a[2] == "agreement"]
        out["agreement_stop"] = {
            "cover_em": sum(ag_labels) / n, "mean_docs": sum(a[1] for a in ag) / n,
            "stopped_on_agreement": len(stopped) / n,
            "precision_when_stopped": sum(a[0]["label"] for a in stopped) / max(1, len(stopped)),
            "diff_vs_first_answer": diff,
        }
        a = out["agreement_stop"]
        print(f"\n  stop when two answering batches agree: Cover-EM {a['cover_em']:.4f} at {a['mean_docs']:.1f} docs "
              f"(vs first answer {diff['diff']:+.4f} [{diff['lo']:+.4f}, {diff['hi']:+.4f}]); "
              f"{a['stopped_on_agreement']:.1%} stop on agreement, precision there {a['precision_when_stopped']:.3f}")

        out["fixed_budget_first_answering"] = [
            R.evaluate_fixed_budget(rows, k, R.aware(R.select_first)) for k in (1, 2, 3, 5)]
        report["splits"][path] = out

    report["kept"] = {name: all(v) and len(v) == len(args.splits) for name, v in passed.items()}
    print("\n== Kept after all splits:",
          [name for name, keep in report["kept"].items() if keep] or "none")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
