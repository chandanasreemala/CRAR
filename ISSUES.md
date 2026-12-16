# Work tracker (mirror of the intended GitHub issues)

Priority order: do the lowest P number that is not done. Update the status and
date here whenever an item changes, and add a matching entry to the README
"Update log". The same list exists as GitHub issues (https://github.com/chandanasreemala/CRAR/issues): P0=#1 (closed), P1=#2, P2=#3, P3=#4, P4=#5, P5=#6.

| # | Status | Title | Depends on |
|---|---|---|---|
| P0 | DONE 2026-12-16 | Offline replay harness and feature audit tooling | none |
| P1 | DONE 2026-12-16 | Run the feature audit on real WQA traces; report which signals carry information | P0 |
| P2 | TODO (next) | Abstention-aware batch selection and stopping (training-free) | P1 |
| P3 | TODO | Replace precision-target thresholds with an accuracy-vs-documents stopping curve | P2 |
| P4 | TODO | Wire the chosen features and rules into the live pipeline; run the held-out test (GPU) | P2, P3 |
| P5 | TODO | Matched-budget control: graph neighbors vs next SPLADE ranks (GPU) | P4 |

## P0: Offline replay harness and feature audit tooling (DONE 2026-12-16)
Why: raw-confidence selection (35.32% Cover-EM) is below keeping batch 1
(43.63%); the any-batch oracle is 58.83%. Diagnose features and rules first.
Delivered: `adaptive_retrieval/replay.py`, `audit_replay.py`, `tests/test_replay.py`
(8 tests pass). Verified on synthetic traces only; no real results yet.

## P1: Feature audit on real WQA traces
Run `audit_replay.py` (tune: training traces, eval: calibration traces; 435 and
420 questions, partial collection). Report per-feature AUROC (batch 1, later,
all, within-question), check feature signs, and compare with the logistic model
and a small gradient-boosted model. If all are similar, the features are the
bottleneck. Repeat on MQA when traces exist.

## P2: Abstention-aware selection and stopping
P1 showed that about 28% of batch answers are abstentions ("insufficient information") given very high confidence, which inverts `token_confidence` and `answer_consistency`. Treat abstentions as non-answers: never select, stop on, or vote for them.
Choose delta and the scorer on tune traces, report on held-out traces. Compare
batch 1, raw max, incumbent/challenger, and weighted vote. Keep a rule only if
it beats batch 1 on held-out questions.

## P3: Stopping curve instead of a precision target
The "90% precision, at least 10 accepted" rule gave 10.7% early exits on WQA and
0% on MQA (three-stage). Report Cover-EM, mean documents, early-stop rate and
early-stop precision across a tau sweep; pick tau within a stated accuracy
tolerance of the full-budget result.

## P4: Live pipeline and held-out test (GPU)
Port the winning features and rules into `pipeline.py`, keeping the calibrator
interface compatible. Run the untouched WQA and MQA test sets once; report
Cover-EM, F1, documents processed, early-stop precision/coverage, and a
fixed-three-batch comparison.

## P5: Matched-budget control (GPU)
Same batch size and budget, but batch k taken from SPLADE ranks 10(k-1)+1..10k
instead of graph neighbors, to isolate the graph's contribution. Optionally
carry top seed documents into later batches (+4.08 pp on WQA in three-stage).
