# Work tracker (mirror of the intended GitHub issues)

Priority order: do the lowest P number that is not done. Update the status and
date here whenever an item changes, and add a matching entry to the README
"Update log". The same list exists as GitHub issues (https://github.com/chandanasreemala/CRAR/issues): P0=#1 (closed), P1=#2, P2=#3, P3=#4, P4=#5, P5=#6.

| # | Status | Title | Depends on |
|---|---|---|---|
| P0 | DONE 2026-12-16 | Offline replay harness and feature audit tooling | none |
| P1 | DONE 2026-12-16 | Run the feature audit on real WQA traces; report which signals carry information | P0 |
| P2 | DONE 2026-12-16 | Abstention-aware batch selection and stopping (training-free) | P1 |
| P3 | DONE 2026-12-16 (negative result) | Find a feature signal that works among answering batches; none beat "stop at the first answering batch" | P2 |
| P4 | CODE DONE 2026-12-16; test-set run TODO (GPU) | Abstention-aware stopping in the live pipeline (5-question live check matches the replay); untouched WQA and MQA test run still to do | P2 |
| P5 | TODO | Matched-budget control: graph neighbors vs next SPLADE ranks (GPU) | P4 |
| P6 | TODO | Evidence carry-over: keep the best documents so far in later batches (GPU) | P4 |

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

## P3: Signal among answering batches
After P2, the replay stopping curve exists and a confidence threshold does not beat the parameter-free rule "stop at the first batch that answers" (about 12-14 documents, about 45-47% Cover-EM on WQA). Among answering batches no feature is a strong signal (AUROC about 0.4-0.64). Try the optional `--consistency soft` and `evidence_support` variants (same feature names) and keep one only if it beats that rule on both splits.

## P3 result (DONE, negative)
None of six candidate signals passed the pre-set criterion on both splits. Weak real signals: `max_ranker_relevance` and `answer_consistency[soft]` (within-question AUROC about 0.58-0.64). Selecting by them does not beat the first answering batch, and stopping on agreement between batches is worse. About 12-13% of questions have a later answering batch that is right while the first is wrong, but no feature finds it. See the README entry "P3".

## P4: Live pipeline and held-out test (GPU)
Port the winning features and rules into `pipeline.py`, keeping the calibrator
interface compatible. Run the untouched WQA and MQA test sets once; report
Cover-EM, F1, documents processed, early-stop precision/coverage, and a
fixed-three-batch comparison.

## P5: Matched-budget control (GPU)
Same batch size and budget, but batch k taken from SPLADE ranks 10(k-1)+1..10k
instead of graph neighbors, to isolate the graph's contribution. Optionally
carry top seed documents into later batches (+4.08 pp on WQA in three-stage).

## P6: Evidence carry-over (GPU)
Hypothesis from P3: the remaining headroom needs better evidence, not better confidence. Keep the top documents found so far (for example the top 5 by cross-encoder score) in every later batch, so the generator sees hop-1 and hop-2 documents together instead of each batch alone. Compare with "stop at the first answering batch" on the same budget. Three-stage CRAR, which kept five seed slots, gained +4.08 pp on WQA.

- P5 (matched-budget graph vs SPLADE-next): run on WQA calibration, graph +0.71 pts, CI [-0.71, +2.38], not significant. See README 2026-12-16 (P5).

## Status at end of 2026-12-16
- DONE: P0, P1, P2, P3 (closed). P4 code and 5-question live test done; held-out test-set run still open (#5).
- P5 (#6): WQA calibration run done, graph vs SPLADE-next not significant (+0.71, CI [-0.71, +2.38]); left open for MQA.
- Tomorrow: P6 carry-over (#7), splade_next unit test, logistic-on-answering-batches check, then P4 held-out run. See README "end of day".

## New pipeline (2026-12-17): `early_stop_nar/`
The main experiment moved to `early_stop_nar/`: SUNAR's retrieval code unchanged plus the training-free stop "stop at the first batch whose answer is not a refusal", compared with SUNAR on the same model and test sets. P0-P3 above are done and closed on GitHub. P4-P6 belong to the old two-stage design; they stay open and are superseded in practice by N2-N5 (close them if you agree).

| # | GitHub | Status | Title | Depends on |
|---|---|---|---|---|
| N1 | #8 | TODO | Check the 10% of sampled answers with no `[Final Answer]` line | none |
| N2 | #9 | TODO (GPU) | Full runs, Qwen2.5-7B: SUNAR plain vs ours plain, WQA and MQA | N1 |
| N3 | #10 | TODO (GPU) | Same on Llama-3.1-8B | N1 |
| N4 | #11 | TODO (GPU) | Self-Ask (+MER): SUNAR vs ours | N2 |
| N5 | #12 | TODO | Analysis: refusal-limit and 1-sample ablations, confidence intervals, random-stop control | N2 |
| N6 | #13 | TODO (GPU) | Finish incomplete Qwen baselines (Single-RAG, DRAGIN) | none |
| N7 | #14 | BLOCKED | SearChain + SUNAR / + ours (SearChain code missing) | none |
| N8 | #15 | TODO | GPT-3.5-turbo rows (needs an OpenAI key) | none |
| N9 | #16 | FUTURE | Trained four-feature confidence vs the refusal rule, same test sets | N2 |

Done on 2026-12-17: folder built, tests pass (14), test sets and SPLADE lists frozen, every old result rescored into one table, 32-question pilot read (SUNAR's prompt produces refusals, 54.8% of sampled answers), refusal length limit removed by the user's choice.

## Re-plan (2026-12-21)
Closed as not planned: #5, #6, #7 (old two-stage design). Closed as replaced: #12 (by #20 and #22).
Order of work:
1. #8 missing final-answer lines, #17 token logging
2. #18 boundary answers, tested on the pilot
3. #9 full SUNAR runs on Qwen (GPU), then #18 on them
4. #19 step table, #20 policy table and figure
5. #21 verification baseline, #22 ablations, #13 baselines
6. #10 Llama, #11 Self-Ask
Alongside: #23 framing. Waiting: #14 (code), #15 (key), #16 (future).

Progress 2026-12-21: #8 cause found (256-token limit), decision on keeping it open. #17 code and unit test done (15 tests pass), GPU check pending.
Progress 2026-12-21 (later): #8 and #17 done and closed; 256-token limit kept. GPU memory is tight for #9 (a 10-sample run hit out-of-memory).
Progress 2026-12-21 (later): #18 script written and tested without GPU; pilot run pending.
