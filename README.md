# CRAR: Calibrated Adaptive Retrieval for Multi-Hop QA

## Goal

Can answer confidence help a retrieval-augmented QA system maintain answer
quality while reducing evidence processing? CRAR tests two ways to decide when
to stop and how to select an answer when the retrieval budget runs out.

## Methodology

- **Three-stage CRAR** tries a closed-book answer, an answer from the top 10
  cross-encoder-reranked SPLADE candidates, and up to five rounds of
  neighborhood-aware retrieval (NAR). The final experiment trained separate
  XGBoost correctness classifiers for all three stages. It fitted post-hoc
  sigmoid calibration where indicated by the calibration split and tuned the
  early exits in cascade order on development data.
- **Two-stage CRAR** uses the first 10 SPLADE documents, then evaluates fresh
  batches of up to 10 unseen graph neighbors under a 100-document budget.
  Graph-expansion priority multiplies document relevance by batch confidence
  and divides by the number of distinct sampled answers. The implementation
  fits separate logistic classifiers for the first batch and later batches,
  with sigmoid calibration and two stopping thresholds. With no confident
  exit, it returns the highest-scoring batch.
- Both systems compute token confidence, sampled-answer agreement, answer
  token overlap with the evidence, and maximum reranker relevance.

## Experimental design

The shared SUNAR corpus contains 563,424 documents. The three-stage runs used
Qwen2.5-7B-Instruct on fixed test sets of 1,200 2WikiMultiHopQA questions (WQA)
and 1,252 MuSiQue questions (MQA). Each dataset used query-group-disjoint splits
of 2,000 training queries and 500 each for calibration, threshold development,
and validation. The development policy targeted 90% empirical precision with
at least 10 accepted questions. Reported answer metrics are Cover-EM
(normalized answer containment) and token F1.

## Baseline implementation and results

The source workspace runs the four controls through
`SUNAR/baseline_experiments/run.py`. Its `source_adapter.py` loads classes
from the sibling `DRAGIN/src/generate.py` and the six WikiMultiHopQA
demonstrations from `DRAGIN/src/data.py`. The adapter supplies the prepared
SUNAR questions, model-loading compatibility, and online
`naver/splade_v2_max` retrieval. The baseline runner uses a 64-token generation
limit and up to three passages per retrieval event. `prepare.py` creates
the evaluation manifests and supporting-document labels, `splade_index.py`
builds the index, and `evaluate.py` aggregates the per-question outputs.
Baseline reproduction requires those workspace folders and assets.

The table gives Cover-EM / F1 in percent on the completed question sets.

| Method | Implementation | Backbone | WQA | MQA |
|---|---|---|---:|---:|
| No-RAG | `BasicRAG` generates without retrieval | Llama-3.1-8B-Instruct | 31.42 / 24.36 | 10.94 / 16.33 |
| Single-retrieval RAG | `SingleRAG` retrieves once using the question | Llama-3.1-8B-Instruct | 39.92 / 34.34 | 16.45 / 20.78 |
| FLARE | `TokenRAG` triggers retrieval from low-probability generated tokens | Llama-3.1-8B-Instruct | 33.67 / 26.18 | 13.58 / 17.09 |
| DRAGIN, threshold 1.0 | `AttnWeightRAG` triggers retrieval using attention-weighted token entropy and content words | Llama-3.1-8B-Instruct | 32.83 / 21.82 | 11.82 / 9.90 |
| DRAGIN, threshold 0.8 | Same method with a lower trigger threshold | Llama-3.1-8B-Instruct | 32.83 / 22.57 | 11.90 / 11.39 |
| DRAGIN, threshold 0.1 | Same method with a lower trigger threshold | Llama-3.1-8B-Instruct | 33.08 / 27.25 | 13.10 / 18.16 |
| FLARE | Qwen rerun | Qwen2.5-7B-Instruct | 31.33 / 17.45 | 9.03 / 10.38 |
| Three-stage CRAR | `plain-crar`, XGBoost 2K run | Qwen2.5-7B-Instruct | 37.75 / 24.46 | 20.21 / 19.20 |

Baseline values come from the saved `summary.tsv` tables and Qwen FLARE
records. The Qwen DRAGIN run recorded five WQA questions, and the Qwen baseline
suite remains incomplete. Backbone, prompt, and generation-budget differences
limit attribution across methods. Original Searchain+SUNAR is an additional
reference from saved SUNAR outputs. The three-stage `evaluate.py` aligns and
scores those references against exported CRAR answers.

### Three-stage stopping results

| Test set | Closed-book exits | Initial retrieval exits | NAR exits | Budget exhausted |
|---|---:|---:|---:|---:|
| WQA (1,200) | 0 | 115 | 13 | 1,072 (89.3%) |
| MQA (1,252) | 0 | 0 | 0 | 1,252 (100%) |

On WQA validation, initial retrieval accepted 66 of 500 questions at 90.91%
precision and NAR accepted another 13 at 92.31%. On MQA development data,
every stage missed the target precision at the minimum acceptance count,
which disabled all early exits.

## Ablation

### Stage 3 contribution in three-stage CRAR

Stage 3 expands up to 10 sources per round, taking up to 10 graph neighbors
per source. It ranks candidates using direct question relevance, inherited
relevance from the source and graph edge, and a depth penalty. The evidence
set retains five seed slots in a top-10 context. A confident NAR exit also
requires the normalized answer to agree with the preceding answer.

For the ablation, we replayed the same saved test traces and returned the
Stage 2 answer for each question. Every test question reached Stage 2.
This measures the effect of enabling Stage 3 and its answer-selection policy
with the recorded upstream cascade. The oracle uses the gold answer to count
whether any generated grounded candidate was correct.

| Test set | Stage 2 only Cover-EM / F1 | Full cascade Cover-EM / F1 | Cover-EM gain | Questions fixed / broken | Grounded oracle Cover-EM |
|---|---:|---:|---:|---:|---:|
| WQA | 33.67 / 23.43 | 37.75 / 24.46 | +4.08 pp | 90 / 41 | 45.25 |
| MQA | 19.01 / 17.69 | 20.21 / 19.20 | +1.20 pp | 34 / 19 | 24.20 |

Stage 3 improved net answer quality on both datasets. It also replaced some
correct initial answers. This replay measures the combined effect of graph
expansion and selection. A matched-budget graph-versus-SPLADE control would
isolate the graph's contribution.

### Two-stage WQA pilot

| Saved collection traces | Questions | First batch Cover-EM | Raw-confidence selection Cover-EM | Any-batch oracle Cover-EM |
|---|---:|---:|---:|---:|
| Training and calibration combined | 855 | 43.63% | 35.32% | 58.83% |

The 435 training and 420 calibration traces were collected with early stopping
disabled. All 855 processed 100 documents. These are exploratory results
from raw scores and forced collection. A fitted two-stage policy has yet to
produce final test metrics.

## Reproduction

Start with the [three-stage instructions](crar_3stage_pipeline/README.md) or
the [two-stage instructions](crar_2stage_pipeline/README.md). The two-stage
runner imports the generator, reranker, retriever, graph reader, and I/O from
the adjacent three-stage package and shares its prepared splits and indices.

Both CRAR runners and all preparation scripts are included in this repository.
The three-stage retriever reads the pooling function from its bundled
`assets/source/SPLADE.py`. It extracts that function without importing the
SUNAR Dexter package. The DRAGIN scripts above are required only for
rerunning the separate baseline suite.

To reproduce the published experiment setup, place these inputs relative to
`crar_3stage_pipeline/`:

| Input path | Used by |
|---|---|
| `assets/data/wiki_musique_corpus.json` | SPLADE index preparation and both runners |
| `assets/data/intermediate_outputs/gar_graph.json` | Graph index preparation |
| `assets/data/2wikimultihopQA/dev.json` | WQA split preparation |
| `assets/data/musique/dev.json` | MQA split preparation |
| `assets/data/musique/musique_ans_v1.0_train.jsonl` | MQA split preparation |
| `assets/reference_results/searchain_sunar_wqa.json` | WQA test question-order check |
| `assets/reference_results/searchain_sunar_mqa.json` | MQA test question-order check |

Use the [SUNAR data instructions](https://github.com/VenkteshV/SUNAR) for the
original data and graph. Run `prepare_splits.py`, `prepare_splade.py`, and
`prepare_graph.py` from the three-stage directory to generate checkout-local
manifests and indices. The two-stage runner reads those same generated
artifacts.

## Next experiment

Fit the two-stage selector on the saved WQA training traces and evaluate it
against Batch 1 on separate questions. If selection improves, compare adaptive
stopping with a fixed three-batch budget on WQA, reporting Cover-EM, mean
documents processed, and early-stop precision and coverage.

## Update log

Newest entries are appended at the bottom. Work items are tracked in priority
order (P0 first) in [ISSUES.md](ISSUES.md).

### 2026-12-16: Offline replay and feature audit (P0)

**Problem.** In the two-stage WQA pilot, raw-confidence selection (35.32%
Cover-EM) is below simply keeping batch 1 (43.63%), while an any-batch oracle
reaches 58.83%. Early stopping is also rare: three-stage CRAR accepted 10.7% of
WQA questions early and none on MQA. Before changing the classifier, we need to
know which of the four existing features actually predict a correct answer.

**The four features keep their names and meaning:** `token_confidence`,
`answer_consistency`, `evidence_support`, `max_ranker_relevance`.

**What was added (no GPU, no new model calls).** The forced-collection traces
already store every batch's answers, samples, documents and ranker scores, so
the features, selection rules and stopping rules can be re-evaluated on them.

- `adaptive_retrieval/replay.py` recomputes the four features from the traces
  and reports, for each one, how well it separates correct from incorrect
  answers (AUROC): pooled across questions (relevant for *stopping*) and within
  a question (relevant for *choosing a batch*).
- `audit_replay.py` is the command-line tool. Parameters are chosen on
  `--tune` traces and reported on `--eval` traces.
- `tests/test_replay.py` holds the unit tests (synthetic traces).

**One optional change, same feature name.** `answer_consistency` currently
requires sampled answers to match exactly after normalization, so "Wichita"
and "Wichita, Kansas" count as different. `--consistency soft` computes the
same feature while merging answers that contain each other. The default
(`original`) reproduces the stored values, and no other feature changes.

**Rules compared on the traces (training-free):** keep batch 1; pick the
highest `token_confidence × answer_consistency` (the current raw rule); keep
batch 1 unless a later batch beats it by a margin; vote across batches. For
stopping, a threshold sweep reports Cover-EM against mean documents processed.

**Clarification on the 855 traces.** They are not a test set. They are the
partial forced-collection runs on the training split (435 of 2,000 questions)
and the calibration split (420 of 500). The WQA and MQA test sets have not been
touched by the two-stage pipeline.

**Why this was built and what it adds.** The pilot showed a problem: picking
the batch with the highest confidence gave 35.3% Cover-EM, which is worse than
simply keeping batch 1 (43.6%), and early stopping almost never fired. Before
changing the classifier, it is necessary to know which of the four features
actually predicts a correct answer. The saved traces already hold every batch's
answers and documents, so this can be answered without running the GPU again.
The code adds three things:

1. **Per-feature check:** how well each of the four features separates correct
   from wrong answers, reported two ways: across questions (relevant for
   stopping) and within a question (relevant for choosing a batch).
2. **Simple selection rules:** a few rules with no training, to test whether any
   of them beats batch 1.
3. **Stopping curve:** accuracy against documents processed, showing the real
   cost-versus-accuracy trade-off.

Without this, any new classifier or feature change is a guess.

**Verified.** Unit tests pass and the tool runs end to end on synthetic traces.
No real results yet; the saved traces are not on the machine used for this
change.

**Scope.** Only simple, training-free, easy-to-defend changes are in scope. No
learned verifier, action router or learned controller. Unpublished related
work is not used as a baseline.

**Next (P1).** Run `audit_replay.py` on the real WQA traces and report which
features carry signal.
### 2026-12-16 (later): P1, feature audit on the real WQA traces

**Data.** Tune = `wqa_train/qwen2.5-7b-car` (435 questions; one more failed with
a CUDA out-of-memory error and is not in the traces). Eval =
`wqa_calibration/qwen2.5-7b-car` (420 questions). Every question has all 10
batches (100 documents). Features are as stored (`--consistency original`).
Full output: `crar_2stage_pipeline/replay_results/wqa_original_consistency.json`.

**AUROC of each feature against Cover-EM correctness on the eval traces**
(0.5 = no signal; below 0.5 = the feature points the wrong way):

| Feature | Batch 1 | Later batches | All batches | Within a question |
|---|---:|---:|---:|---:|
| `token_confidence` | 0.522 | 0.362 | 0.398 | 0.392 |
| `answer_consistency` | 0.539 | 0.381 | 0.424 | 0.452 |
| `evidence_support` | 0.629 | 0.714 | 0.723 | 0.868 |
| `max_ranker_relevance` | 0.484 | 0.598 | 0.648 | 0.739 |

**Finding 1: the two generator-confidence features point the wrong way.**
About 28–29% of all batch answers (28% on eval, 29% on tune; a lower bound) are
abstentions such as "insufficient information", and about 30% of the answers in
later batches. The model gives them very high confidence: mean
`token_confidence` 0.994 and `answer_consistency` 0.86, compared with 0.986 and
0.82 for real answers. Their accuracy is about 1%. So a batch that confidently
declines to answer scores higher than a batch that answers, which makes
`token_confidence` and `answer_consistency` anti-correlated with correctness.

**Finding 2: this explains the pilot.** The current raw rule
(`token_confidence × answer_consistency`) picks those confident abstentions:
35.2% Cover-EM against 41.9% for keeping batch 1 (eval). Voting across batches
with the same score reaches only 11.2%, because the repeated abstention answer
wins the vote. The expansion priority used during collection
(`relevance × confidence / cluster_count`) also favored confidently abstaining
batches, so the traces' expansion order was affected too.

**Finding 3: `evidence_support` and `max_ranker_relevance` carry the signal.**
Within a question, `evidence_support` ranks the correct batch above a wrong one
86.8% of the time and `max_ranker_relevance` 73.9%. Part of this is simply
that an abstention has almost no overlap with the evidence (mean 0.05 against
0.44–0.75 for real answers), so the next step is to separate the two effects.

**Exploratory selection results on the 420 eval questions** (parameters
chosen on the 435 tune questions; weights are `AUROC − 0.5` per feature, no
learning, giving `evidence_support` 0.204 and `max_ranker_relevance` 0.109):

| Rule | Cover-EM |
|---|---:|
| Batch 1 | 41.90 |
| Any-batch oracle | 57.62 |
| Highest `token_confidence × answer_consistency` | 35.24 |
| Highest weighted z-score of the two useful features | 44.76 |
| Same, incumbent/challenger (keep batch 1 unless beaten by δ=0.1) | 44.29 |

The weighted z-score rule is +2.86 pp over batch 1 (paired bootstrap 95% CI
+0.5 to +5.2 pp). Treat it as exploratory: it is one dataset and one split,
and several rules were compared.

**Stopping.** No rule yet stops early with fewer documents than batch 1 at
equal accuracy. Raw confidence cannot separate correct from wrong at any
threshold (early-stop precision 0.36–0.40, the base rate). The weighted rule
reaches 44.5% Cover-EM at 25.5 documents on average, but early-stop precision
stays around 0.5, far from the 90% target.

**Next (P2).** Handle abstentions explicitly: an abstaining batch is not a
confident batch, so it should never be selected, never trigger a stop, and
never win a vote. This keeps the four feature names and needs no training.
Re-run the selection and stopping rules with abstentions excluded, then test
on the 420 eval questions and later on the untouched test set.

### 2026-12-16 (later still): P2, abstention-aware selection and stopping

**What was built.** An abstention is a short refusal such as "insufficient
information", "cannot be determined" or the literal answer "answer" (an
answer-extraction failure). `replay.is_abstention` detects them, and the
replay now treats an abstaining batch as a non-answer: never selected, never a
stop trigger, never a vote. The four feature names and values are unchanged;
nothing is trained. Only short refusals (12 words or fewer) are flagged,
because long hedging sentences that name both entities of a comparison question
can still be marked correct by Cover-EM containment (17 of 1,958 flagged
answers on tune and 13 of 1,889 on eval are "correct" that way, under 1%).
The detector was written from the tune answers only.

**Correction to the P1 entry above.** That entry counted abstentions with a
narrow pattern (28–29%, stated as a lower bound). With the refined detector,
**45.0% of all batches abstain** on both splits; batch 1 abstains on 9.2%
(train) and 14.8% (calibration) of questions. The P1 claim that
`evidence_support` carries strong signal was mostly the detector for
abstentions: among answering batches only, its signal mostly disappears (below).

**Feature audit on answering batches only** (AUROC; 0.5 = no signal):

| Feature | Eval = calibration: all batches | within question | Eval = train: all batches | within question |
|---|---:|---:|---:|---:|
| `token_confidence` | 0.448 | 0.473 | 0.439 | 0.464 |
| `answer_consistency` | 0.411 | 0.552 | 0.405 | 0.536 |
| `evidence_support` | 0.470 | 0.592 | 0.428 | 0.520 |
| `max_ranker_relevance` | 0.569 | 0.637 | 0.523 | 0.628 |

Once refusals are removed, no feature is a strong signal. `token_confidence`
and `answer_consistency` are still below 0.5 across batches; only
`max_ranker_relevance` is consistently above 0.5.

**Selection and stopping.** Parameters are chosen on one split and reported on
the other, then swapped. Intervals are paired-bootstrap 95% over questions
against keeping batch 1. Each pair of columns is one evaluation split.

| Rule | Docs | Eval = calibration (420) Cover-EM, vs batch 1 | Eval = train (435) Cover-EM, vs batch 1 |
|---|---:|---|---|
| Batch 1 | 10 | 41.90 | 45.29 |
| Highest `token_confidence × answer_consistency` (old raw rule) | 100 | 35.24 (−6.7 [−9.8, −3.6]) | 35.40 (−9.9 [−12.9, −7.1]) |
| Same, abstentions excluded | 100 | 45.24 (+3.3 [+0.5, +6.2]) | 43.22 (−2.1 [−4.8, +0.5]) |
| Pre-specified rule: highest weighted score among answering batches | 100 | 44.76 (+2.9 [+1.2, +4.8]) | 47.13 (+1.8 [+0.5, +3.5]) |
| **Stop at the first batch that answers** | **13.9 / 11.7** | **45.00 (+3.1 [+1.7, +4.8])** | **46.67 (+1.4 [+0.5, +2.5])** |
| Any-batch oracle | 100 | 57.62 | 60.00 |

**What this shows.**

1. The old raw rule loses 7–10 points because it picks confident refusals; that
   fully explains why the pilot was worse than batch 1.
2. Almost all of the gain comes from skipping refusals. Scoring the remaining
   batches with the features adds nothing reliable (the raw-score variant is
   +3.3 on one split and −2.1 on the other), so the weighted-score rule is no
   better than the parameter-free rule.
3. The parameter-free rule **stop at the first batch that answers** matches the
   accuracy of processing all 100 documents at about **12–14 documents on
   average** (88% fewer), and beats batch 1 on both splits. Batch 1 already
   answers on 86% (calibration) and 91% (train) of questions, so the gain comes
   from the 9–14% where it refuses and a later batch answers.
4. Confidence thresholds on top do not help: across the tau sweep Cover-EM stays
   between 44% and 46% at 15–28 documents, and early-stop precision is only
   0.43–0.49 for thresholds that stop at least 70% of questions. The 90% precision target remains unreachable at about 45% base
   accuracy.
5. About 12–14 points of headroom to the oracle remain, and the current features
   cannot find them. The features, not the classifier, are the bottleneck.

**Caveats.** One dataset (WQA), one model, and 420–435 questions per split. The
"stop at the first answering batch" rule was found after seeing results; it has
no tuned parameters and holds on both splits, but it still needs the untouched
test set. Cover-EM can credit long answers that mention both candidates.

Files: `replay_results/wqa_p2_tune-train_eval-calibration.json` and
`replay_results/wqa_p2_tune-calibration_eval-train.json`. 14 unit tests pass.

**Next.** P3: find a signal that works among answering batches (for example the
optional `--consistency soft`, and `evidence_support` variants), and keep it
only if it beats "stop at the first answering batch". P4: port abstention-aware
stopping, selection and expansion priority (an abstaining batch gets zero
priority) into `pipeline.py` and run the untouched test sets on GPU.

### 2026-12-16 (P3): no feature signal beats "stop at the first answering batch"

**Question.** After P2, can any of the four features, or their optional
formulations, pick a better batch among the batches that actually answer?

**Pass criterion, fixed before looking at the numbers.** A signal is kept only
if, on *both* splits, (1) its mean within-question AUROC among answering
batches has a 95% bootstrap interval above 0.5, and (2) selecting the
answering batch with the highest value beats the first answering batch, with a
paired-bootstrap interval above 0. Nothing is tuned or trained. The feature
names are unchanged; two optional formulations keep their name and are shown
as `name[variant]`: `answer_consistency[soft]` (answers that contain each
other agree) and `evidence_support[exact]` (the whole answer string appears in
the evidence).

**Result: none of the six passed.** Left: mean within-question AUROC [95% CI].
Right: Cover-EM change from selecting the highest-valued answering batch,
instead of the first one, in points [95% CI]. Each cell is train (435 questions)
then calibration (420 questions).

| Signal | Within-question AUROC (train) | (calibration) | Selection vs first answer (train) | (calibration) |
|---|---|---|---|---|
| `token_confidence` | 0.464 [0.424, 0.503] | 0.473 [0.431, 0.515] | −2.5 [−4.1, −0.9] | −0.2 [−2.6, +2.1] |
| `answer_consistency` | 0.536 [0.492, 0.582] | 0.552 [0.509, 0.592] | −2.3 [−4.6, −0.2] | −0.5 [−2.6, +1.7] |
| `answer_consistency[soft]` | 0.576 [0.539, 0.614] | 0.579 [0.542, 0.615] | −0.9 [−2.5, +0.7] | +0.2 [−0.7, +1.2] |
| `evidence_support` | 0.520 [0.467, 0.571] | 0.592 [0.538, 0.646] | −5.3 [−8.3, −2.5] | −2.6 [−5.5, +0.2] |
| `evidence_support[exact]` | 0.496 [0.461, 0.532] | 0.557 [0.520, 0.593] | −3.2 [−5.5, −0.9] | +0.7 [−1.4, +2.9] |
| `max_ranker_relevance` | 0.628 [0.576, 0.677] | 0.637 [0.586, 0.688] | +0.5 [−0.7, +1.6] | −0.2 [−1.2, +0.7] |

**What this shows.**

1. **Weak real signals exist.** `max_ranker_relevance` and
   `answer_consistency[soft]` have intervals above 0.5 on both splits. The soft
   formulation is consistently better than the original `answer_consistency`
   (0.576 / 0.579 against 0.536 / 0.552, where the original's interval touches
   0.5 on train). `token_confidence` is at or below chance, and
   `evidence_support` (either formulation) is inconsistent across splits.
2. **They do not turn into better answers.** Selecting by any of them is no
   better than taking the first answering batch. That batch is usually the
   best-evidence one: batch 1 answers on 86–91% of questions, and later
   batches come from graph neighbors with lower relevance.
3. **Agreement is not confidence here.** Stopping when two answering batches give
   the same answer costs 53–55 documents and loses accuracy (45.29 on train,
   42.38 on calibration, against 46.67 and 45.00 for the first answering
   batch). Batches often agree on a wrong answer: precision when stopping on
   agreement is only 0.44 / 0.41.
4. **There is headroom, but no signal finds it.** On 13.3% (train) and 12.4%
   (calibration) of questions the first answer is wrong and a later answering
   batch is right (oracle over answering batches: 60.0 / 57.4, against
   46.7 / 45.0). But 92–96% of questions have two or more distinct answers
   across batches, and none of the features tells the right one apart.

**Conclusion.** "Stop at the first batch that answers" stays the best rule.
Better confidence is unlikely to help much on its own; the remaining gain
probably needs better *evidence* (for example, carrying the best documents so
far into later batches instead of answering each batch in isolation). That is a
hypothesis, not a result, and needs a GPU run (issue P6).

**Caveats.** Features were tested one at a time (combined scores were no better
in P2). One dataset (WQA), one model, and a few hundred questions per split.

Files: `p3_signal.py`, `replay_results/wqa_p3_signal.json`. 17 unit tests pass.

**Next.** P4: port abstention-aware stopping, selection and expansion priority
into `pipeline.py` and run the untouched test sets (GPU).

### 2026-12-16 (P4, code and smoke test): abstention-aware stopping in the live pipeline

**What changed in the pipeline** (`crar_2stage_pipeline/adaptive_retrieval`).
Everything is off by default, so existing configs behave exactly as before.

- `abstention.py`: the single definition of a short refusal, shared by the
  live pipeline and the replay.
- Config flags `abstention_aware` and `stop_on_first_answer` (the second
  requires the first). New configs: `configs/wqa_first_answer.json`,
  `configs/mqa_first_answer.json`.
- When `abstention_aware` is on, a batch whose answer is a refusal gets
  confidence 0.0 and is never accepted, whatever the calibrator says. Its
  documents are still expanded last-resort-first: their expansion priority
  uses a tiny fixed confidence (1e-3) so that the order within the batch still
  follows relevance, and any batch that answered always outranks it.
- `stop_on_first_answer` uses `FirstAnswerPolicy`: no calibrator file and no
  threshold, so `run.py` needs no `--calibrator`. The run stops at the first
  batch that answers, or returns batch 1 after the budget if every batch
  refuses.
- Results rows gain `abstained_batches`, and each candidate gains `abstained`.

**Tests.** 32 unit tests pass in the `dragin` environment (8 new pipeline tests:
a confident refusal cannot stop or be selected, first-answer stopping needs no
calibrator, all-refusals fall back to batch 1, priority ordering, config
validation).

**Live smoke test (real models, 5 questions).** Qwen2.5-7B-Instruct, SPLADE,
cross-encoder and graph index on one GPU, config `wqa_first_answer.json`.
The 5 questions were hand-picked from the calibration split to exercise the
logic (three where batch 1 refuses and a later batch answers, two where batch 1
answers), so **this checks the code, not accuracy**. Each live result was
compared with what the replay predicted from the saved traces:

| Q | Gold | Live answer | Stop batch | Docs | Correct | Replay (saved traces) |
|---|---|---|---:|---:|:--:|---|
| 0 | Nure Sofi | Karaman Bey's paternal grandfather… | 2 | 20 | yes | identical |
| 1 | Christopher More | "There is no information provided…" | 2 | 20 | no | identical |
| 2 | Mad To Be Normal | Mad To Be Normal | 1 | 10 | yes | identical |
| 3 | Munster | Irish | 1 | 10 | no | identical |
| 4 | Mecca | Mecca | 2 | 20 | yes | identical |

Live Cover-EM 3/5 at a mean of 16.0 documents, identical to the replay on every
question (answers, stopping batch, documents). One SPLADE search per question.
Question 1 shows a known limit: its answer is a refusal longer than 12 words,
so it is not flagged and was accepted as an answer.
Files: `replay_results/p4_live_smoke_5q.json`,
`replay_results/compare_live_vs_replay.py`.

**Not done yet.** The untouched WQA and MQA test sets have not been run with
this policy (GPU time), so there is no test-set number.

### Status summary (2026-12-16)

| # | Problem found | What was done | Result |
|---|---|---|---|
| P1 | Picking the most confident batch (35.2% Cover-EM) was worse than batch 1 (41.9%); early stopping almost never fired (10.7% of WQA, 0% of MQA) | Audited the four features on 855 saved traces | **Positive (diagnosis).** `token_confidence` and `answer_consistency` point the wrong way (AUROC 0.40, 0.42): 45% of batches are confident refusals |
| P2 | Refusals were treated as confident answers | Refusals become non-answers; compare rules on two splits | **Positive.** Stopping at the first batch that answers matches the 100-document accuracy at 12–14 documents: 45.00 / 46.67 Cover-EM, +3.1 / +1.4 over batch 1 |
| P3 | The learned/feature-based confidence did not beat baselines | Tested six feature signals against a pre-set criterion, plus agreement-based stopping | **Negative.** None qualified; agreement stopping is worse (53–55 docs, lower accuracy). The 90%-precision target is unreachable at about 45% base accuracy |
| P4 | The fix existed only in the replay | Implemented in the live pipeline (flags, no calibrator needed); 32 tests | **Positive (plumbing).** 5-question live run matches the replay exactly. No test-set result yet |
| P5, P6 | Is the graph expansion itself useful? Can better evidence close the 12–13% headroom? | Not started | Open; both need GPU |

### 2026-12-16 (P5): graph neighbours vs the next SPLADE ranks, same stopping rule

**Question.** Does the document graph add anything over simply reading the next SPLADE ranks (11-20, 21-30, ...) when batch 1 refuses? Both arms stop at the first batch that answers, so the budget is matched.

**Setup.** WQA calibration split, Qwen2.5-7B-Instruct, 420 questions with traces in both arms. New config option `expansion` (`graph` default, or `splade_next`); config `configs/wqa_first_answer_splade_next.json`. The graph arm is replayed from the saved forced-collection traces (the live pipeline matched the replay on the 5-question check). Raw output: `replay_results/p5_splade_next_wqa_cal_results.jsonl`.

| Arm | Cover-EM | Mean docs (approx.) |
|---|---|---|
| Batch 1 only | 41.90 | 10 |
| SPLADE next ranks | 44.29 | 13.4 |
| Graph neighbours | 45.00 | 12.8 |

Graph minus SPLADE-next: +0.71 points, paired bootstrap 95% CI [-0.71, +2.38]. Only the graph was right on 7 questions, only SPLADE-next on 4.

**Reading (negative for the graph claim).** The gain over batch 1 comes from stopping at the first answering batch, not from where the extra documents come from. The graph is not shown to be better than reading deeper SPLADE ranks on this split. Document counts here are approximate (10 per batch used). Single split, single generator; MQA and the test sets are not run.

### 2026-12-16 (end of day): summary of today's work and plan for tomorrow

**What was done today (all pushed).**
- P0-P3 (offline replay and audit on 855 saved WQA traces, 435 train + 420 calibration): features keep their four names. 45% of batches are short refusals ("insufficient information") that score high on `token_confidence` and `answer_consistency`, which inverts those features. A calibrated confidence threshold therefore underperforms; none of six candidate signals beat the parameter-free rule.
- Working rule: **stop at the first batch that answers** (a short refusal is not an answer). WQA, Qwen2.5-7B: 45.00 / 46.67 Cover-EM at about 12-14 documents, versus batch 1 at 41.90 / 45.29. Same accuracy as processing all 100 documents.
- P4 (live pipeline): flags `abstention_aware` and `stop_on_first_answer`; a 5-question live smoke test matched the replay exactly. Not an accuracy estimate.
- 1-sample check (offline): using only the first sample's answer costs about 0.5-1 Cover-EM point (46.21 / 44.05 vs 46.67 / 45.00), so the 3 samples and the four features are needed only for the calibration ablation, not for the stopping rule.
- P5 (live, 500-question WQA calibration split, new option `expansion: splade_next`): graph 45.00 vs next-SPLADE-ranks 44.29, diff +0.71, CI [-0.71, +2.38]. Not significant: the gain comes from the stopping rule, not from the graph.
- Tests: 32 pass (dragin env). No test yet covers `expansion: splade_next`.
- Note: the manifests contain no gold supporting-document ids, so how often evidence is split across batches cannot be measured directly.

**Plan for tomorrow (in this order).**
1. **P6 (issue #7): evidence carry-over.** Keep the top-k (start with 5) documents so far, by cross-encoder score, in every later batch next to the new 10. Add it as a config option (off by default), a unit test, then run on the WQA calibration split and compare with the P5 arms. Run the command in your own terminal if you prefer; I will give it ready to paste, and I will not poll the run.
2. **Add the `splade_next` unit test** and rerun the 32 tests.
3. **Logistic check for the ablation:** fit the confidence model on answering batches only, offline from saved traces (no GPU), so the "classifier does not help" claim stands up to a reviewer.
4. **P4 held-out run (issue #5):** the untouched WQA and MQA test sets, only after P6 decides which variant is final.
5. **P5 on MQA:** only if the graph claim is kept.

**Decision to make:** if P6 shows no gain either, the paper is an early-stopping paper (stop at the first answering batch), with the graph reported as a neutral component.

### 2026-12-17: new folder `early_stop_nar/`: SUNAR's retrieval plus an early stop
- Added `early_stop_nar/` (see its README). It copies SUNAR's neighbourhood-aware retrieval unchanged (a generated file, every changed line marked, and a test that runs SUNAR's original and our copy side by side) and adds one rule after each batch: stop if the batch's answer is not a refusal. If every batch refuses, SUNAR's own final step answers.
- One runner covers SUNAR and ours, plain or with Self-Ask (+MER). Baselines (No-RAG, Single-RAG, FLARE, DRAGIN) were copied into the folder with only paths changed. Only SUNAR's test sets are used (WQA 1,200, MQA 1,252); there are no training or calibration questions.
- Every existing result (baselines, the SUNAR authors' saved outputs, three-stage CRAR) is rescored with one scorer into one README table, with "not run" rows for the missing runs.
- Findings: the saved "Searchain + SUNAR" outputs re-answer the SUNAR authors' saved evidence and are not full SUNAR runs; three-stage CRAR MQA is 15.65 (not 20.21) when scored with the single gold answer SUNAR uses.
- Pilot (32 WQA questions, Qwen2.5-7B): 54.8% of sampled answers under SUNAR's prompt are refusals. Ours replayed from the SUNAR run: 43.75 Cover-EM at 35.8 documents and 2.3 LLM calls, against SUNAR 46.88 at 100 documents and 8 calls. Too few questions to separate accuracy; the full runs are issues #8-#16 (see ISSUES.md).
- The refusal rule has no length limit (the user's choice); the old two-stage code's 12-word limit is a setting.
- `crar_2stage_pipeline` is unchanged (kept for a later comparison with the four trained features).
