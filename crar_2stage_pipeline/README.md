# CAR: Calibrated Adaptive Retrieval

CAR is a two-stage adaptive retrieval method for multi-hop question
answering. It processes documents in small batches and stops as soon as its
calibrated confidence is high enough. Its main objective is to reduce the
number of documents processed while preserving answer accuracy and stopping early.

This implementation lives separately from `../crar_3stage_pipeline`. The
older three-stage implementation is not modified.

### Directory layout

```text
crar_2stage_pipeline/
├── adaptive_retrieval/   # Core Python implementation
├── configs/              # WQA and MQA experiment settings
├── tests/                # Lightweight unit tests
├── run.py                # Calibration collection and final evaluation
├── fit_calibrator.py     # Confidence-model fitting and threshold tuning
└── README.md
```

The outer `crar_2stage_pipeline` directory identifies the experiment. The
internal Python package is named `adaptive_retrieval`, so there is no nested
`crar_2stage_pipeline/car` directory.

## 1. Method overview

CAR performs exactly one SPLADE search for each question at gets 100 docs. It initially uses
only the first batch(10 docs) of the SPLADE results. If that batch is insufficient, it
uses the document graph to retrieve new batches of unseen neighbors.

There is no closed-book generation. Every generated answer is grounded in a
document batch.

### Stage 1: process the first SPLADE batch

1. Run one SPLADE search and retain a pool of candidate documents.
2. Take only the first `batch_size` documents from that pool.
3. Cross-encoder-score those documents.
4. Generate multiple answers using that batch as evidence.
5. Compute the four confidence features and obtain calibrated confidence
   `p_hat_1`.
6. Stop if `p_hat_1 >= tau1`.

**Why this step matters:** Easy questions can be answered using only the first
small batch. Stopping here avoids unnecessary graph lookups, cross-encoder
evaluations, and generations.

### Stage 2: prioritize sources and retrieve a fresh batch

If Stage 1 does not reach `tau1`, every processed document receives the source
priority

```text
q_i = sigmoid(cross_encoder_score_i) * p_hat_batch / cluster_count_batch
```

where:

- `cross_encoder_score_i` is the document's relevance score;
- `p_hat_batch` is the calibrated confidence of the batch containing the
  document; and
- `cluster_count_batch` is the number of distinct normalized answers produced
  for that batch.

CAR expands the highest-priority unexpanded sources and collects unseen graph
neighbors until the next batch is full.

**Why this step matters:** The priority favors relevant documents from
confident, internally consistent batches. Dividing by the answer-cluster count
penalizes batches whose samples disagree.

### Stage 2 evaluation and repeated expansion

For each new batch, CAR:

1. cross-encoder-scores only the new documents;
2. generates fresh answers using only that batch;
3. recomputes all four confidence features;
4. obtains a new calibrated confidence; and
5. stops if the confidence reaches `tau2`.

If `tau2` is not reached, the new documents become possible graph-expansion
sources and the process repeats. The same Stage 2 confidence model and `tau2`
are used for every later batch.

**Why this step matters:** Evaluating each batch independently prevents a
large accumulated context from hiding which retrieval step supplied the useful
evidence. It also makes confidence and processing cost directly comparable
between batches.

### Budget-exhaustion fallback

CAR stops after processing at most `document_budget` unique documents. The
default budget is 100. It may stop earlier if the reachable graph contains no
additional unseen documents.

If no batch reaches its stopping threshold, CAR returns the answer from the
batch with the highest calibrated confidence—not necessarily the last batch.

**Why this step matters:** The hard budget bounds computation, while selecting
the most confident batch avoids automatically trusting a weaker final batch.

## 2. Confidence features

Every batch is represented by the same four features:

| Feature | Meaning | Importance |
|---|---|---|
| `token_confidence` | Model probability for the selected answer tokens | Measures how strongly the generator supports its selected answer. |
| `answer_consistency` | Fraction of samples belonging to the winning answer cluster | Measures agreement across independently sampled answers. |
| `evidence_support` | Answer-token overlap with the current evidence | Discourages answers that are not grounded in the batch. |
| `max_ranker_relevance` | Maximum sigmoid-transformed cross-encoder score | Indicates whether the batch contains at least one strongly relevant document. |

The raw features are converted into calibrated probabilities by separate
Stage 1 and Stage 2 correctness models.

**Why calibration matters:** A stopping threshold is meaningful only when
confidence values correspond reasonably well to the probability of producing
a correct answer.

## 3. Default configuration

The WQA and MQA defaults are stored in `configs/wqa.json` and
`configs/mqa.json`.

| Setting | Default | Purpose |
|---|---:|---|
| `splade_pool_size` | 100 | Number of documents returned by the single SPLADE search. |
| `batch_size` | 10 | Number of unique documents processed in each full batch. |
| `document_budget` | 100 | Maximum unique documents processed per question. |
| `neighbors_per_source` | 10 | Maximum graph neighbors requested for each source lookup. |
| `confidence_samples` | 3 | Number of generated answer samples per batch. |

Changing these settings changes the confidence distribution and retrieval
cost. Recollect calibration data and fit new calibrators after changing them.

## 4. Installation and unit tests

Run the following commands from this directory:

```bash
cd crar_2stage_pipeline
pip install -r requirements.txt
pip install -e .
python -m pytest
```

The unit tests use lightweight fake models and do not load neural models.

**Why this step matters:** Installing the package ensures that
`adaptive_retrieval` imports resolve consistently. Running the tests verifies
stopping, deduplication, source priority, document-budget enforcement, and
fallback selection before an expensive GPU experiment.

## 5. Prepare calibration data

The runner reuses the corpus, SPLADE index, graph index, and group-disjoint
question manifests from `../crar_3stage_pipeline`. It does not modify those
assets.

Choose a model and a unique run name:

```bash
MODEL="Qwen/Qwen2.5-7B-Instruct" RUN="qwen2.5-7b-car"
```

**Why this step matters:** Calibrators are specific to the dataset, model,
generation settings, and CAR source version. A unique run name prevents
incompatible results from being mixed.

### WQA: Step 5.1 — collect the training split

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration \
  --questions ../crar_3stage_pipeline/prepared/splits/wqa_train.json \
  --config configs/wqa.json --model "$MODEL" --run-name "$RUN" \
  --collect-calibration --output-dir calibration_runs/wqa_train --fail-fast
```

**Why this step matters:** The training rows are used to learn separate
correctness classifiers for the first batch and all later batches.

### WQA: Step 5.2 — collect the calibration split

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --dataset calibration --questions ../crar_3stage_pipeline/prepared/splits/wqa_calibration.json --config configs/wqa.json --model "$MODEL" --run-name "$RUN" --collect-calibration --output-dir calibration_runs/wqa_calibration --fail-fast
```

**Why this step matters:** This independent split fits the sigmoid/Platt
mapping that turns classifier outputs into better calibrated probabilities.
It is kept separate from classifier training to reduce overfitting.

### WQA: Step 5.3 — collect the development split

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration \
  --questions ../crar_3stage_pipeline/prepared/splits/wqa_dev.json \
  --config configs/wqa.json --model "$MODEL" --run-name "$RUN" \
  --collect-calibration --output-dir calibration_runs/wqa_dev --fail-fast
```

**Why this step matters:** The development split selects `tau1` and `tau2`
without using the final test questions.

During all three collection runs, `--collect-calibration` disables early
stopping. Each question therefore produces its first-batch candidate and all
reachable later-batch candidates up to the document budget.

### MQA: Step 5.4 — collect the training split

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration --questions ../crar_3stage_pipeline/prepared/splits/mqa_train.json --config configs/mqa.json --model "$MODEL" --run-name "$RUN" --collect-calibration --output-dir calibration_runs/mqa_train --fail-fast
```

**Why this step matters:** MQA needs its own Stage 1 and Stage 2 correctness
models because its questions and evidence distribution differ from WQA.

### MQA: Step 5.5 — collect the calibration split

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration \
  --questions ../crar_3stage_pipeline/prepared/splits/mqa_calibration.json \
  --config configs/mqa.json --model "$MODEL" --run-name "$RUN" \
  --collect-calibration --output-dir calibration_runs/mqa_calibration --fail-fast
```

**Why this step matters:** The independent MQA calibration split learns how
to map the MQA classifier outputs to calibrated correctness probabilities.

### MQA: Step 5.6 — collect the development split

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration \
  --questions ../crar_3stage_pipeline/prepared/splits/mqa_dev.json \
  --config configs/mqa.json --model "$MODEL" --run-name "$RUN" \
  --collect-calibration --output-dir calibration_runs/mqa_dev --fail-fast
```

**Why this step matters:** This split selects MQA-specific values for `tau1`
and `tau2` without exposing the final MQA test questions.

## 6. Fit the calibrators and thresholds

### WQA calibrator

```bash
python fit_calibrator.py \
  calibration_runs/wqa_train/$RUN/calibration/results.jsonl \
  --calibration-results calibration_runs/wqa_calibration/$RUN/calibration/results.jsonl \
  --dev-results calibration_runs/wqa_dev/$RUN/calibration/results.jsonl \
  --target-precision 0.90 --minimum-accepted 10 \
  --output calibration/$RUN/wqa_calibrators.json
```

This command performs the following operations in order:

1. fits one logistic correctness model for Stage 1;
2. fits another logistic correctness model using all Stage 2 batches;
3. applies an independent sigmoid/Platt mapping using the calibration split;
4. tunes `tau1` on all development questions; and
5. tunes `tau2` only on questions whose Stage 1 confidence is below `tau1`.

When tuning `tau2`, repeated Stage 2 batches count at most once per question:
the first batch that crosses a proposed threshold is the accepted batch.

**Why this step matters:** Tuning thresholds in deployment order reproduces
the questions that will actually reach each stage. Tuning `tau2` on all
questions would give a misleading precision estimate.

### MQA calibrator

```bash
python fit_calibrator.py \
  calibration_runs/mqa_train/$RUN/calibration/results.jsonl \
  --calibration-results calibration_runs/mqa_calibration/$RUN/calibration/results.jsonl \
  --dev-results calibration_runs/mqa_dev/$RUN/calibration/results.jsonl \
  --target-precision 0.90 --minimum-accepted 10 \
  --output calibration/$RUN/mqa_calibrators.json
```

**Why this step matters:** This produces MQA-specific confidence models and
thresholds. Do not reuse the WQA calibrator for MQA, even when both experiments
use the same language model.

## 7. Run the final evaluation

### Final WQA evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset wqa \
  --config configs/wqa.json --model "$MODEL" --run-name "$RUN" \
  --calibrator calibration/$RUN/wqa_calibrators.json \
  --output-dir outputs --fail-fast
```

### Final MQA evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset mqa \
  --config configs/mqa.json --model "$MODEL" --run-name "$RUN" \
  --calibrator calibration/$RUN/mqa_calibrators.json \
  --output-dir outputs --fail-fast
```

**Why this step matters:** The final test set must remain untouched during
training, probability calibration, and threshold selection. This command
measures the performance of the fully fixed pipeline separately on WQA and
MQA.

## 8. Understand the outputs

Results are written to:

```text
outputs/<run-name>/<dataset>/
├── config.json
├── results.jsonl
└── summary.json
```

`config.json` records the configuration, calibrator fingerprint, and source
fingerprints. Resuming into the same directory is rejected if this provenance
has changed.

`results.jsonl` contains one row per question. Important fields are:

| Field | Meaning |
|---|---|
| `documents_processed` | Number of unique documents cross-encoded; this is the primary optimization metric. |
| `cross_encoder_evaluations` | Number of document-question pairs evaluated by the cross-encoder. |
| `graph_lookups` | Number of source-document neighbor queries. |
| `generation_calls` | Number of processed evidence batches. |
| `generations` | Total sampled answer sequences across all batches. |
| `stopping_batch` | Last batch processed before stopping. |
| `selected_batch` | Batch whose answer was returned; it may differ from the stopping batch after exhaustion. |
| `stop_reason` | `stage1_confident`, `stage2_confident`, `budget_exhausted`, or `graph_exhausted`. |
| `splade_searches` | Always one for a successfully processed question. |
| `accuracy` | Cover exact-match correctness for the returned answer. |
| `f1` | Token-level F1 for the returned answer. |

`summary.json` reports mean accuracy and mean processing costs, together with
total documents, cross-encoder evaluations, graph lookups, generations, and
SPLADE searches.

**Why this step matters:** Accuracy alone does not show whether adaptive
retrieval saves work. These measurements make it possible to compare answer
quality against the number of documents and model operations used.

## 9. Recommended experiment checklist

Before reporting a result, confirm that:

- the run name is new for the chosen model and configuration;
- training, calibration, development, and test questions remain separate;
- the calibrator belongs to the same dataset and model as the final run;
- `splade_searches` is one per completed question;
- `documents_processed` never exceeds `document_budget`;
- no document ID appears in more than one batch for the same question; and
- both accuracy and processing-cost metrics are included in the comparison.

**Why this step matters:** These checks prevent data leakage, accidental
configuration mixing, and incorrect efficiency claims.
