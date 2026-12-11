# Calibrated rank-aware adaptive retrieval

This folder implements a three-stage adaptive QA cascade:

1. `closed_book` (S1)
2. `retrieved` (S2)
3. neighborhood-aware retrieval, `nar` (S3)

Each dataset uses five query-wise, group-disjoint splits:

| Split | Queries | Purpose |
|---|---:|---|
| train | 2,000 | train the S1, S2, and S3 correctness classifiers |
| calibration | 500 | measure reliability/ECE and fit post-hoc calibration only when needed |
| dev | 500 | tune the cascaded thresholds τ1, τ2, and τ3 |
| validation | 500 | final held-out classifier/calibration/cascade validation |
| test | WQA: 1,200; MQA: 1,252 | final system evaluation only |

The WQA test set is exactly the first 1,200 questions in
`assets/data/2wikimultihopQA/dev.json`. The MQA test set is exactly the first
1,252 questions in `assets/data/musique/dev.json`. Test questions are never
used to train classifiers, fit post-hoc mappings, or tune thresholds.

## Leakage prevention

`prepare_splits.py` assigns whole connected query groups, never individual
rows. Questions are placed in the same group when they have:

- the same normalized question;
- a dataset-native relation (shared WQA entity/evidence ID or shared MQA
  decomposition ID); or
- near-duplicate content-token sets (Jaccard similarity at least `0.80` by
  default).

Any training-pool group connected to a test question is excluded before the
four development splits are allocated. Exact split sizes are then selected
without breaking a group. Every generated manifest stores its `query_group`.

## Calibration and threshold policy

The 2,000 train queries are forced through every stage and every NAR round.
Thus the same 2,000 queries train all three stage classifiers.

The fitting script supports `logistic` and `xgboost` stage classifiers.
`xgboost` uses XGBoost's scikit-learn-compatible `XGBClassifier`, embeds each
trained booster in the calibrator JSON, and then applies the same independent
post-hoc calibration and cascaded threshold-selection procedure.

On the separate 500-query calibration split, `fit_calibrator.py` calculates
equal-width reliability bins and ECE for both the full probability range and
the high-confidence region (`confidence >= target precision`). If overall ECE
or high-confidence ECE exceeds its configured limit, a sigmoid (Platt)
post-hoc mapping is fitted for that stage on calibration data. Otherwise the
base classifier is retained unchanged. The command writes a JSON report and a
PNG reliability diagram showing probabilities before and after this decision.

Thresholds are tuned only on the 500 dev queries and strictly in deployment
order:

```text
τ1 = highest-coverage S1 threshold meeting target precision on all dev queries
S2 input = dev queries with S1 confidence < τ1

τ2 = highest-coverage S2 threshold meeting target precision on S2 input only
S3 input = S2 input with S2 confidence < τ2

τ3 = highest-coverage S3 threshold meeting target precision on S3 input only
```

The untouched validation split reports reliability and actual cascaded
precision/coverage after all choices are fixed. It does not modify the model,
post-hoc calibration, or thresholds.

## Step-by-step commands

Run all commands from this directory.

### 1. Install the package

```bash
cd crar_3stage_pipeline
pip install -r requirements.txt
pip install -e .
```

Hugging Face access for the selected model must already be configured. The
SPLADE and graph indices are generated locally from the SUNAR assets. See the
[repository report](../README.md#reproduction) for asset setup, then run:

```bash
CUDA_VISIBLE_DEVICES=0 python prepare_splade.py
python prepare_graph.py
```

### 2. Create all query-group-disjoint splits

```bash
python prepare_splits.py --seed 42 --near-duplicate-jaccard 0.80
```

This creates:

```text
prepared/splits/wqa_{train,calibration,dev,validation,test}.json
prepared/splits/mqa_{train,calibration,dev,validation,test}.json
```

Do not replace the test manifests with a random split.

The train manifest now contains 2,000 queries, producing 2,000 S1 examples,
2,000 S2 examples, and 10,000 S3/NAR-round examples. Regenerating the splits
changes the downstream manifests too, so recollect all four non-test splits in
the new `calibration_runs_v3` directories; do not mix them with `v2` results.

### 3. Choose the model and run name

```bash
MODEL="Qwen/Qwen2.5-7B-Instruct" RUN="qwen2.5-7b-xgb-2k"
```

Use a new `RUN` or a new output root after changing source, manifests, model,
or generation configuration. Candidate collection is append-only and
resumable when provenance is unchanged.

### 4. Collect WQA candidates for all four non-test splits

These commands disable early stopping and collect S1, S2, and every S3/NAR
candidate for each query.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration --questions prepared/splits/wqa_train.json --config configs/wqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/wqa_train --fail-fast

CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration --questions prepared/splits/wqa_calibration.json --config configs/wqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/wqa_calibration --fail-fast

CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration --questions prepared/splits/wqa_dev.json --config configs/wqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/wqa_dev --fail-fast

CUDA_VISIBLE_DEVICES=0 python run.py --dataset calibration --questions prepared/splits/wqa_validation.json --config configs/wqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/wqa_validation --fail-fast
```

### 5. Train, calibrate, tune, and validate WQA

```bash
python fit_calibrator.py calibration_runs_v3/wqa_train/$RUN/plain-crar/calibration/results.jsonl --calibration-results calibration_runs_v3/wqa_calibration/$RUN/plain-crar/calibration/results.jsonl --dev-results calibration_runs_v3/wqa_dev/$RUN/plain-crar/calibration/results.jsonl --validation-results calibration_runs_v3/wqa_validation/$RUN/plain-crar/calibration/results.jsonl --classifier xgboost --expected-train 2000 --xgb-estimators 300 --xgb-max-depth 3 --xgb-learning-rate 0.03 --xgb-subsample 0.8 --xgb-colsample-bytree 1.0 --xgb-n-jobs 4 --target-precision 0.90 --minimum-accepted 10 --ece-bins 10 --max-ece 0.05 --max-high-confidence-ece 0.05 --diagnostic-minimum-counts 10 25 50 --diagnostic-precision-targets 0.60 0.70 0.75 0.80 0.90 --output calibration/$RUN/wqa_xgb_calibrators.json --report calibration/$RUN/wqa_xgb_report.json --reliability-diagram calibration/$RUN/wqa_xgb_reliability.png
```

Inspect `wqa_report.json` and `wqa_reliability.png`. The report states
`post_hoc_applied: true/false` separately for S1, S2, and S3, includes the
high-confidence ECE, records how many dev queries reached each threshold, and
reports validation precision and coverage. Under `dev_precision_coverage`, it
also records the maximum attainable precision with at least 10, 25, and 50
accepted queries; maximum coverage at 60%, 70%, 75%, 80%, and 90% precision;
and the complete threshold-by-threshold curve for each routed stage.

### 6. Collect MQA candidates for all four non-test splits

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --dataset calibration --questions prepared/splits/mqa_train.json --config configs/mqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/mqa_train --fail-fast

CUDA_VISIBLE_DEVICES=1 python run.py --dataset calibration --questions prepared/splits/mqa_calibration.json --config configs/mqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/mqa_calibration --fail-fast

CUDA_VISIBLE_DEVICES=1 python run.py --dataset calibration --questions prepared/splits/mqa_dev.json --config configs/mqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/mqa_dev --fail-fast

CUDA_VISIBLE_DEVICES=1 python run.py --dataset calibration --questions prepared/splits/mqa_validation.json --config configs/mqa.json --model "$MODEL" --run-name "$RUN" --variant plain-crar --collect-calibration --output-dir calibration_runs_v3/mqa_validation --fail-fast
```

### 7. Train, calibrate, tune, and validate MQA

```bash
python fit_calibrator.py calibration_runs_v3/mqa_train/$RUN/plain-crar/calibration/results.jsonl --calibration-results calibration_runs_v3/mqa_calibration/$RUN/plain-crar/calibration/results.jsonl --dev-results calibration_runs_v3/mqa_dev/$RUN/plain-crar/calibration/results.jsonl --validation-results calibration_runs_v3/mqa_validation/$RUN/plain-crar/calibration/results.jsonl --classifier xgboost --expected-train 2000 --xgb-estimators 300 --xgb-max-depth 3 --xgb-learning-rate 0.03 --xgb-subsample 0.8 --xgb-colsample-bytree 1.0 --xgb-n-jobs 4 --target-precision 0.90 --minimum-accepted 10 --ece-bins 10 --max-ece 0.05 --max-high-confidence-ece 0.05 --diagnostic-minimum-counts 10 25 50 --diagnostic-precision-targets 0.60 0.70 0.75 0.80 0.90 --output calibration/$RUN/mqa_xgb_calibrators.json --report calibration/$RUN/mqa_xgb_report.json --reliability-diagram calibration/$RUN/mqa_xgb_reliability.png
```

The diagnostic settings only add analysis to the report. They do not change
the selected cascade thresholds; those continue to use `--target-precision`
and `--minimum-accepted`.

Calibration is model- and dataset-dependent. Do not reuse the WQA calibrator
for MQA or reuse a calibrator trained with another language model.

### 8. Run the final untouched test sets

Plain CRAR:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset wqa --questions prepared/splits/wqa_test.json --config configs/wqa.json --variant plain-crar --model "$MODEL" --run-name "$RUN" --calibrator calibration/$RUN/wqa_xgb_calibrators.json --output-dir outputs_v3 --fail-fast

CUDA_VISIBLE_DEVICES=1 python run.py --dataset mqa --questions prepared/splits/mqa_test.json --config configs/mqa.json --variant plain-crar --model "$MODEL" --run-name "$RUN" --calibrator calibration/$RUN/mqa_xgb_calibrators.json --output-dir outputs_v3 --fail-fast
```

To evaluate `crar-mer` or `searchain-crar-mer`, repeat the appropriate command
with `--variant crar-mer` or `--variant searchain-crar-mer`. Keep the same
dataset-specific calibrator.

### 9. Optional checks

Unit tests do not load neural models:

```bash
python -m pytest
```

A one-question GPU smoke test after fitting is:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --dataset wqa \
  --questions prepared/splits/wqa_test.json --config configs/wqa.json \
  --variant plain-crar --model "$MODEL" --run-name "${RUN}-smoke" \
  --calibrator calibration/$RUN/wqa_xgb_calibrators.json \
  --max-questions 1 --output-dir smoke_outputs_v3 --fail-fast
```

## Output files

Each fitted dataset produces:

```text
calibration/<run-name>/<dataset>_xgb_calibrators.json
calibration/<run-name>/<dataset>_xgb_report.json
calibration/<run-name>/<dataset>_xgb_reliability.png
```

Final run output is namespaced by model/run, variant, and dataset:

```text
outputs_v3/<run-name>/<variant>/<dataset>/
├── config.json
├── results.jsonl
└── <variant>_<dataset>.json
```

# Selecting best precision

Maximum precision with at least 10, 25, and 50 accepted queries.
Maximum coverage at 60%, 70%, 75%, 80%, and 90% precision.
Complete threshold-by-threshold precision–coverage curves.
Cascade-aware routing and NAR stability handling.

Use the XGBoost command in Step 7; the full precision/coverage diagnostics are
written to `calibration/$RUN/mqa_xgb_report.json`.
