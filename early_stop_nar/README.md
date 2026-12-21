# early_stop_nar: SUNAR's retrieval with an early stop

## Goal

SUNAR (NAACL 2025) scores up to 100 documents for every question. For each
batch of 16 documents it samples 10 LLM answers and runs an NLI model, and it
always uses the whole budget. This folder tests one change to SUNAR: **stop at
the first batch whose answer is not a refusal.** The claim to test is that this
keeps SUNAR's accuracy while scoring far fewer documents and making far fewer
LLM calls. It needs no training.

Everything needed to run the method, SUNAR and the baselines is in this folder.
The only things used from outside are large data files (corpus, graph, SPLADE
index), which are read in place and listed in `paths.json`.

## The method

For every question:

1. Take the top 100 SPLADE documents for the question.
2. Run SUNAR's neighbourhood-aware retrieval (NAR) **unchanged**:
   - batches of 16 documents, alternating between the next SPLADE documents
     and the best unscored graph neighbours (SPLADE, graph, SPLADE, graph, ...);
   - each document is scored by SUNAR's cross-encoder;
   - the LLM answers the question from the batch, 10 sampled answers;
   - an NLI model groups the answers and SUNAR down-weights the batch if they
     disagree;
   - each scored document adds its 10 nearest graph neighbours to the neighbour
     pool, skipping documents already scored;
   - the budget is 100 documents.
3. **Added by us:** after each batch, check its answers with a fixed rule.
   - A sample is a refusal if its answer is empty, "unknown" or "none", or
     contains a phrase such as "insufficient", "not provided", "no information"
     or "cannot be determined", whatever its length (decision 17;
     `--max-refusal-words 12` restores the old CRAR limit).
   - The batch **answers** if most of its samples are not refusals.
   - If the batch answers, **stop** and return its most frequent answer. No
     further LLM call is made.
   - If it refuses, continue with the next SUNAR batch.
4. If every batch up to 100 documents refused, finish exactly as SUNAR does: the
   top 10 documents by score, then one LLM answer. Such a question gets SUNAR's
   own answer.

The documents our method sees are always the first batches SUNAR itself would
score, in the same order. This is checked by
`tests/test_sunar_equivalence.py`.

### Variants

All variants run from the same code (`scripts/run_nar.py`):

| `--method` | `--reasoning` | What runs | Answers scored |
|---|---|---|---|
| `sunar` | `plain` | SUNAR's NAR on the question, then SUNAR's final step | `plain` |
| `ours` | `plain` | the same, with the early stop | `plain` |
| `sunar` | `selfask` | SUNAR's full pipeline: Self-Ask decomposition, NAR for each follow-up question, Meta Evidence Reasoner (MER) | `selfask` (before MER) and `selfask+mer` |
| `ours` | `selfask` | the same; every NAR loop (one per follow-up question) stops early | `selfask`, `selfask+mer` |

Options kept for ablations:

- `--batch-prompt evidence_only`: CRAR's prompt.
- `--samples 1`: one answer per batch, so no NLI feedback.
- `--batch-size`: default 16.

A SearChain variant is listed in the results but is blocked (see "Open
points").

## Decisions taken (2026-12-17)

You confirmed 1–4 and 17; I took 5–16 and you should check them.

1. **Batch size 16 for both SUNAR and ours**, as in SUNAR's code, so the stop is
   the only difference.
2. **Per-batch prompt: SUNAR's own prompt**, checked by a 50-question pilot
   (see "Pilot"). CRAR's evidence-only prompt stays available as a flag.
3. **Fallback when every batch refuses: SUNAR's final step**, rather than
   returning a refusal.
4. **GPT-3.5:** the code path exists, and its rows stay "not run" until you add
   an OpenAI key.
5. **NAR code is SUNAR's, line for line.** `nar_pipeline/sunar_nar.py` is
   generated from SUNAR's `run_sunar.py` by `scripts/make_sunar_nar.py`. Every
   changed or added line is marked `[ADDED]`/`[CHANGED]`. A test runs SUNAR's
   original function and our copy side by side on synthetic data and requires
   identical calls and results. One consequence: SUNAR alternates SPLADE and
   graph batches. So when batch 1 (SPLADE) refuses, batch 2 comes from the
   graph and batch 3 from SPLADE again. It is not graph-only after the first
   batch.
6. **The batch's answer is read from SUNAR's own 10 samples**, so the stop costs
   no extra LLM call. Each sample is checked separately and the majority
   decides. A plain text vote failed in the smoke test because refusals come in
   many wordings.
7. **Same seed per question for every method** (42 + question index). Because
   our batches are a prefix of SUNAR's, a SUNAR run also gives our method's
   result exactly (`scripts/replay_stopping.py`). Live runs of ours are still
   done, to measure real time and calls.
8. **SUNAR runs also record where our rule would have stopped**, at no cost, so
   every SUNAR run doubles as a check on ours.
9. **Plain SUNAR's final step** uses SUNAR's per-batch prompt over the top 10
   documents. SUNAR ships no script without decomposition, though its paper
   reports this setting (Table 1: 40.96 WQA, 21.32 MQA with gpt-3.5). A test
   checks that the prompt text is byte-identical to SUNAR's.
10. **Self-Ask follows SUNAR's code**, including its use of the original
    question's SPLADE list for every follow-up question. Only one safety cap was
    added: at most 10 follow-up questions.
11. **Test sets are SUNAR's.**
    - WQA: the first 1,200 questions of 2WikiMultiHopQA `dev.json`.
    - MQA: the 1,252 two-hop questions of DEXTER's MuSiQue `dev.json`.

    Both are copied from the existing baseline preparation (`data/wqa.json`,
    `data/mqa.json`, with gold supporting documents). There are no training or
    calibration questions in this folder.
12. **Gold answers are SUNAR's single gold answer**, as SUNAR and the baselines
    use. The three-stage CRAR run had scored MQA against answer aliases (20.21);
    rescored like everything else it is 15.65.
13. **SPLADE lists.**
    - WQA comes from SUNAR's own ranking file.
    - SUNAR saved no MQA ranking with document IDs, so MQA is retrieved with
      the same SPLADE model and pooling.
    - On WQA that index reproduces SUNAR's ranking with 99.9% top-100 overlap.
14. **Baselines are copies.** DRAGIN's `generate.py` and `data.py`, SUNAR's
    `SPLADE.py` and the baseline runner were copied; only paths changed. A
    DRAGIN or FLARE threshold other than the default gets its own folder (for
    example `dragin-t1.0`).
15. **Old "Searchain + SUNAR" outputs are not full SUNAR runs.**
    `run_searchain_sunar.py` re-answers the authors' saved evidence and
    reasoning path. Only the MER step used Llama or Qwen. They are kept in the
    table and labelled that way.
16. **Cost columns:** documents scored, LLM generation calls, and sampled
    sequences (in `results.jsonl`). NLI calls are not counted.
17. **Refusal length limit (you chose "no limit" on 2026-12-17).** The old
    two-stage CRAR code only counted answers of at most 12 words as refusals
    (`abstention.py`, `MAX_ABSTENTION_TOKENS = 12`), so that a long correct
    sentence containing "not specified" is not discarded. On the pilot 5% of
    sampled answers were refusals longer than 12 words, so this project has no
    limit. `--max-refusal-words N` restores a limit, and
    `scripts/replay_stopping.py` compares limits on one SUNAR run at no GPU cost.

## Folder layout

```text
early_stop_nar/
  README.md                 this file (results tables are regenerated, see below)
  paths.json                where the large shared data files are
  results_registry.json     every results-table row, run or not
  data/                     frozen test sets + SPLADE top-100 lists (WQA, MQA)
  nar_pipeline/             SUNAR's NAR (generated copy) + our stop
    sunar_nar.py            generated from original/run_sunar.py; do not edit by hand
    stopping.py             the refusal rule and the batch decision
    llm_engines.py          SUNAR's engines (llama_engine.py, openai_engine.py) + call counting
    data.py, metrics.py     loading; scoring (copied from the baseline code)
    original/               verbatim SUNAR / CRAR files, for reference and tests
  baselines/dragin_family/  No-RAG, Single-RAG, FLARE, DRAGIN (copied runner + DRAGIN source)
  scripts/                  run_nar.py, results_table.py, replay_stopping.py,
                            build_splade_top100.py, make_sunar_nar.py
  tests/                    python -m unittest discover -s tests
  results/<model>/<dataset>/<run>/   config.json, results.jsonl, .errors.jsonl
  logs/                     smoke tests and pilots (not results)
```

## Setup

Two existing conda environments are used:

- **SUNAR** for SUNAR and our method (torch 2.6, transformers 4.57,
  sentence-transformers).
- **dragin** for the DRAGIN-family baselines (they need spaCy).

The project's `.venv` comes first on `PATH`, so call each environment's Python
directly. Pin one GPU per run with `CUDA_VISIBLE_DEVICES`. SUNAR's engine uses
`device_map="auto"` and would otherwise spread over all GPUs.

```bash
NAR_PY=~/miniconda3/envs/SUNAR/bin/python
BASE_PY=~/miniconda3/envs/dragin/bin/python
cd SUNAR/early_stop_nar
$NAR_PY -m unittest discover -s tests          # 13 tests, no GPU needed
```

The frozen SPLADE lists are already built (`data/splade_top100/`). To rebuild:

```bash
$NAR_PY scripts/build_splade_top100.py --dataset wqa
CUDA_VISIBLE_DEVICES=0 $NAR_PY scripts/build_splade_top100.py --dataset mqa
```

## How to run

Each command runs one model, one dataset and one method. It resumes where it
stopped, writes one line per question and refuses to mix settings in one
folder. `--max-questions N` runs a quick subset.

### SUNAR and ours

```bash
for MODEL in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
  for DS in wqa mqa; do
    for METHOD in ours sunar; do
      CUDA_VISIBLE_DEVICES=0 $NAR_PY scripts/run_nar.py --model $MODEL --dataset $DS --method $METHOD --reasoning plain
      CUDA_VISIBLE_DEVICES=0 $NAR_PY scripts/run_nar.py --model $MODEL --dataset $DS --method $METHOD --reasoning selfask
    done
  done
done
```

GPT-3.5 uses the same command with `--model gpt-3.5-turbo` after
`export OPENAI_KEY=...`. Two notes on SUNAR's OpenAI engine, which is copied
unchanged:

- it always calls `gpt-3.5-turbo`;
- it requests 10 completions on *every* call (`n=10`), so the bill is about 10×
  the number of calls.

### Baselines (No-RAG, Single-RAG, FLARE, DRAGIN)

```bash
cd baselines/dragin_family
for METHOD in wo-rag sr-rag flare dragin; do
  CUDA_VISIBLE_DEVICES=0 $BASE_PY run.py --dataset wqa --method $METHOD --model Qwen/Qwen2.5-7B-Instruct --local-files-only
done
# a non-default threshold: --threshold 1.0  (goes to .../dragin-t1.0)
```

These write to `results/<model>/<dataset>/<method>/`. When a new baseline run
replaces an old one, point its row in `results_registry.json` to the new
folder.

### Results table and replay

```bash
$NAR_PY scripts/results_table.py                       # rescore everything, rewrite the table below
$NAR_PY scripts/replay_stopping.py results/qwen2.5-7b-instruct/wqa/sunar-plain   # ours, read off a SUNAR run
```

## Results

<!-- RESULTS:START -->
Cover-EM / F1 in %. Each cell: WQA test (1,200 questions) or MQA test (1,252). "docs" = documents scored per question, "calls" = LLM generation calls per question, "stop" = share of NAR loops that stopped early. Regenerate with `python scripts/results_table.py`.

#### Adaptive-retrieval baselines (DRAGIN code: baselines/dragin_family)

| Method | Model | WQA | MQA | WQA cost | MQA cost | Note |
|---|---|---|---|---|---|---|
| No-RAG | Llama-3.1-8B | 31.42 / 24.36 | 10.94 / 16.33 | – | – |  |
| No-RAG | Qwen2.5-7B | 33.50 / 17.43 | 7.19 / 9.26 | – | – |  |
| No-RAG | GPT-3.5-turbo | – | – | – | – | n/a: the DRAGIN code runs local Hugging Face models only |
| Single-RAG | Llama-3.1-8B | 39.92 / 34.34 | 16.45 / 20.78 | – | – |  |
| Single-RAG | Qwen2.5-7B | 38.89 / 22.60 (n=1175/1200) | 11.22 / 11.61 (n=1248/1252) | – | – | incomplete: 25 WQA and 4 MQA questions hit GPU out-of-memory; rerun to resume |
| Single-RAG | GPT-3.5-turbo | – | – | – | – | n/a: the DRAGIN code runs local Hugging Face models only |
| FLARE (threshold 0.1) | Llama-3.1-8B | 33.67 / 26.18 | 13.58 / 17.09 | – | – |  |
| FLARE (threshold 0.1) | Qwen2.5-7B | 31.33 / 17.45 | 9.03 / 10.38 | – | – |  |
| FLARE (threshold 0.1) | GPT-3.5-turbo | – | – | – | – | n/a: needs token probabilities from a local model |
| DRAGIN (threshold 1.0) | Llama-3.1-8B | 32.83 / 21.82 | 11.82 / 9.90 | – | – |  |
| DRAGIN (threshold 0.8, code default) | Llama-3.1-8B | 32.83 / 22.57 | 11.90 / 11.39 | – | – |  |
| DRAGIN (threshold 0.1) | Llama-3.1-8B | 33.08 / 27.25 | 13.10 / 18.16 | – | – |  |
| DRAGIN (threshold 0.8, code default) | Qwen2.5-7B | 20.00 / 20.00 (n=5/1200) | not run | – | – | incomplete: only 5 WQA questions were run; MQA not run |
| DRAGIN | GPT-3.5-turbo | – | – | – | – | n/a: needs attention weights from a local model |

#### SUNAR (the main baseline)

| Method | Model | WQA | MQA | WQA cost | MQA cost | Note |
|---|---|---|---|---|---|---|
| SUNAR paper, Table 1 (Self-Ask + NAR + uncertainty feedback + MER) | GPT-3.5-turbo | 54.83 / – (paper) | 32.75 / – (paper) | – | – | reported in the paper, not re-run here |
| SUNAR paper, Table 3 (same pipeline) | Llama-3.1-8B | 39.52 / – (paper) | 13.82 / – (paper) | – | – | reported in the paper, not re-run here |
| SUNAR authors' released outputs (Self-Ask + NAR + MER) | GPT-3.5-turbo | 54.83 / 38.57 | 32.51 / 33.10 | – | – | outputs shipped with SUNAR's code; the model is presumably gpt-3.5-turbo (WQA matches the paper's 54.83 exactly) |
| SUNAR full local run, run_sunar.py (Self-Ask + NAR + MER) | Llama-3.1-8B | 37.83 / 20.84 | not run | – | – | MQA not run (SUNAR's code has no MQA script) |
| MER only, re-run on the authors' saved evidence (run_searchain_sunar.py) | Llama-3.1-8B | 54.83 / 25.58 | 29.15 / 22.17 | – | – | NOT a full SUNAR run: retrieval and reasoning path come from the authors' saved run; only the final answer step used this model |
| MER only, re-run on the authors' saved evidence (run_searchain_sunar.py) | Qwen2.5-7B | 48.58 / 23.70 | 22.04 / 16.44 | – | – | NOT a full SUNAR run (see the Llama row) |
| SUNAR paper, Table 1, without query understanding (plain) | GPT-3.5-turbo | 40.96 / – (paper) | 21.32 / – (paper) | – | – | reported in the paper; the paper's counterpart of 'SUNAR, plain' |
| SUNAR, plain (no decomposition) | Qwen2.5-7B | not run | not run | – | – |  |
| SUNAR, plain (no decomposition) | Llama-3.1-8B | not run | not run | – | – |  |
| SUNAR, plain (no decomposition) | GPT-3.5-turbo | not run | not run | – | – |  |
| SUNAR, Self-Ask (before MER) | Qwen2.5-7B | not run | not run | – | – |  |
| SUNAR, Self-Ask + MER (full SUNAR) | Qwen2.5-7B | not run | not run | – | – |  |
| SUNAR, Self-Ask (before MER) | Llama-3.1-8B | not run | not run | – | – |  |
| SUNAR, Self-Ask + MER (full SUNAR) | Llama-3.1-8B | not run | not run | – | – |  |
| SUNAR, Self-Ask (before MER) | GPT-3.5-turbo | not run | not run | – | – |  |
| SUNAR, Self-Ask + MER (full SUNAR) | GPT-3.5-turbo | not run | not run | – | – |  |
| SearChain + SUNAR (+ MER), full run | Qwen2.5-7B | – | – | – | – | blocked: SearChain's decomposition code is not in this workspace (run_searchain_sunar.py only re-answers saved evidence) |
| SearChain + SUNAR (+ MER), full run | Llama-3.1-8B | – | – | – | – | blocked: see the Qwen row |
| SearChain + SUNAR (+ MER), full run | GPT-3.5-turbo | 55.50 / – (paper) | 30.43 / – (paper) | – | – | paper Table 2, reported only |

#### Ours: SUNAR's NAR + stop at the first batch that answers

| Method | Model | WQA | MQA | WQA cost | MQA cost | Note |
|---|---|---|---|---|---|---|
| Ours, plain (no decomposition) | Qwen2.5-7B | not run | not run | – | – |  |
| Ours, plain (no decomposition) | Llama-3.1-8B | not run | not run | – | – |  |
| Ours, plain (no decomposition) | GPT-3.5-turbo | not run | not run | – | – |  |
| Ours, Self-Ask (before MER) | Qwen2.5-7B | not run | not run | – | – |  |
| Ours, Self-Ask + MER | Qwen2.5-7B | not run | not run | – | – |  |
| Ours, Self-Ask (before MER) | Llama-3.1-8B | not run | not run | – | – |  |
| Ours, Self-Ask + MER | Llama-3.1-8B | not run | not run | – | – |  |
| Ours, Self-Ask (before MER) | GPT-3.5-turbo | not run | not run | – | – |  |
| Ours, Self-Ask + MER | GPT-3.5-turbo | not run | not run | – | – |  |
| Ours, SearChain + MER | Qwen2.5-7B | – | – | – | – | blocked: needs SearChain's decomposition code (see SUNAR rows) |

#### Earlier CRAR versions and ablations

| Method | Model | WQA | MQA | WQA cost | MQA cost | Note |
|---|---|---|---|---|---|---|
| Three-stage CRAR (plain-crar, XGBoost, 2K training queries) | Qwen2.5-7B | 37.83 / 24.50 | 15.65 / 17.07 | – | – | earlier design; uses its own NAR, not SUNAR's |
| Two-stage CRAR, four features (trained), on the test sets | Qwen2.5-7B | – | – | – | – | ablation, not run on the test sets yet (only on its own training traces) |
| Ablation: ours, plain, evidence-only prompt | Qwen2.5-7B | not run | not run | – | – | run only if the pilot shows SUNAR's prompt rarely refuses |
| Ablation: ours, plain, 1 sample per batch (no NLI feedback) | Qwen2.5-7B | not run | not run | – | – |  |

<!-- RESULTS:END -->

Notes on the old results:

- "MER only" rows reuse the SUNAR authors' saved retrieval and reasoning; they
  are not evidence of SUNAR's performance with that model.
- Cover-EM rewards long answers that happen to contain the gold string. The
  Llama MER-only run writes long answers (Cover-EM 54.83, F1 25.58), so read
  Cover-EM together with F1.

## Pilot (first 50 WQA test questions, Qwen2.5-7B, SUNAR's prompt)

Run once, to check that SUNAR's own prompt produces refusals at all. Ours is
replayed from the SUNAR run (`scripts/replay_stopping.py`), which gives exactly
the batches our method would see. No errors in the 50 questions.

| | Cover-EM | F1 | Documents | LLM calls |
|---|---:|---:|---:|---:|
| SUNAR (full budget) | 48.0 | 38.8 | 100 | 8.0 |
| Batch 1 only | 36.0 | 36.8 | 16 | 1.0 |
| Ours, no refusal length limit (chosen) | 44.0 | 45.6 | 34.2 | 2.22 |
| Ours, refusals up to 12 words (old CRAR limit) | 44.0 | 45.6 | 26.4 | 1.70 |

- 53.0% of the 3,500 sampled answers are refusals, so SUNAR's prompt does
  produce them and the evidence-only prompt run is not needed.
- 48 of 50 questions stopped early (31 at batch 1); the other 2 used SUNAR's
  final step.
- 10.9% of sampled answers have no `[Final Answer]:` line and count as
  refusals. The cause is not confirmed (SUNAR's engine stops at 256 new
  tokens); see issue #8.
- 50 questions cannot separate the accuracy of ours and SUNAR: the Cover-EM gap
  is 2 questions. They only support the check above.

## Open points

- **SearChain + SUNAR / SearChain + ours** cannot be run. SearChain's
  decomposition code is not in this workspace; the local
  `run_searchain_sunar.py` only re-answers saved evidence. It needs SearChain's
  code, from SUNAR's GitHub or the SearChain authors.
- **Qwen Single-RAG** is missing 25 WQA and 4 MQA questions (GPU
  out-of-memory). Rerun with the copied runner.
- **Qwen DRAGIN** has only 5 WQA questions.
- **Two-stage CRAR with the four trained features** has not been run on these
  test sets. It is kept as a planned ablation. Its code in
  `CRAR/crar_2stage_pipeline` is untouched.
- **paths.json** points to large data files in the SUNAR workspace
  (`../data/...`). In a fresh clone of the repository those files are absent;
  place this folder inside the SUNAR workspace or edit `paths.json`.
- **GPT-3.5 rows** need an OpenAI key.

## Update log

### 2026-12-21: answer after every batch
- New `scripts/boundary_answers.py` (#18): from a finished SUNAR plain run it
  answers from the top 10 documents as they stood after each batch.
  `python scripts/boundary_answers.py <run folder>`; `--check-only` needs no GPU.
- It uses SUNAR's own answer settings, with the same seed at every depth.
- On the pilot the rebuilt final top 10 matches SUNAR's for 50 of 50 questions.
- Runs now save cross-encoder scores without rounding, so the rebuild is exact.
- Not yet run with the model.

### 2026-12-21: tokens logged; missing final-answer lines explained
- Every run now records `prompt_tokens` and `generated_tokens`, per question and
  per batch (#17). Counted in `llm_engines.py`; SUNAR's engine is unchanged.
  Checked by a unit test and a 2-question GPU run with 2 samples per batch
  (`logs/token_check_2samples/`): batch counts plus the final call equal the
  question totals. The same check with 10 samples ran out of GPU memory because
  other processes were using the card.
- Samples without a `[Final Answer]:` line are cut off by SUNAR's 256-token
  limit (#8): all 5 outputs that could be inspected (3 pilot final answers,
  2 smoke-test samples) are exactly 256 tokens. In the pilot 380 of 3,500
  samples (10.9%) lack the line. If they were ignored instead of counted as
  refusals, 36 of 207 refusing batches would count as answering.
- Decided: keep SUNAR's 256-token limit, so the comparison uses SUNAR's own
  settings.

### 2026-12-21: experiment re-planned
- The paper now asks whether a refusal predicts that more retrieval helps.
  New work is in issues #17 to #23; the order is in `ISSUES.md`.
- An early stop changes the answer source as well as the depth, so both are
  now compared separately (issues #18 and #20).
- Closed #5, #6, #7 (old two-stage design) and #12 (replaced).

### 2026-12-21: raw text kept for samples without a final-answer line
- Each batch record now has `unmarked_samples`. It changes no answers.
- Pilot check: 3 of SUNAR's 50 final answers lack the line because they are cut
  off mid-sentence (likely the 256-token limit); the whole text is then scored,
  and Cover-EM counted 2 of them as correct.

### 2026-12-21: pilot completed at 50 questions
- The pilot table now covers 50 questions (was 32). The conclusion is
  unchanged: SUNAR's prompt produces refusals, so it stays.

### 2026-12-17 (later): refusal limit removed, pilot read
- You chose option B: no length limit on refusals. It is now a setting
  (`--max-refusal-words`), recorded in each run's `config.json`.
- Read the pilot (see above). The README no longer calls the 12-word limit
  your decision; it was inherited from the old CRAR code.

### 2026-12-17: folder created

- Built the folder, the copied SUNAR NAR with the early-stop hook, the runner,
  the tests (13 pass), the frozen test sets and SPLADE lists, and the results
  registry with every existing result rescored by one scorer.
- Live smoke test (3 WQA questions, Qwen) ran end to end. It found that SUNAR's
  prompt produces long refusals, such as "There is no information provided
  about the mother of the director of the film Polish-Russian War" (17 words),
  which the 12-word rule does not catch.
- Fixed the per-batch vote: each sample is now checked separately.
- Started the 50-question pilot for both prompts.


