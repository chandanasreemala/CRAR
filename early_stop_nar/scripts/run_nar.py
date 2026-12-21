#!/usr/bin/env python3
"""Run SUNAR or our early-stopping method on one test set with one model.

Methods
  sunar  SUNAR's NAR exactly: batches of 16, budget 100 documents, alternating
         SPLADE list / graph neighbours, 10 sampled answers + NLI penalty per
         batch. It never stops early. It also records, per batch, whether our
         rule would have stopped there (no extra cost).
  ours   The same NAR, plus one rule after every batch: if the batch's answer is
         not a refusal, stop. If every batch refuses, finish with SUNAR's own
         final step (top-10 documents -> one answer).

Reasoning variants
  plain    the original question goes straight into NAR (no decomposition)
  selfask  SUNAR's Self-Ask decomposition, one NAR loop per follow-up question,
           then the Meta Evidence Reasoner (MER). One run scores two answers:
           "selfask" (before MER) and "selfask+mer" (after MER).

Example (SUNAR conda env; pick one GPU):
  CUDA_VISIBLE_DEVICES=0 python scripts/run_nar.py --model Qwen/Qwen2.5-7B-Instruct \
      --dataset wqa --method ours --reasoning plain

Results go to results/<model>/<dataset>/<method>-<reasoning>[-options]/results.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib.metadata
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from nar_pipeline import data as D  # noqa: E402
from nar_pipeline.metrics import extract_answer, generation_metrics  # noqa: E402

SUNAR_DEFAULTS = {"batch_size": 16, "samples": 10, "temperature": 0.3, "batch_prompt": "sunar"}


def model_slug(model: str) -> str:
    return model.split("/")[-1].lower()


def run_name(args) -> str:
    name = f"{args.method}-{args.reasoning}"
    if args.batch_prompt != SUNAR_DEFAULTS["batch_prompt"]:
        name += "-evidence_prompt"
    if args.samples != SUNAR_DEFAULTS["samples"]:
        name += f"-samples{args.samples}"
    if args.batch_size != SUNAR_DEFAULTS["batch_size"]:
        name += f"-b{args.batch_size}"
    if args.max_refusal_words is not None:
        name += f"-refusal{args.max_refusal_words}"
    if args.temperature != SUNAR_DEFAULTS["temperature"]:
        name += f"-temp{args.temperature}"
    return name


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def completed(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                done.add(json.loads(line)["qid"])
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid line {path}:{i}; inspect before resuming") from exc
    return done


def nar_record(run: dict) -> dict:
    """Compact record of one NAR loop: each batch, and where it stopped."""
    stopper, trace = run["stopper"], run["trace"]
    decisions = stopper.decisions if stopper is not None else []
    batches = []
    for k, batch in enumerate(trace["batches"]):
        entry = {"batch": k + 1, "pool": batch["pool"], "doc_ids": batch["doc_ids"],
                 "ce_scores": [round(s, 5) for s in batch["ce_scores"]],
                 "penalty": batch["penalty"], "docs_scored": batch["docs_scored"]}
        if k < len(decisions):
            entry.update(decisions[k])
        batches.append(entry)
    first_answer = next((b["batch"] for b in batches if b.get("refusal") is False), None)
    return {
        "query": run["query"],
        "batches": batches,
        "docs_scored": batches[-1]["docs_scored"] if batches else 0,
        "stopped_early": bool(stopper is not None and stopper.stopped),
        "first_answering_batch": first_answer,  # where our rule stops (or would stop, in a SUNAR run)
        "final_top10_ids": trace["final_top10_ids"],
    }


def recall(doc_ids, gold_ids):
    if not gold_ids:
        return None
    return len(set(gold_ids) & set(doc_ids)) / len(set(gold_ids))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dataset", choices=["wqa", "mqa"], required=True)
    p.add_argument("--method", choices=["sunar", "ours"], required=True)
    p.add_argument("--reasoning", choices=["plain", "selfask"], default="plain")
    p.add_argument("--batch-prompt", choices=["sunar", "evidence_only"], default="sunar")
    p.add_argument("--samples", type=int, default=10, help="answers sampled per batch (SUNAR: 10)")
    p.add_argument("--temperature", type=float, default=0.3, help="SUNAR's engine default")
    p.add_argument("--batch-size", type=int, default=16, help="SUNAR's value")
    p.add_argument("--max-refusal-words", type=int, default=None,
                   help="count an answer as a refusal only if it has at most this many words "
                        "(default: no limit; 12 = the old CRAR rule)")
    p.add_argument("--max-questions", type=int)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-root", type=Path, default=PROJECT / "results")
    p.add_argument("--keep-sunar-stdout", action="store_true", help="save SUNAR's console prints to sunar_stdout.log")
    args = p.parse_args()

    questions = D.test_set(args.dataset)
    run_dir = args.output_root / model_slug(args.model) / args.dataset / run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    source = PROJECT / "nar_pipeline/sunar_nar.py"
    packages = {}
    for name in ["torch", "transformers", "sentence-transformers", "openai"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    config = {
        "dataset": args.dataset, "method": args.method, "reasoning": args.reasoning, "model": args.model,
        "batch_prompt": args.batch_prompt, "samples_per_batch": args.samples, "temperature": args.temperature,
        "batch_size": args.batch_size, "budget_documents": 100, "seed": args.seed,
        "max_refusal_words": args.max_refusal_words,
        "test_set_sha256": D.digest(D.paths()["test_sets"][args.dataset]),
        "splade_top100_sha256": D.digest(D.paths()["splade_top100"][args.dataset]),
        "code_sha256": {f.name: D.digest(f) for f in sorted((PROJECT / "nar_pipeline").glob("*.py"))},
        "cross_encoder": D.paths()["cross_encoder"], "nli_model": D.paths()["nli_model"], "packages": packages,
    }
    with (run_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one writer per run folder
        config_path = run_dir / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise SystemExit(f"{config_path} differs from this run's settings/code; use another --output-root")
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        out, errors = run_dir / "results.jsonl", run_dir / ".errors.jsonl"
        done = completed(out)
        selected = list(enumerate(questions))[args.start_index:]
        if args.max_questions:
            selected = selected[:args.max_questions]
        pending = [(i, q) for i, q in selected if q["qid"] not in done]
        if not pending:
            print("All selected questions already complete")
            return

        import torch
        from sentence_transformers import CrossEncoder
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

        from nar_pipeline import sunar_nar
        from nar_pipeline.llm_engines import CountingLLM, get_llm_engine
        from nar_pipeline.stopping import AbstentionStopper, RecordOnlyStopper

        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU available")
        print("loading corpus, SPLADE lists and graph ...", flush=True)
        corpus, response, graph = D.corpus(), D.splade_response(args.dataset), D.graph()
        print("loading models ...", flush=True)
        # Same models and settings as run_sunar.py.
        cross_enc = CrossEncoder(D.paths()["cross_encoder"], device="cuda", trust_remote_code=True)
        nli_tok = AutoTokenizer.from_pretrained(D.paths()["nli_model"])
        nli_model = AutoModelForSequenceClassification.from_pretrained(D.paths()["nli_model"]).cuda()
        is_openai = args.model.lower().startswith("gpt-")
        llm = CountingLLM(get_llm_engine(args.model, args.temperature, args.samples), is_openai=is_openai)
        sunar_nar.setup(llm, cross_enc, nli_tok, nli_model, args.batch_prompt)
        import functools
        stopper_class = AbstentionStopper if args.method == "ours" else RecordOnlyStopper
        make_stopper = functools.partial(stopper_class, max_words=args.max_refusal_words, usage=lambda: llm.last_sampled)
        runner = sunar_nar.run_plain if args.reasoning == "plain" else sunar_nar.run_selfask
        log = (run_dir / "sunar_stdout.log").open("a") if args.keep_sunar_stdout else open(os.devnull, "w")

        for position, (i, q) in enumerate(pending, 1):
            set_seed(args.seed + i)  # resuming reproduces each question's random state
            llm.reset()
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(log), torch.inference_mode():
                    result = runner(q["question"], q["qid"], response, corpus, graph,
                                    batch_size=args.batch_size, make_stopper=make_stopper)
                nar = [nar_record(r) for r in result["nar_runs"]]
                if args.reasoning == "plain":
                    answers = {"plain": extract_answer(result["answer_raw"])}
                    raw = {"plain": result["answer_raw"]}
                else:
                    answers = {"selfask": extract_answer(result["sequential_reasoner_answer"]),
                               "selfask+mer": extract_answer(result["meta_reasoner_answer"])}
                    raw = {"selfask": result["sequential_reasoner_answer"], "selfask+mer": result["meta_reasoner_answer"]}
                scored_ids = [d for run in nar for b in run["batches"] for d in b["doc_ids"]]
                row = {
                    "qid": q["qid"], "question_index": i, "question": q["question"], "gold_answers": q["answers"],
                    "predictions": {k: {"answer": v, **generation_metrics(v, q["answers"])} for k, v in answers.items()},
                    "raw_outputs": raw,
                    "nar_loops": len(nar),
                    "batches": sum(len(run["batches"]) for run in nar),
                    "docs_scored": sum(run["docs_scored"] for run in nar),
                    "stopped_early": [run["stopped_early"] for run in nar],
                    "fallback_used": args.method == "ours" and args.reasoning == "plain" and not result["stopped_early"],
                    **llm.snapshot(),
                    "scored_recall": recall(scored_ids, q.get("gold_doc_ids")),
                    "evidence_recall": recall(result.get("evidence_ids", []), q.get("gold_doc_ids")) if args.reasoning == "plain" else None,
                    "followups_capped": result.get("followups_capped", False),
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                    "nar": nar,
                }
                append(out, row)
                status = " ".join(f"{k}={v['cover_em']:.0f}" for k, v in row["predictions"].items())
                status += f" docs={row['docs_scored']} batches={row['batches']} calls={row['llm_calls']}"
            except Exception as exc:  # recorded, never silently skipped
                append(errors, {"qid": q["qid"], "question_index": i, "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()})
                status = "ERROR (see .errors.jsonl)"
            print(f"{args.dataset}/{run_dir.name} {position}/{len(pending)} (test question {i + 1}) {status} "
                  f"({time.perf_counter() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
