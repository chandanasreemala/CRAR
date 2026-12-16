#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "crar_3stage_pipeline"
sys.path.insert(1, str(LEGACY))

from adaptive_retrieval.confidence import ConfidenceCalibrators, FirstAnswerPolicy, RawConfidence
from adaptive_retrieval.config import ExperimentConfig
from adaptive_retrieval.metrics import cover_em_f1
from adaptive_retrieval.pipeline import CalibratedAdaptiveRetrievalPipeline
from crar.generator import LlamaAnswerGenerator
from crar.io_utils import append_jsonl, atomic_json, digest, fingerprint, read_json, read_jsonl
from crar.ranker import SunarCrossEncoderRanker
from crar.retrieval import SpladeRetriever, SqliteNeighborGraph


def model_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibrated adaptive retrieval.")
    parser.add_argument("--dataset", choices=["wqa", "mqa", "calibration"], required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--run-name")
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--collect-calibration", action="store_true")
    parser.add_argument("--prepared-dir", type=Path, default=LEGACY / "prepared")
    parser.add_argument("--corpus", type=Path, default=LEGACY / "assets/data/wiki_musique_corpus.json")
    parser.add_argument("--splade-index", type=Path, default=LEGACY / "indices/splade")
    parser.add_argument("--graph-index", type=Path, default=LEGACY / "indices/gar_graph.sqlite")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.collect_calibration != (args.dataset == "calibration"):
        parser.error("dataset=calibration and --collect-calibration must be used together")
    if args.collect_calibration and args.questions is None:
        parser.error("calibration collection requires --questions")
    if args.start_index < 0 or (args.max_questions is not None and args.max_questions < 1):
        parser.error("start-index must be non-negative and max-questions must be positive")

    config_path = args.config or HERE / f"configs/{'wqa' if args.dataset == 'calibration' else args.dataset}.json"
    config = ExperimentConfig.load(config_path)
    if args.model:
        config = replace(config, model=args.model)
        config.validate()
    run_name = args.run_name or model_slug(config.model)
    questions_path = args.questions or args.prepared_dir / "splits" / f"{args.dataset}_test.json"
    manifest = read_json(questions_path)
    expected = fingerprint({key: value for key, value in manifest.items() if key != "fingerprint"})
    if manifest.get("fingerprint") != expected:
        raise ValueError(f"Question manifest fingerprint is invalid: {questions_path}")
    if manifest["corpus"]["sha256"] != digest(args.corpus):
        raise ValueError("Corpus changed after question preparation")

    import torch
    from transformers import set_seed
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable; use --allow-cpu only for a slow smoke test")
    calibrator_path = args.calibrator or HERE / f"calibration/{run_name}/calibrators.json"
    use_calibrator = not args.collect_calibration and not config.stop_on_first_answer
    if args.collect_calibration:
        calibrators = RawConfidence()
    elif config.stop_on_first_answer:
        calibrators = FirstAnswerPolicy()  # no model and no threshold
    else:
        calibrators = ConfidenceCalibrators.load(str(calibrator_path))
    run_dir = args.output_dir / run_name / args.dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "method": "car", "dataset": args.dataset, "run_name": run_name,
        "questions": str(questions_path.resolve()), "questions_fingerprint": manifest["fingerprint"],
        "config": config.as_dict(), "collect_calibration": args.collect_calibration,
        "calibrator": None if not use_calibrator else {
            "path": str(calibrator_path.resolve()), "sha256": digest(calibrator_path),
        },
        "sources": {
            str(path.relative_to(HERE)): digest(path)
            for path in sorted((HERE / "adaptive_retrieval").glob("*.py")) + [HERE / "run.py"]
        },
    }
    with (run_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance_path = run_dir / "config.json"
        if provenance_path.exists() and read_json(provenance_path) != provenance:
            raise ValueError("Configuration changed; choose a different output directory or run name")
        atomic_json(provenance_path, provenance)
        output = run_dir / "results.jsonl"
        completed = {row["qid"] for row in read_jsonl(output)}
        selected = list(enumerate(manifest["questions"]))[args.start_index:]
        if args.max_questions is not None:
            selected = selected[:args.max_questions]
        pending = [(i, row) for i, row in selected if row["qid"] not in completed]
        if pending:
            generator = LlamaAnswerGenerator(
                config.model, config.dtype, config.device_map, config.answer_max_tokens,
                config.confidence_samples, config.sampling_temperature,
                config.sampling_top_p, config.local_files_only,
            )
            retriever = SpladeRetriever(
                args.corpus, args.splade_index, LEGACY / "assets/source/SPLADE.py",
                config.splade_device, config.local_files_only,
            )
            ranker = SunarCrossEncoderRanker(
                config.ranker_model, config.ranker_device,
                config.ranker_batch_size, config.local_files_only,
            )
            graph = SqliteNeighborGraph(args.graph_index)
            pipeline = CalibratedAdaptiveRetrievalPipeline(
                generator, retriever, ranker, graph, calibrators, config
            )
            for index, item in pending:
                started = time.perf_counter()
                set_seed(config.seed + index)
                try:
                    with torch.inference_mode():
                        result = pipeline.answer(item["question"], args.collect_calibration)
                    scores = cover_em_f1(result["answer"], item["answers"])
                    append_jsonl(output, {
                        "qid": item["qid"], "query_group": item.get("query_group"),
                        "question_index": index, "question": item["question"],
                        "gold_answers": item["answers"], **result, **scores,
                        "elapsed_seconds": time.perf_counter() - started,
                    })
                    status = "complete"
                except Exception as error:
                    append_jsonl(run_dir / ".errors.jsonl", {
                        "qid": item["qid"], "error": f"{type(error).__name__}: {error}",
                        "traceback": traceback.format_exc(),
                    })
                    status = "error"
                    if args.fail_fast:
                        raise
                print(f"{args.dataset} {index + 1}/{len(manifest['questions'])}: {status}", flush=True)
            graph.close()
        rows = read_jsonl(output)
        summary = {
            "questions": len(rows),
            "accuracy": sum(row["accuracy"] for row in rows) / len(rows) if rows else None,
            **{
                key: sum(row[key] for row in rows) / len(rows) if rows else None
                for key in ("documents_processed", "cross_encoder_evaluations", "graph_lookups", "generations", "stopping_batch")
            },
            "totals": {
                key: sum(row[key] for row in rows)
                for key in ("documents_processed", "cross_encoder_evaluations", "graph_lookups", "generations", "splade_searches")
            },
        }
        atomic_json(run_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
