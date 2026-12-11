#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import re
import time
import traceback
from dataclasses import replace
from pathlib import Path

from crar.confidence import ConfidenceCalibrators, RawConfidence
from crar.config import ExperimentConfig
from crar.generator import LlamaAnswerGenerator
from crar.io_utils import (
    append_jsonl, atomic_json, digest, fingerprint, read_json, read_jsonl,
)
from crar.metrics import cover_em_f1
from crar.pipeline import CalibratedRankAwarePipeline
from crar.ranker import SunarCrossEncoderRanker
from crar.reasoning import MetaEvidenceReasoner, SearchainReasoner
from crar.retrieval import SpladeRetriever, SqliteNeighborGraph
from export_sunar import export


HERE = Path(__file__).resolve().parent
DATA = HERE / "assets/data"
VARIANTS = ("plain-crar", "crar-mer", "searchain-crar-mer")


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")


def package_versions() -> dict:
    result = {}
    for name in (
        "torch", "transformers", "sentence-transformers", "scikit-learn",
        "xgboost", "numpy", "scipy",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def source_fingerprints() -> dict:
    paths = sorted((HERE / "crar").glob("*.py")) + sorted(HERE.glob("*.py"))
    return {str(path.relative_to(HERE)): digest(path) for path in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibrated rank-aware adaptive SUNAR retrieval.")
    parser.add_argument("--dataset", choices=["wqa", "mqa", "calibration"], required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="plain-crar")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", help="Hugging Face model ID; overrides config.model")
    parser.add_argument("--answer-max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--run-name", help="Output/calibration namespace; defaults to model ID")
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--collect-calibration", action="store_true")
    parser.add_argument("--prepared-dir", type=Path, default=HERE / "prepared")
    parser.add_argument("--corpus", type=Path, default=DATA / "wiki_musique_corpus.json")
    parser.add_argument("--splade-index", type=Path, default=HERE / "indices/splade")
    parser.add_argument(
        "--graph-index", type=Path, default=HERE / "indices/gar_graph.sqlite"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.start_index < 0 or (args.max_questions is not None and args.max_questions < 1):
        parser.error("start-index must be non-negative and max-questions must be positive")
    if args.collect_calibration and args.dataset != "calibration":
        parser.error("--collect-calibration requires --dataset calibration")
    if args.dataset == "calibration" and not args.collect_calibration:
        parser.error("Calibration dataset runs require --collect-calibration")
    if args.collect_calibration and args.variant != "plain-crar":
        parser.error("Calibration collection uses --variant plain-crar")
    if args.collect_calibration and args.questions is None:
        parser.error(
            "Calibration collection requires an explicit --questions train/calibration/dev/validation manifest"
        )

    questions_path = args.questions or (
        args.prepared_dir / "splits" / f"{args.dataset}_test.json"
    )
    config_path = args.config or HERE / f"configs/{'wqa' if args.dataset == 'calibration' else args.dataset}.json"
    config = ExperimentConfig.load(config_path)
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.answer_max_tokens is not None:
        overrides["answer_max_tokens"] = args.answer_max_tokens
    if args.temperature is not None:
        overrides["sampling_temperature"] = args.temperature
    if overrides:
        config = replace(config, **overrides)
        config.validate()
    run_name = args.run_name or model_slug(config.model)
    calibrator_path = args.calibrator or HERE / f"calibration/{run_name}/calibrators.json"
    manifest = read_json(questions_path)
    expected = fingerprint({key: value for key, value in manifest.items() if key != "fingerprint"})
    if manifest.get("fingerprint") != expected:
        raise ValueError(f"Question manifest fingerprint is invalid: {questions_path}")
    recorded_corpus = Path(manifest["corpus"]["path"])
    if not recorded_corpus.is_absolute():
        recorded_corpus = HERE / recorded_corpus
    if recorded_corpus.resolve() != args.corpus.resolve():
        raise ValueError("Question manifest and --corpus refer to different files")
    if manifest["corpus"]["sha256"] != digest(args.corpus):
        raise ValueError("Corpus changed after question preparation")
    if not args.graph_index.exists():
        raise FileNotFoundError(
            f"Missing {args.graph_index}; create it with this folder's prepare_graph.py"
        )

    import torch
    from transformers import set_seed

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable; use --allow-cpu only for a slow smoke test")
    calibrators = (
        RawConfidence()
        if args.collect_calibration
        else ConfidenceCalibrators.load(str(calibrator_path))
    )
    run_dir = args.output_dir / run_name / args.variant / args.dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    graph_probe = SqliteNeighborGraph(args.graph_index)
    graph_metadata = graph_probe.metadata()
    graph_probe.close()
    provenance = {
        "dataset": args.dataset,
        "variant": args.variant,
        "run_name": run_name,
        "collect_calibration": args.collect_calibration,
        "questions": str(questions_path.resolve()),
        "questions_fingerprint": manifest["fingerprint"],
        "config": config.as_dict(),
        "calibrator": None if args.collect_calibration else {
            "path": str(calibrator_path.resolve()), "sha256": digest(calibrator_path)
        },
        "corpus_sha256": manifest["corpus"]["sha256"],
        "splade_manifest": fingerprint(read_json(args.splade_index / "manifest.json")),
        "graph_metadata": graph_metadata,
        "sources": source_fingerprints(),
        "packages": package_versions(),
    }

    with (run_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance_path = run_dir / "config.json"
        if provenance_path.exists() and read_json(provenance_path) != provenance:
            raise ValueError("Configuration or source changed; choose a different --output-dir")
        atomic_json(provenance_path, provenance)
        output_path = run_dir / "results.jsonl"
        completed = {row["qid"] for row in read_jsonl(output_path)}
        selected = list(enumerate(manifest["questions"]))[args.start_index:]
        if args.max_questions is not None:
            selected = selected[:args.max_questions]
        pending = [(index, row) for index, row in selected if row["qid"] not in completed]
        if pending:
            generator = LlamaAnswerGenerator(
                config.model, config.dtype, config.device_map,
                config.answer_max_tokens, config.confidence_samples,
                config.sampling_temperature, config.sampling_top_p,
                config.local_files_only,
            )
            retriever = SpladeRetriever(
                args.corpus, args.splade_index, HERE / "assets/source/SPLADE.py",
                config.splade_device, config.local_files_only,
            )
            ranker = SunarCrossEncoderRanker(
                config.ranker_model, config.ranker_device,
                config.ranker_batch_size, config.local_files_only,
            )
            graph = SqliteNeighborGraph(args.graph_index)
            pipeline = CalibratedRankAwarePipeline(
                generator, retriever, ranker, graph, calibrators, config,
                mer=(
                    MetaEvidenceReasoner(generator, config.mer_max_tokens)
                    if args.variant != "plain-crar" else None
                ),
                searchain=(
                    SearchainReasoner(
                        generator, retriever, ranker,
                        config.searchain_max_steps,
                        config.searchain_evidence_per_step,
                        config.candidate_pool_size,
                    )
                    if args.variant == "searchain-crar-mer" else None
                ),
            )
            for question_index, item in pending:
                started = time.perf_counter()
                set_seed(config.seed + question_index)
                try:
                    with torch.inference_mode():
                        result = pipeline.answer(
                            item["question"],
                            force_all_stages=args.collect_calibration,
                            variant=args.variant,
                        )
                    scores = cover_em_f1(result["answer"], item["answers"])
                    append_jsonl(
                        output_path,
                        {
                            "qid": item["qid"],
                            "query_group": item.get("query_group"),
                            "question_index": question_index,
                            "question": item["question"],
                            "gold_answers": item["answers"],
                            **result,
                            **scores,
                            "elapsed_seconds": time.perf_counter() - started,
                        },
                    )
                    status = "complete"
                except Exception as error:
                    append_jsonl(
                        run_dir / ".errors.jsonl",
                        {
                            "qid": item["qid"],
                            "query_group": item.get("query_group"),
                            "question_index": question_index,
                            "question": item["question"],
                            "error": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc(),
                        },
                    )
                    status = "error"
                    if args.fail_fast:
                        raise
                print(
                    f"{args.dataset} {question_index + 1}/{len(manifest['questions'])}: "
                    f"{status} ({time.perf_counter() - started:.2f}s)",
                    flush=True,
                )
            graph.close()
        else:
            print("All selected questions already complete")

        exported = run_dir / f"{args.variant.replace('-', '_')}_{args.dataset}.json"
        count = export(output_path, exported)
        print(f"Exported {count} SUNAR-format rows to {exported}")


if __name__ == "__main__":
    main()
