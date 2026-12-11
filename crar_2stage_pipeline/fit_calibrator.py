#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from adaptive_retrieval.confidence import FEATURE_NAMES
from adaptive_retrieval.metrics import cover_em_f1


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def label(candidate: dict, row: dict) -> int:
    return int(cover_em_f1(candidate["answer"], row["gold_answers"])["cover_em"])


def stage_candidates(rows: list[dict], stage: str):
    for row in rows:
        for candidate in row["candidates"]:
            if candidate["stage"] == stage:
                yield row, candidate


def fit_stage(rows: list[dict], stage: str) -> tuple[dict, callable]:
    examples = list(stage_candidates(rows, stage))
    if not examples:
        raise ValueError(f"No {stage} candidates found")
    x = np.asarray([
        [float(candidate["confidence_features"].get(name, 0.0)) for name in FEATURE_NAMES]
        for _, candidate in examples
    ])
    y = np.asarray([label(candidate, row) for row, candidate in examples])
    if len(set(y.tolist())) < 2:
        raise ValueError(f"{stage} training labels need both correct and incorrect examples")
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(max_iter=2000, random_state=0).fit(scaler.transform(x), y)

    def predict(features: dict) -> float:
        values = np.asarray([[float(features.get(name, 0.0)) for name in FEATURE_NAMES]])
        return float(classifier.predict_proba(scaler.transform(values))[0, 1])

    payload = {
        "feature_names": FEATURE_NAMES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "threshold": math.nextafter(1.0, math.inf),
    }
    return payload, predict


def fit_post_hoc(rows: list[dict], stage: str, payload: dict, predict: callable):
    examples = list(stage_candidates(rows, stage))
    labels = np.asarray([label(candidate, row) for row, candidate in examples])
    if not examples or len(set(labels.tolist())) < 2:
        return payload, predict
    probabilities = np.asarray([
        predict(candidate["confidence_features"]) for _, candidate in examples
    ])
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    logits = np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)
    mapping = LogisticRegression(max_iter=2000, random_state=0).fit(logits, labels)
    coefficient = float(mapping.coef_[0, 0])
    intercept = float(mapping.intercept_[0])

    def calibrated(features: dict) -> float:
        probability = min(max(predict(features), 1e-12), 1.0 - 1e-12)
        value = coefficient * math.log(probability / (1.0 - probability)) + intercept
        return 1.0 / (1.0 + math.exp(-value)) if value >= 0 else math.exp(value) / (1.0 + math.exp(value))

    payload["post_hoc"] = {
        "method": "sigmoid", "coefficient": coefficient, "intercept": intercept,
    }
    return payload, calibrated


def choose_threshold(points: list[tuple[float, int]], target: float, minimum: int):
    choices = []
    for threshold in sorted({probability for probability, _ in points}, reverse=True):
        accepted = [truth for probability, truth in points if probability >= threshold]
        precision = sum(accepted) / len(accepted)
        if len(accepted) >= minimum and precision >= target:
            choices.append((len(accepted), threshold, precision))
    if not choices:
        return math.nextafter(1.0, math.inf), {"accepted": 0, "precision": None}
    accepted, threshold, precision = max(choices)
    return threshold, {"accepted": accepted, "precision": precision}


def tune(rows: list[dict], predictors: dict, target: float, minimum: int):
    stage1_points = []
    per_question = []
    for row in rows:
        first = next(candidate for candidate in row["candidates"] if candidate["stage"] == "stage1")
        probability = predictors["stage1"](first["confidence_features"])
        stage1_points.append((probability, label(first, row)))
        later = [
            (predictors["stage2"](candidate["confidence_features"]), label(candidate, row), candidate["batch_index"])
            for candidate in row["candidates"] if candidate["stage"] == "stage2"
        ]
        per_question.append((probability, later))
    tau1, report1 = choose_threshold(stage1_points, target, minimum)
    routed = [later for probability, later in per_question if probability < tau1]
    possible = sorted({probability for later in routed for probability, _, _ in later}, reverse=True)
    choices = []
    for threshold in possible:
        accepted = []
        batches = []
        for later in routed:
            match = next((item for item in later if item[0] >= threshold), None)
            if match:
                accepted.append(match[1])
                batches.append(match[2])
        if accepted and len(accepted) >= minimum:
            precision = sum(accepted) / len(accepted)
            if precision >= target:
                choices.append((len(accepted), threshold, precision, batches))
    if choices:
        accepted, tau2, precision, batches = max(choices, key=lambda item: item[0])
        report2 = {
            "accepted": accepted,
            "precision": precision,
            "accepted_by_batch": {str(i): batches.count(i) for i in sorted(set(batches))},
        }
    else:
        tau2 = math.nextafter(1.0, math.inf)
        report2 = {"accepted": 0, "precision": None, "accepted_by_batch": {}}
    return {"stage1": tau1, "stage2": tau2}, {
        "stage1": {"questions_reached": len(rows), **report1},
        "stage2": {"questions_reached": len(routed), **report2},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit CAR batch-confidence calibrators and τ1/τ2.")
    parser.add_argument("train_results", type=Path)
    parser.add_argument("--calibration-results", type=Path)
    parser.add_argument("--dev-results", type=Path, required=True)
    parser.add_argument("--target-precision", type=float, default=0.9)
    parser.add_argument("--minimum-accepted", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.target_precision <= 1 or args.minimum_accepted < 1:
        parser.error("target precision must be in (0, 1] and minimum accepted must be positive")
    train, dev = read_jsonl(args.train_results), read_jsonl(args.dev_results)
    calibration = read_jsonl(args.calibration_results) if args.calibration_results else []
    stages, predictors = {}, {}
    for stage in ("stage1", "stage2"):
        stages[stage], predictors[stage] = fit_stage(train, stage)
        if calibration:
            stages[stage], predictors[stage] = fit_post_hoc(
                calibration, stage, stages[stage], predictors[stage]
            )
    thresholds, report = tune(
        dev, predictors, args.target_precision, args.minimum_accepted
    )
    for stage, threshold in thresholds.items():
        stages[stage]["threshold"] = threshold
    atomic_json(args.output, {
        "stages": stages,
        "metadata": {
            "target_precision": args.target_precision,
            "minimum_accepted": args.minimum_accepted,
            "training_questions": len(train),
            "calibration_questions": len(calibration),
            "dev_questions": len(dev),
            "threshold_report": report,
        },
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
