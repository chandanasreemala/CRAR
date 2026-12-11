#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import math
from collections import defaultdict
from pathlib import Path

from crar.confidence import FEATURE_NAMES
from crar.io_utils import atomic_json, fingerprint, read_jsonl
from crar.metrics import cover_em_f1, normalize


HERE = Path(__file__).resolve().parent


def disabled_threshold(probabilities: list[float]) -> float:
    """Return a finite threshold above every possible probability."""
    del probabilities
    return math.nextafter(1.0, math.inf)


def choose_threshold(
    probabilities: list[float], labels: list[int],
    target_precision: float, minimum: int,
) -> tuple[float, dict]:
    if len(probabilities) != len(labels):
        raise ValueError("Probabilities and labels must have equal lengths")
    candidates = []
    for threshold in sorted(set(float(value) for value in probabilities), reverse=True):
        accepted = [
            label for probability, label in zip(probabilities, labels)
            if probability >= threshold
        ]
        if len(accepted) >= minimum:
            precision = sum(accepted) / len(accepted)
            if precision >= target_precision:
                candidates.append((len(accepted), threshold, precision))
    if not candidates:
        warning = (
            "No candidates reached this stage"
            if not probabilities
            else "No threshold satisfied the requested precision"
        )
        return disabled_threshold(probabilities), {
            "accepted": 0,
            "precision": None,
            "warning": warning,
        }
    accepted, threshold, precision = max(candidates, key=lambda item: item[0])
    return threshold, {"accepted": accepted, "precision": precision}


def choose_nar_threshold(
    records: list[dict], target_precision: float, minimum: int,
    require_stable_answer: bool,
) -> tuple[float, dict]:
    """Select a NAR threshold by simulating sequential per-question stopping."""
    probabilities = [
        candidate["probability"]
        for record in records
        for candidate in record["nar"]
    ]
    candidates = []
    for threshold in sorted(set(probabilities), reverse=True):
        accepted_labels = []
        accepted_rounds = []
        for record in records:
            for candidate in record["nar"]:
                stable = candidate["stable_with_previous"]
                if (
                    candidate["probability"] >= threshold
                    and (stable or not require_stable_answer)
                ):
                    accepted_labels.append(candidate["label"])
                    accepted_rounds.append(candidate["round_index"])
                    break
        if len(accepted_labels) >= minimum:
            precision = sum(accepted_labels) / len(accepted_labels)
            if precision >= target_precision:
                candidates.append(
                    (len(accepted_labels), threshold, precision, accepted_rounds)
                )
    if not candidates:
        warning = (
            "No candidates reached this stage"
            if not probabilities
            else "No threshold satisfied the requested precision"
        )
        return disabled_threshold(probabilities), {
            "accepted": 0,
            "precision": None,
            "accepted_by_round": {},
            "warning": warning,
        }
    accepted, threshold, precision, rounds = max(
        candidates, key=lambda item: item[0]
    )
    accepted_by_round = {
        str(round_index): rounds.count(round_index)
        for round_index in sorted(set(rounds))
    }
    return threshold, {
        "accepted": accepted,
        "precision": precision,
        "accepted_by_round": accepted_by_round,
    }


def group_candidates(rows: list[dict]) -> dict:
    grouped = defaultdict(lambda: {"features": [], "labels": []})
    for row in rows:
        for candidate in row["candidates"]:
            stage = "nar" if candidate["stage"].startswith("nar") else candidate["stage"]
            grouped[stage]["features"].append([
                float(candidate["confidence_features"].get(name, 0.0))
                for name in FEATURE_NAMES
            ])
            grouped[stage]["labels"].append(
                int(cover_em_f1(candidate["answer"], row["gold_answers"])["cover_em"])
            )
    return grouped


def candidates_for_row(row: dict) -> tuple[dict, dict, list[dict]]:
    closed = [candidate for candidate in row["candidates"] if candidate["stage"] == "closed_book"]
    retrieved = [candidate for candidate in row["candidates"] if candidate["stage"] == "retrieved"]
    nar = sorted(
        (candidate for candidate in row["candidates"] if candidate["stage"].startswith("nar")),
        key=lambda candidate: candidate["round_index"],
    )
    if len(closed) != 1 or len(retrieved) != 1 or not nar:
        raise ValueError(
            f"Question {row.get('qid')!r} must contain one closed-book, one retrieved, "
            "and at least one NAR candidate"
        )
    return closed[0], retrieved[0], nar


def build_threshold_records(rows: list[dict], fitted: dict) -> list[dict]:
    records = []
    for row in rows:
        closed, retrieved, nar = candidates_for_row(row)
        previous_answer = retrieved["answer"]
        nar_records = []
        traces = {
            trace.get("round_index"): trace
            for trace in row.get("nar_traces", [])
        }
        for candidate in nar:
            round_index = candidate["round_index"]
            stable = traces.get(round_index, {}).get("stable_with_previous")
            if stable is None:
                stable = normalize(candidate["answer"]) == normalize(previous_answer)
            nar_records.append({
                "round_index": round_index,
                "probability": fitted["nar"]["predict"](candidate["confidence_features"]),
                "label": int(cover_em_f1(candidate["answer"], row["gold_answers"])["cover_em"]),
                "stable_with_previous": bool(stable),
            })
            previous_answer = candidate["answer"]
        records.append({
            "qid": str(row["qid"]),
            "closed_book": {
                "probability": fitted["closed_book"]["predict"](closed["confidence_features"]),
                "label": int(cover_em_f1(closed["answer"], row["gold_answers"])["cover_em"]),
            },
            "retrieved": {
                "probability": fitted["retrieved"]["predict"](retrieved["confidence_features"]),
                "label": int(cover_em_f1(retrieved["answer"], row["gold_answers"])["cover_em"]),
            },
            "nar": nar_records,
        })
    return records


def select_cascade_thresholds(
    records: list[dict], target_precision: float, minimum: int,
    require_stable_nar_answer: bool,
) -> tuple[dict, dict]:
    """Tune thresholds on the questions that reach each stage in deployment."""
    closed_probabilities = [record["closed_book"]["probability"] for record in records]
    closed_labels = [record["closed_book"]["label"] for record in records]
    closed_threshold, closed_point = choose_threshold(
        closed_probabilities, closed_labels, target_precision, minimum
    )

    reached_retrieved = [
        record for record in records
        if record["closed_book"]["probability"] < closed_threshold
    ]
    retrieved_probabilities = [
        record["retrieved"]["probability"] for record in reached_retrieved
    ]
    retrieved_labels = [record["retrieved"]["label"] for record in reached_retrieved]
    retrieved_threshold, retrieved_point = choose_threshold(
        retrieved_probabilities, retrieved_labels, target_precision, minimum
    )

    reached_nar = [
        record for record in reached_retrieved
        if record["retrieved"]["probability"] < retrieved_threshold
    ]
    nar_threshold, nar_point = choose_nar_threshold(
        reached_nar, target_precision, minimum, require_stable_nar_answer
    )
    reached_nar_labels = [
        candidate["label"]
        for record in reached_nar
        for candidate in record["nar"]
    ]

    thresholds = {
        "closed_book": closed_threshold,
        "retrieved": retrieved_threshold,
        "nar": nar_threshold,
    }
    operating_points = {
        "closed_book": {
            "threshold_questions_reached": len(records),
            "threshold_examples": len(records),
            "threshold_correct": sum(closed_labels),
            "threshold_base_accuracy": sum(closed_labels) / len(closed_labels),
            **closed_point,
        },
        "retrieved": {
            "threshold_questions_reached": len(reached_retrieved),
            "threshold_examples": len(reached_retrieved),
            "threshold_correct": sum(retrieved_labels),
            "threshold_base_accuracy": (
                sum(retrieved_labels) / len(retrieved_labels)
                if retrieved_labels else None
            ),
            **retrieved_point,
        },
        "nar": {
            "threshold_questions_reached": len(reached_nar),
            "threshold_examples": len(reached_nar_labels),
            "threshold_correct": sum(reached_nar_labels),
            "threshold_base_accuracy": (
                sum(reached_nar_labels) / len(reached_nar_labels)
                if reached_nar_labels else None
            ),
            **nar_point,
        },
    }
    return thresholds, operating_points


def threshold_curve(
    probabilities: list[float], labels: list[int],
    stage_questions: int, all_questions: int,
) -> list[dict]:
    """Build the full precision/coverage curve for a single-candidate stage."""
    if len(probabilities) != len(labels):
        raise ValueError("Probabilities and labels must have equal lengths")
    curve = []
    for threshold in sorted(set(float(value) for value in probabilities), reverse=True):
        accepted_labels = [
            label for probability, label in zip(probabilities, labels)
            if probability >= threshold
        ]
        accepted = len(accepted_labels)
        curve.append({
            "threshold": threshold,
            "accepted": accepted,
            "correct": sum(accepted_labels),
            "precision": sum(accepted_labels) / accepted,
            "coverage_of_stage_input": accepted / stage_questions if stage_questions else 0.0,
            "coverage_of_all_dev_queries": accepted / all_questions if all_questions else 0.0,
        })
    return curve


def nar_threshold_curve(
    records: list[dict], require_stable_answer: bool, all_questions: int,
) -> list[dict]:
    """Build a per-question NAR curve using sequential stopping at each threshold."""
    probabilities = [
        candidate["probability"]
        for record in records
        for candidate in record["nar"]
    ]
    curve = []
    for threshold in sorted(set(probabilities), reverse=True):
        labels = []
        rounds = []
        for record in records:
            accepted_candidate = next((
                candidate for candidate in record["nar"]
                if candidate["probability"] >= threshold
                and (candidate["stable_with_previous"] or not require_stable_answer)
            ), None)
            if accepted_candidate is not None:
                labels.append(accepted_candidate["label"])
                rounds.append(accepted_candidate["round_index"])
        accepted = len(labels)
        curve.append({
            "threshold": threshold,
            "accepted": accepted,
            "correct": sum(labels),
            "precision": sum(labels) / accepted if accepted else None,
            "coverage_of_stage_input": accepted / len(records) if records else 0.0,
            "coverage_of_all_dev_queries": accepted / all_questions if all_questions else 0.0,
            "accepted_by_round": {
                str(round_index): rounds.count(round_index)
                for round_index in sorted(set(rounds))
            },
        })
    return curve


def summarize_curve(
    curve: list[dict], minimum_counts: list[int], precision_targets: list[float],
) -> dict:
    maximum_precision = {}
    for minimum in minimum_counts:
        eligible = [
            point for point in curve
            if point["accepted"] >= minimum and point["precision"] is not None
        ]
        best = max(
            eligible,
            key=lambda point: (point["precision"], point["accepted"]),
            default=None,
        )
        maximum_precision[str(minimum)] = (
            {
                "minimum_accepted": minimum,
                **best,
            }
            if best is not None else {
                "minimum_accepted": minimum,
                "available": False,
                "warning": "Fewer than the requested number of questions can be accepted",
            }
        )

    coverage_at_precision = {}
    for target in precision_targets:
        eligible = [
            point for point in curve
            if point["precision"] is not None and point["precision"] >= target
        ]
        best = max(
            eligible,
            key=lambda point: (point["accepted"], point["precision"]),
            default=None,
        )
        coverage_at_precision[f"{target:.2f}"] = (
            {
                "target_precision": target,
                **best,
            }
            if best is not None else {
                "target_precision": target,
                "accepted": 0,
                "precision": None,
                "coverage_of_stage_input": 0.0,
                "coverage_of_all_dev_queries": 0.0,
                "warning": "No threshold satisfies this precision target",
            }
        )
    return {
        "maximum_precision_by_minimum_accepted": maximum_precision,
        "maximum_coverage_by_precision_target": coverage_at_precision,
        "precision_coverage_curve": curve,
    }


def cascade_precision_coverage_diagnostics(
    records: list[dict], thresholds: dict, require_stable_nar_answer: bool,
    minimum_counts: list[int], precision_targets: list[float],
) -> dict:
    """Diagnose each stage on exactly the dev questions routed to that stage."""
    total = len(records)
    closed_curve = threshold_curve(
        [record["closed_book"]["probability"] for record in records],
        [record["closed_book"]["label"] for record in records],
        total, total,
    )
    reached_retrieved = [
        record for record in records
        if record["closed_book"]["probability"] < thresholds["closed_book"]
    ]
    retrieved_curve = threshold_curve(
        [record["retrieved"]["probability"] for record in reached_retrieved],
        [record["retrieved"]["label"] for record in reached_retrieved],
        len(reached_retrieved), total,
    )
    reached_nar = [
        record for record in reached_retrieved
        if record["retrieved"]["probability"] < thresholds["retrieved"]
    ]
    nar_curve = nar_threshold_curve(
        reached_nar, require_stable_nar_answer, total
    )
    return {
        "routing": {
            "all_dev_queries": total,
            "closed_book_input": total,
            "retrieved_input": len(reached_retrieved),
            "nar_input": len(reached_nar),
            "uses_selected_cascade_thresholds": True,
        },
        "closed_book": {
            "stage_input_questions": total,
            **summarize_curve(closed_curve, minimum_counts, precision_targets),
        },
        "retrieved": {
            "stage_input_questions": len(reached_retrieved),
            **summarize_curve(retrieved_curve, minimum_counts, precision_targets),
        },
        "nar": {
            "stage_input_questions": len(reached_nar),
            **summarize_curve(nar_curve, minimum_counts, precision_targets),
        },
    }


def reliability(probabilities: list[float], labels: list[int], bins: int = 10,
                lower_bound: float = 0.0) -> dict:
    """Return equal-width reliability bins and expected calibration error."""
    selected = [
        (float(probability), int(label))
        for probability, label in zip(probabilities, labels)
        if probability >= lower_bound
    ]
    rows = []
    for index in range(bins):
        left = lower_bound + (1.0 - lower_bound) * index / bins
        right = lower_bound + (1.0 - lower_bound) * (index + 1) / bins
        members = [
            (probability, label) for probability, label in selected
            if probability >= left and (probability < right or index == bins - 1)
        ]
        if not members:
            rows.append({"lower": left, "upper": right, "count": 0,
                         "mean_confidence": None, "accuracy": None})
            continue
        mean_confidence = sum(value[0] for value in members) / len(members)
        accuracy = sum(value[1] for value in members) / len(members)
        rows.append({"lower": left, "upper": right, "count": len(members),
                     "mean_confidence": mean_confidence, "accuracy": accuracy})
    ece = (
        sum(
            row["count"] * abs(row["accuracy"] - row["mean_confidence"])
            for row in rows
            if row["count"] > 0
        )
        / len(selected)
        if selected else None
    )
    return {"lower_bound": lower_bound, "examples": len(selected), "ece": ece, "bins": rows}


def calibration_report(probabilities: list[float], labels: list[int], bins: int,
                       high_confidence_boundary: float) -> dict:
    return {
        "overall": reliability(probabilities, labels, bins),
        "high_confidence": reliability(
            probabilities, labels, bins, high_confidence_boundary
        ),
    }


def apply_post_hoc(probability: float, post_hoc: dict | None) -> float:
    if not post_hoc:
        return probability
    clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
    value = post_hoc["coefficient"] * math.log(clipped / (1.0 - clipped)) + post_hoc["intercept"]
    return 1.0 / (1.0 + math.exp(-value)) if value >= 0 else math.exp(value) / (1.0 + math.exp(value))


def stage_examples(rows: list[dict], stage: str) -> tuple[list[dict], list[int]]:
    features, labels = [], []
    for row in rows:
        for candidate in row["candidates"]:
            candidate_stage = "nar" if candidate["stage"].startswith("nar") else candidate["stage"]
            if candidate_stage == stage:
                features.append(candidate["confidence_features"])
                labels.append(int(cover_em_f1(candidate["answer"], row["gold_answers"])["cover_em"]))
    return features, labels


def plot_reliability(report: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    stages = ("closed_book", "retrieved", "nar")
    panels = (
        ("before_post_hoc", "overall", "before post-hoc"),
        ("before_post_hoc", "high_confidence", "before / high-confidence"),
        ("after_post_hoc", "overall", "after post-hoc"),
        ("after_post_hoc", "high_confidence", "after / high-confidence"),
    )
    figure, axes = plt.subplots(4, 3, figsize=(14, 14), sharex=False, sharey=True)
    for column, stage in enumerate(stages):
        for row_index, (version, region, label) in enumerate(panels):
            axis = axes[row_index][column]
            section = report[stage][version][region]
            values = section["bins"]
            points = [item for item in values if item["count"]]
            axis.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
            axis.plot(
                [item["mean_confidence"] for item in points],
                [item["accuracy"] for item in points], marker="o",
            )
            ece = section["ece"]
            ece_text = "n/a" if ece is None else f"{ece:.4f}"
            axis.set_title(f"{stage} / {label}\nECE={ece_text}, n={section['examples']}")
            axis.set_xlim(section["lower_bound"], 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.set_xlabel("Mean confidence")
            axis.set_ylabel("Empirical accuracy")
            axis.grid(alpha=0.2)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def validate_sizes(named_rows: dict[str, list[dict]], expected: dict[str, int]) -> None:
    id_sets = {}
    group_sets = {}
    for name, rows in named_rows.items():
        ids = [str(row["qid"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} results contain duplicate question IDs")
        if len(ids) != expected[name]:
            raise ValueError(f"{name} must contain {expected[name]} queries; found {len(ids)}")
        if any(not row.get("query_group") for row in rows):
            raise ValueError(
                f"{name} results lack query_group metadata; recollect them from "
                "prepare_splits.py manifests"
            )
        id_sets[name] = set(ids)
        group_sets[name] = {str(row["query_group"]) for row in rows}
    names = list(id_sets)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                raise ValueError(f"{left}/{right} leakage for IDs: {sorted(overlap)[:5]}")
            group_overlap = group_sets[left] & group_sets[right]
            if group_overlap:
                raise ValueError(
                    f"{left}/{right} related-query leakage for groups: "
                    f"{sorted(group_overlap)[:5]}"
                )


def cascade_validation(records: list[dict], thresholds: dict, require_stable: bool) -> dict:
    reached = {"closed_book": len(records), "retrieved": 0, "nar": 0}
    accepted = defaultdict(list)
    remaining = 0
    for record in records:
        if record["closed_book"]["probability"] >= thresholds["closed_book"]:
            accepted["closed_book"].append(record["closed_book"]["label"])
            continue
        reached["retrieved"] += 1
        if record["retrieved"]["probability"] >= thresholds["retrieved"]:
            accepted["retrieved"].append(record["retrieved"]["label"])
            continue
        reached["nar"] += 1
        nar_acceptance = next((
            candidate for candidate in record["nar"]
            if candidate["probability"] >= thresholds["nar"]
            and (candidate["stable_with_previous"] or not require_stable)
        ), None)
        if nar_acceptance:
            accepted["nar"].append(nar_acceptance["label"])
        else:
            remaining += 1
    return {
        "questions": len(records),
        "stages": {
            stage: {
                "reached": reached[stage],
                "accepted": len(accepted[stage]),
                "coverage_of_all_queries": len(accepted[stage]) / len(records),
                "precision": sum(accepted[stage]) / len(accepted[stage]) if accepted[stage] else None,
            }
            for stage in ("closed_book", "retrieved", "nar")
        },
        "not_accepted_early": remaining,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train classifiers, assess/post-hoc calibrate, tune cascade, and validate."
    )
    parser.add_argument("train_results", type=Path)
    parser.add_argument("--calibration-results", type=Path, required=True)
    parser.add_argument("--dev-results", type=Path, required=True)
    parser.add_argument("--validation-results", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=HERE / "calibration/calibrators.json"
    )
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument("--minimum-accepted", type=int, default=10)
    parser.add_argument(
        "--classifier", choices=["logistic", "xgboost"], default="logistic",
        help="Stage-classifier backend; both use the same post-hoc calibration flow.",
    )
    parser.add_argument("--xgb-estimators", type=int, default=300)
    parser.add_argument("--xgb-max-depth", type=int, default=3)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample-bytree", type=float, default=1.0)
    parser.add_argument("--xgb-n-jobs", type=int, default=4)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--max-ece", type=float, default=0.05)
    parser.add_argument("--max-high-confidence-ece", type=float, default=0.05)
    parser.add_argument("--minimum-high-confidence-examples", type=int, default=20)
    parser.add_argument(
        "--diagnostic-minimum-counts", type=int, nargs="+", default=[10, 25, 50],
        help="Minimum accepted-query counts used in maximum-precision diagnostics.",
    )
    parser.add_argument(
        "--diagnostic-precision-targets", type=float, nargs="+",
        default=[0.60, 0.70, 0.75, 0.80, 0.90],
        help="Precision targets used in maximum-coverage diagnostics.",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reliability-diagram", type=Path)
    parser.add_argument("--expected-train", type=int, default=2000)
    parser.add_argument("--expected-calibration", type=int, default=500)
    parser.add_argument("--expected-dev", type=int, default=500)
    parser.add_argument("--expected-validation", type=int, default=500)
    parser.add_argument(
        "--require-stable-nar-answer", action=argparse.BooleanOptionalAction,
        default=True,
        help="Require consecutive normalized NAR answers to agree when tuning its threshold.",
    )
    args = parser.parse_args()
    expected_sizes = (
        args.expected_train, args.expected_calibration,
        args.expected_dev, args.expected_validation,
    )
    if (not 0 < args.target_precision <= 1 or args.minimum_accepted < 1
            or args.minimum_high_confidence_examples < 1 or args.ece_bins < 2
            or args.max_ece < 0 or args.max_high_confidence_ece < 0
            or any(value < 1 for value in expected_sizes)
            or any(value < 1 for value in args.diagnostic_minimum_counts)
            or any(not 0 < value <= 1 for value in args.diagnostic_precision_targets)
            or args.xgb_estimators < 1 or args.xgb_max_depth < 1
            or args.xgb_learning_rate <= 0 or args.xgb_n_jobs < 1
            or not 0 < args.xgb_subsample <= 1
            or not 0 < args.xgb_colsample_bytree <= 1):
        parser.error("precision/ECE options and expected split sizes are invalid")
    diagnostic_minimum_counts = sorted(set(args.diagnostic_minimum_counts))
    diagnostic_precision_targets = sorted(set(args.diagnostic_precision_targets))

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if args.classifier == "xgboost":
        from xgboost import XGBClassifier

    named_rows = {
        "train": read_jsonl(args.train_results),
        "calibration": read_jsonl(args.calibration_results),
        "dev": read_jsonl(args.dev_results),
        "validation": read_jsonl(args.validation_results),
    }
    if any(not rows for rows in named_rows.values()):
        missing = [name for name, rows in named_rows.items() if not rows]
        raise ValueError(f"Empty result sets: {missing}")
    validate_sizes(named_rows, {
        "train": args.expected_train, "calibration": args.expected_calibration,
        "dev": args.expected_dev, "validation": args.expected_validation,
    })
    train_rows = named_rows["train"]

    fitted = {}
    stages = {}
    summary = {}
    calibration_metrics = {}
    for stage in ("closed_book", "retrieved", "nar"):
        train_features, train_labels = stage_examples(train_rows, stage)
        if not train_labels or len(set(train_labels)) != 2:
            raise ValueError(f"Stage {stage!r} needs both correct and incorrect calibration examples")
        train_matrix = [[float(item.get(name, 0.0)) for name in FEATURE_NAMES] for item in train_features]
        if args.classifier == "logistic":
            scaler = StandardScaler().fit(train_matrix)
            transformed = scaler.transform(train_matrix)
            model = LogisticRegression(max_iter=2000, random_state=0).fit(
                transformed, train_labels
            )

            def base_predict(features, *, stage_scaler=scaler, stage_model=model):
                values = [[float(features.get(name, 0.0)) for name in FEATURE_NAMES]]
                return float(stage_model.predict_proba(stage_scaler.transform(values))[0, 1])

            serialized_model = {
                "model_type": "logistic",
                "mean": scaler.mean_.astype(float).tolist(),
                "scale": scaler.scale_.astype(float).tolist(),
                "coefficients": model.coef_[0].astype(float).tolist(),
                "intercept": float(model.intercept_[0]),
                "model_payload": None,
            }
        else:
            model = XGBClassifier(
                n_estimators=args.xgb_estimators,
                max_depth=args.xgb_max_depth,
                learning_rate=args.xgb_learning_rate,
                subsample=args.xgb_subsample,
                colsample_bytree=args.xgb_colsample_bytree,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=0,
                n_jobs=args.xgb_n_jobs,
                verbosity=0,
            ).fit(train_matrix, train_labels)

            def base_predict(features, *, stage_model=model):
                values = [[float(features.get(name, 0.0)) for name in FEATURE_NAMES]]
                return float(stage_model.predict_proba(values)[0, 1])

            serialized_model = {
                "model_type": "xgboost",
                "mean": [],
                "scale": [],
                "coefficients": [],
                "intercept": 0.0,
                "model_payload": base64.b64encode(
                    bytes(model.get_booster().save_raw())
                ).decode("ascii"),
            }

        calibration_features, calibration_labels = stage_examples(named_rows["calibration"], stage)
        before = [base_predict(features) for features in calibration_features]
        before_report = calibration_report(
            before, calibration_labels, args.ece_bins, args.target_precision
        )
        high = before_report["high_confidence"]
        needs_post_hoc = (
            before_report["overall"]["ece"] > args.max_ece
            or (
                high["examples"] >= args.minimum_high_confidence_examples
                and high["ece"] > args.max_high_confidence_ece
            )
        )
        post_hoc = None
        if needs_post_hoc:
            if len(set(calibration_labels)) != 2:
                raise ValueError(f"Stage {stage!r} calibration set needs both classes for post-hoc fitting")
            logits = [[math.log(min(max(value, 1e-12), 1 - 1e-12) /
                                (1 - min(max(value, 1e-12), 1 - 1e-12)))] for value in before]
            sigmoid = LogisticRegression(C=1e6, max_iter=2000, random_state=0).fit(
                logits, calibration_labels
            )
            post_hoc = {
                "method": "sigmoid",
                "coefficient": float(sigmoid.coef_[0, 0]),
                "intercept": float(sigmoid.intercept_[0]),
            }

        def predict(features, *, predictor=base_predict, mapping=post_hoc):
            return apply_post_hoc(predictor(features), mapping)

        after = [apply_post_hoc(value, post_hoc) for value in before]
        after_report = calibration_report(
            after, calibration_labels, args.ece_bins, args.target_precision
        )
        fitted[stage] = {"predict": predict}
        stages[stage] = {
            "feature_names": FEATURE_NAMES,
            **serialized_model,
            "post_hoc": post_hoc,
        }
        summary[stage] = {
            "classifier": args.classifier,
            "training_examples": len(train_labels),
            "training_correct": sum(train_labels),
            "training_base_accuracy": sum(train_labels) / len(train_labels),
            "post_hoc_applied": post_hoc is not None,
        }
        calibration_metrics[stage] = {
            "post_hoc_applied": post_hoc is not None,
            "decision_limits": {
                "max_ece": args.max_ece,
                "max_high_confidence_ece": args.max_high_confidence_ece,
                "minimum_high_confidence_examples": args.minimum_high_confidence_examples,
            },
            "before_post_hoc": before_report,
            "after_post_hoc": after_report,
        }

    threshold_records = build_threshold_records(named_rows["dev"], fitted)
    thresholds, operating_points = select_cascade_thresholds(
        threshold_records, args.target_precision, args.minimum_accepted,
        args.require_stable_nar_answer,
    )
    for stage in ("closed_book", "retrieved", "nar"):
        stages[stage]["threshold"] = float(thresholds[stage])
        summary[stage].update({"threshold": thresholds[stage], **operating_points[stage]})

    dev_precision_coverage = cascade_precision_coverage_diagnostics(
        threshold_records, thresholds, args.require_stable_nar_answer,
        diagnostic_minimum_counts, diagnostic_precision_targets,
    )

    validation_records = build_threshold_records(named_rows["validation"], fitted)
    validation_reliability = {}
    for stage in ("closed_book", "retrieved", "nar"):
        if stage == "nar":
            probabilities = [item["probability"] for row in validation_records for item in row["nar"]]
            labels = [item["label"] for row in validation_records for item in row["nar"]]
        else:
            probabilities = [row[stage]["probability"] for row in validation_records]
            labels = [row[stage]["label"] for row in validation_records]
        validation_reliability[stage] = calibration_report(
            probabilities, labels, args.ece_bins, args.target_precision
        )
    validation = {
        "reliability": validation_reliability,
        "cascade": cascade_validation(validation_records, thresholds, args.require_stable_nar_answer),
    }

    payload = {
        "version": 4,
        "stages": stages,
        "metadata": {
            "training_source": str(args.train_results.resolve()),
            "training_source_fingerprint": fingerprint(train_rows),
            "calibration_source": str(args.calibration_results.resolve()),
            "calibration_source_fingerprint": fingerprint(named_rows["calibration"]),
            "dev_source": str(args.dev_results.resolve()),
            "dev_source_fingerprint": fingerprint(named_rows["dev"]),
            "validation_source": str(args.validation_results.resolve()),
            "validation_source_fingerprint": fingerprint(named_rows["validation"]),
            "threshold_selection": "sequential_cascade",
            "require_stable_nar_answer": args.require_stable_nar_answer,
            "target_precision": args.target_precision,
            "minimum_accepted": args.minimum_accepted,
            "classifier": args.classifier,
            "classifier_parameters": (
                {
                    "n_estimators": args.xgb_estimators,
                    "max_depth": args.xgb_max_depth,
                    "learning_rate": args.xgb_learning_rate,
                    "subsample": args.xgb_subsample,
                    "colsample_bytree": args.xgb_colsample_bytree,
                    "tree_method": "hist",
                    "n_jobs": args.xgb_n_jobs,
                }
                if args.classifier == "xgboost" else {"max_iter": 2000}
            ),
            "diagnostic_minimum_counts": diagnostic_minimum_counts,
            "diagnostic_precision_targets": diagnostic_precision_targets,
            "summary": summary,
        },
    }
    atomic_json(args.output, payload)
    report = {
        "calibration": calibration_metrics,
        "dev_operating_points": operating_points,
        "dev_precision_coverage": dev_precision_coverage,
        "validation": validation,
    }
    report_path = args.report or args.output.with_name(args.output.stem + "_report.json")
    diagram_path = args.reliability_diagram or args.output.with_name(
        args.output.stem + "_reliability.png"
    )
    atomic_json(report_path, report)
    plot_reliability(calibration_metrics, diagram_path)
    diagnostic_summary = {
        stage: {
            key: value
            for key, value in dev_precision_coverage[stage].items()
            if key != "precision_coverage_curve"
        }
        for stage in ("closed_book", "retrieved", "nar")
    }
    print(json.dumps({
        "summary": summary,
        "dev_precision_coverage": diagnostic_summary,
        "validation": validation["cascade"],
    }, indent=2))
    print(f"Wrote calibrators to {args.output}")
    print(f"Wrote calibration/validation report to {report_path}")
    print(f"Wrote reliability diagram to {diagram_path}")


if __name__ == "__main__":
    main()
