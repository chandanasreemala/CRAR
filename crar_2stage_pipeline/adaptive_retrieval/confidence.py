from __future__ import annotations

import math
from dataclasses import dataclass


FEATURE_NAMES = [
    "token_confidence",
    "answer_consistency",
    "evidence_support",
    "max_ranker_relevance",
]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


@dataclass(frozen=True)
class StageCalibrator:
    feature_names: list[str]
    mean: list[float]
    scale: list[float]
    coefficients: list[float]
    intercept: float
    threshold: float
    post_hoc: dict | None = None

    def predict(self, features: dict[str, float]) -> float:
        values = [float(features.get(name, 0.0)) for name in self.feature_names]
        standardized = [
            (value - mean) / scale if scale else 0.0
            for value, mean, scale in zip(values, self.mean, self.scale)
        ]
        probability = _sigmoid(
            self.intercept + sum(a * b for a, b in zip(self.coefficients, standardized))
        )
        if self.post_hoc:
            clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
            logit = math.log(clipped / (1.0 - clipped))
            probability = _sigmoid(
                float(self.post_hoc["coefficient"]) * logit
                + float(self.post_hoc["intercept"])
            )
        return probability


class ConfidenceCalibrators:
    def __init__(self, stages: dict[str, StageCalibrator], metadata: dict | None = None):
        self.stages = stages
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: str) -> "ConfidenceCalibrators":
        import json
        from pathlib import Path

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        stages = {
            name: StageCalibrator(
                feature_names=value["feature_names"], mean=value["mean"],
                scale=value["scale"], coefficients=value["coefficients"],
                intercept=value["intercept"], threshold=value["threshold"],
                post_hoc=value.get("post_hoc"),
            )
            for name, value in payload["stages"].items()
        }
        return cls(stages, payload.get("metadata"))

    def confidence(self, stage: str, features: dict[str, float]) -> float:
        return self.stages[stage].predict(features)

    def accepts(self, stage: str, confidence: float) -> bool:
        return confidence >= self.stages[stage].threshold


class RawConfidence:
    """Collection adapter: creates a useful trace but never stops early."""

    @staticmethod
    def confidence(stage: str, features: dict[str, float]) -> float:
        del stage
        return float(features["token_confidence"] * features["answer_consistency"])

    @staticmethod
    def accepts(stage: str, confidence: float) -> bool:
        del stage, confidence
        return False


class FirstAnswerPolicy:
    """No model and no threshold: any batch that answers is accepted at once.

    The pipeline gives an abstaining batch confidence 0.0 and never asks to accept it, so
    "accept anything above zero" means "stop at the first batch that answers".
    """

    @staticmethod
    def confidence(stage: str, features: dict[str, float]) -> float:
        del stage, features
        return 1.0

    @staticmethod
    def accepts(stage: str, confidence: float) -> bool:
        del stage
        return confidence > 0.0
