from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from functools import lru_cache

from .io_utils import read_json


FEATURE_NAMES = [
    "token_confidence",
    "answer_consistency",
    "evidence_support",
    "max_ranker_relevance",
]


@lru_cache(maxsize=None)
def _load_xgboost_booster(encoded_model: str):
    """Load an embedded XGBoost booster once per process."""
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(bytearray(base64.b64decode(encoded_model.encode("ascii"))))
    return booster


@dataclass(frozen=True)
class StageCalibrator:
    feature_names: list[str]
    mean: list[float]
    scale: list[float]
    coefficients: list[float]
    intercept: float
    threshold: float
    post_hoc: dict | None = None
    model_type: str = "logistic"
    model_payload: str | None = None

    def predict(self, features: dict[str, float]) -> float:
        values = [float(features.get(name, 0.0)) for name in self.feature_names]
        if self.model_type == "logistic":
            standardized = [
                (value - mean) / scale if scale else 0.0
                for value, mean, scale in zip(values, self.mean, self.scale)
            ]
            logit = self.intercept + sum(
                a * b for a, b in zip(self.coefficients, standardized)
            )
            if logit >= 0:
                probability = 1.0 / (1.0 + math.exp(-logit))
            else:
                exponential = math.exp(logit)
                probability = exponential / (1.0 + exponential)
        elif self.model_type == "xgboost":
            if not self.model_payload:
                raise ValueError("XGBoost calibrator is missing its embedded model")
            import numpy as np
            import xgboost as xgb

            matrix = xgb.DMatrix(np.asarray([values], dtype=np.float32))
            probability = float(_load_xgboost_booster(self.model_payload).predict(matrix)[0])
        else:
            raise ValueError(f"Unsupported classifier model: {self.model_type!r}")
        if self.post_hoc:
            if self.post_hoc.get("method") != "sigmoid":
                raise ValueError(f"Unsupported post-hoc method: {self.post_hoc.get('method')!r}")
            clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
            base_logit = math.log(clipped / (1.0 - clipped))
            calibrated_logit = (
                float(self.post_hoc["coefficient"]) * base_logit
                + float(self.post_hoc["intercept"])
            )
            if calibrated_logit >= 0:
                probability = 1.0 / (1.0 + math.exp(-calibrated_logit))
            else:
                exponential = math.exp(calibrated_logit)
                probability = exponential / (1.0 + exponential)
        return probability


class ConfidenceCalibrators:
    def __init__(self, stages: dict[str, StageCalibrator], metadata: dict | None = None):
        self.stages = stages
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: str) -> "ConfidenceCalibrators":
        payload = read_json(path)
        stages = {
            name: StageCalibrator(
                feature_names=value["feature_names"],
                mean=value["mean"],
                scale=value["scale"],
                coefficients=value["coefficients"],
                intercept=value["intercept"],
                threshold=value["threshold"],
                post_hoc=value.get("post_hoc"),
                model_type=value.get("model_type", "logistic"),
                model_payload=value.get("model_payload"),
            )
            for name, value in payload["stages"].items()
        }
        return cls(stages, payload.get("metadata"))

    def confidence(self, stage: str, features: dict[str, float]) -> float:
        key = "nar" if stage.startswith("nar") else stage
        if key not in self.stages:
            raise KeyError(f"No calibrator for stage {key!r}")
        return self.stages[key].predict(features)

    def accepts(self, stage: str, confidence: float) -> bool:
        key = "nar" if stage.startswith("nar") else stage
        return confidence >= self.stages[key].threshold


class RawConfidence:
    """Calibration-collection adapter; never permits an early exit."""

    @staticmethod
    def confidence(stage: str, features: dict[str, float]) -> float:
        del stage
        return float(features["token_confidence"] * features["answer_consistency"])

    @staticmethod
    def accepts(stage: str, confidence: float) -> bool:
        del stage, confidence
        return False
