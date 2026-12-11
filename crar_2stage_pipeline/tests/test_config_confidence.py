import json
import math

import pytest

from adaptive_retrieval.confidence import ConfidenceCalibrators, StageCalibrator
from adaptive_retrieval.config import ExperimentConfig


def test_config_rejects_batch_larger_than_budget():
    with pytest.raises(ValueError, match="document_budget"):
        ExperimentConfig(batch_size=11, document_budget=10).validate()


def test_stage_calibrator_and_threshold(tmp_path):
    payload = {
        "stages": {
            "stage1": {
                "feature_names": ["x"], "mean": [0.0], "scale": [1.0],
                "coefficients": [1.0], "intercept": 0.0, "threshold": 0.7,
            }
        }
    }
    path = tmp_path / "calibrator.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibrators = ConfidenceCalibrators.load(str(path))
    confidence = calibrators.confidence("stage1", {"x": 1.0})
    assert confidence == pytest.approx(1 / (1 + math.exp(-1)))
    assert calibrators.accepts("stage1", confidence)
