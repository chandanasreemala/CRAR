import base64
import math

import pytest

from crar.confidence import ConfidenceCalibrators, StageCalibrator


def test_stage_calibrator_applies_standardized_logistic_mapping():
    calibrator = StageCalibrator(
        feature_names=["score"], mean=[0.5], scale=[0.25],
        coefficients=[2.0], intercept=-1.0, threshold=0.7,
    )
    expected = 1 / (1 + math.exp(-1.0))
    assert calibrator.predict({"score": 0.75}) == expected


def test_stage_alias_and_threshold():
    stage = StageCalibrator(["x"], [0.0], [1.0], [1.0], 0.0, 0.6)
    calibrators = ConfidenceCalibrators({"nar": stage})
    confidence = calibrators.confidence("nar_round_2", {"x": 1.0})
    assert confidence > 0.6
    assert calibrators.accepts("nar_round_2", confidence)


def test_stage_calibrator_applies_serialized_post_hoc_sigmoid():
    stage = StageCalibrator(
        ["x"], [0.0], [1.0], [1.0], 0.0, 0.5,
        post_hoc={"method": "sigmoid", "coefficient": 2.0, "intercept": -1.0},
    )
    # Base logit is 1.0; post-hoc logit is therefore 2 * 1 - 1 = 1.
    assert stage.predict({"x": 1.0}) == 1 / (1 + math.exp(-1.0))


def test_xgboost_stage_calibrator_round_trip():
    xgboost = pytest.importorskip("xgboost")
    model = xgboost.XGBClassifier(
        n_estimators=2,
        max_depth=1,
        learning_rate=0.3,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=0,
        n_jobs=1,
        verbosity=0,
    ).fit([[0.0], [0.2], [0.8], [1.0]], [0, 0, 1, 1])
    payload = base64.b64encode(bytes(model.get_booster().save_raw())).decode("ascii")
    calibrator = StageCalibrator(
        feature_names=["signal"],
        mean=[],
        scale=[],
        coefficients=[],
        intercept=0.0,
        threshold=0.5,
        model_type="xgboost",
        model_payload=payload,
    )

    expected = float(model.predict_proba([[0.9]])[0, 1])

    assert calibrator.predict({"signal": 0.9}) == pytest.approx(expected)
