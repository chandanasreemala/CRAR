from fit_calibrator import (
    choose_nar_threshold,
    nar_threshold_curve,
    reliability,
    select_cascade_thresholds,
    summarize_curve,
    threshold_curve,
)


def nar_candidate(probability, label, round_index, stable=True):
    return {
        "probability": probability,
        "label": label,
        "round_index": round_index,
        "stable_with_previous": stable,
    }


def test_thresholds_are_selected_on_questions_that_reach_each_stage():
    records = [
        {
            "qid": "easy",
            "closed_book": {"probability": 0.9, "label": 1},
            "retrieved": {"probability": 0.99, "label": 0},
            "nar": [nar_candidate(0.99, 0, 0)],
        },
        {
            "qid": "retrieved",
            "closed_book": {"probability": 0.8, "label": 0},
            "retrieved": {"probability": 0.8, "label": 1},
            "nar": [nar_candidate(0.95, 0, 0)],
        },
        {
            "qid": "nar",
            "closed_book": {"probability": 0.7, "label": 0},
            "retrieved": {"probability": 0.7, "label": 0},
            "nar": [
                nar_candidate(0.8, 1, 0, stable=False),
                nar_candidate(0.7, 1, 1, stable=True),
            ],
        },
    ]

    thresholds, points = select_cascade_thresholds(
        records, target_precision=1.0, minimum=1,
        require_stable_nar_answer=True,
    )

    assert thresholds == {"closed_book": 0.9, "retrieved": 0.8, "nar": 0.7}
    assert points["closed_book"]["threshold_questions_reached"] == 3
    assert points["retrieved"]["threshold_questions_reached"] == 2
    assert points["nar"]["threshold_questions_reached"] == 1
    assert points["nar"]["accepted_by_round"] == {"1": 1}


def test_nar_threshold_counts_at_most_one_acceptance_per_question():
    records = [{
        "qid": "q1",
        "nar": [
            nar_candidate(0.9, 1, 0),
            nar_candidate(0.8, 0, 1),
        ],
    }]

    threshold, point = choose_nar_threshold(
        records, target_precision=1.0, minimum=1, require_stable_answer=True
    )

    assert threshold == 0.9
    assert point["accepted"] == 1
    assert point["precision"] == 1.0
    assert point["accepted_by_round"] == {"0": 1}


def test_later_stages_are_disabled_when_no_questions_reach_them():
    records = [{
        "qid": "q1",
        "closed_book": {"probability": 0.9, "label": 1},
        "retrieved": {"probability": 0.8, "label": 1},
        "nar": [nar_candidate(0.7, 1, 0)],
    }]

    thresholds, points = select_cascade_thresholds(
        records, target_precision=1.0, minimum=1,
        require_stable_nar_answer=True,
    )

    assert thresholds["closed_book"] == 0.9
    assert thresholds["retrieved"] > 1.0
    assert thresholds["nar"] > 1.0
    assert points["retrieved"]["warning"] == "No candidates reached this stage"
    assert points["nar"]["warning"] == "No candidates reached this stage"


def test_ece_uses_bin_weighted_confidence_gaps():
    result = reliability([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], bins=2)

    assert result["examples"] == 4
    assert abs(result["ece"] - 0.15) < 1e-12


def test_ece_ignores_empty_bins():
    result = reliability([0.91, 0.92], [1, 1], bins=10)

    assert result["examples"] == 2
    assert sum(item["count"] == 0 for item in result["bins"]) == 9
    assert abs(result["ece"] - 0.085) < 1e-12


def test_precision_coverage_diagnostics_report_requested_operating_points():
    curve = threshold_curve(
        probabilities=[0.9, 0.8, 0.7, 0.6],
        labels=[1, 1, 0, 1],
        stage_questions=4,
        all_questions=8,
    )
    report = summarize_curve(curve, minimum_counts=[2, 4], precision_targets=[0.75, 1.0])

    assert report["maximum_precision_by_minimum_accepted"]["2"]["precision"] == 1.0
    assert report["maximum_precision_by_minimum_accepted"]["4"]["precision"] == 0.75
    at_75 = report["maximum_coverage_by_precision_target"]["0.75"]
    assert at_75["accepted"] == 4
    assert at_75["coverage_of_stage_input"] == 1.0
    assert at_75["coverage_of_all_dev_queries"] == 0.5
    assert len(report["precision_coverage_curve"]) == 4


def test_nar_curve_counts_one_stable_acceptance_per_question():
    records = [
        {
            "nar": [
                nar_candidate(0.9, 0, 0, stable=False),
                nar_candidate(0.8, 1, 1, stable=True),
            ]
        },
        {"nar": [nar_candidate(0.7, 1, 0, stable=True)]},
    ]

    curve = nar_threshold_curve(records, require_stable_answer=True, all_questions=4)

    assert curve[0]["threshold"] == 0.9
    assert curve[0]["accepted"] == 0
    assert curve[0]["precision"] is None
    assert curve[1]["threshold"] == 0.8
    assert curve[1]["accepted"] == 1
    assert curve[1]["precision"] == 1.0
    assert curve[-1]["accepted"] == 2
    assert curve[-1]["coverage_of_all_dev_queries"] == 0.5
