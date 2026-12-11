from crar.metrics import cover_em_f1, evidence_support, extract_final_answer


def test_explicit_final_answer_extraction_does_not_follow_later_prose_marker():
    text = "Reasoning.\n[Final Answer]: New York.\nThe answer is supported."
    assert extract_final_answer(text) == "New York"


def test_metrics_and_evidence_support():
    assert cover_em_f1("The answer is New York", ["New York"])["cover_em"] == 1.0
    assert evidence_support("New York", ["New York City is populous."]) == 1.0
