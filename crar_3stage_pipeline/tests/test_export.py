from export_sunar import sunar_row


def test_export_has_sunar_schema_plus_confidence():
    exported = sunar_row(
        {
            "question": "Q?",
            "selected_evidence": [{"text": "evidence"}],
            "answer": "A",
            "response": "[Final Answer]: A",
            "reasoning_path": "trace",
            "gold_answers": ["A"],
            "model_confidence": 0.91,
        }
    )
    assert list(exported) == [
        "query", "evidences", "meta_reasoner_answer",
        "sequential_reasoner_answer", "sequential_reasoner_path",
        "correct_answer", "model_confidence", "variant", "crar_answer",
        "mer_response", "selected_stage", "stop_reason",
    ]
