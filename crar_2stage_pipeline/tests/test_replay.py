import json
import random

from adaptive_retrieval import replay as R


def doc(i, score):
    return {"doc_id": f"d{i}", "text": f"text {i} wichita kansas", "ranker_score": score}


def cand(batch, answer, tc=0.8, cons=1.0, scores=(2.0, -1.0), samples=None, start=0):
    return {
        "batch_index": batch, "stage": "stage1" if batch == 1 else "stage2",
        "answer": answer, "token_confidence": tc, "consistency": cons,
        "samples": samples or [{"answer": answer, "token_confidence": tc}] * 3,
        "documents": [doc(start + k, s) for k, s in enumerate(scores)],
    }


def row(*cands, gold=("Wichita",)):
    return {"gold_answers": list(gold), "candidates": list(cands)}


def test_same_answer_containment_and_yes_no():
    assert R.same_answer("Wichita", "Wichita, Kansas")
    assert R.same_answer("the French", "french")
    assert not R.same_answer("yes", "no")
    assert not R.same_answer("Paris", "London")
    assert not R.same_answer("", "x")


def test_feature_names_are_the_original_four():
    f = R.batch_features(cand(1, "Wichita"))
    assert list(f) == ["token_confidence", "answer_consistency", "evidence_support", "max_ranker_relevance"]
    assert R.FEATURES == list(f)


def test_original_variant_reproduces_stored_values():
    f = R.batch_features(cand(1, "Wichita", tc=0.7, cons=2 / 3, scores=(3.0, -5.0)))
    assert f["token_confidence"] == 0.7 and f["answer_consistency"] == 2 / 3
    assert f["evidence_support"] == 1.0 and 0.95 < f["max_ranker_relevance"] < 1.0


def test_soft_variant_only_changes_answer_consistency():
    samples = [{"answer": a, "token_confidence": 0.9} for a in ["Wichita", "Wichita, Kansas", "Dallas"]]
    c = cand(1, "Wichita", samples=samples, cons=1 / 3)
    hard, soft = R.batch_features(c), R.batch_features(c, "soft")
    assert hard["answer_consistency"] == 1 / 3 and soft["answer_consistency"] == 2 / 3
    assert {k: v for k, v in hard.items() if k != "answer_consistency"} == \
           {k: v for k, v in soft.items() if k != "answer_consistency"}


def test_annotate_counts_cumulative_documents():
    ann = R.annotate(row(cand(1, "Wichita"), cand(2, "Dallas", start=10), cand(3, "Wichita", start=20)))
    assert [a["docs"] for a in ann] == [2, 4, 6]


def test_auroc():
    assert R.auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert R.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert R.auroc([0.1, 0.2], [1, 1]) is None


def make_rows():
    rows = []
    for q in range(30):
        wrong_first = q % 3 == 0
        rows.append(R.annotate(row(
            cand(1, "Dallas" if wrong_first else "Wichita", tc=0.6 if wrong_first else 0.9),
            cand(2, "Wichita", tc=0.7, start=10),
            cand(3, "Dallas", tc=0.95, cons=1.0, start=20),
        )))
    return rows


def test_policies_and_stopping_cost_accounting():
    rows = make_rows()
    assert R.evaluate_selection(rows, R.select_first)["cover_em"] == 20 / 30
    assert R.oracle(rows) == 1.0
    # A late, overconfident wrong batch hurts raw max-selection; the incumbent rule avoids it.
    assert R.evaluate_selection(rows, lambda c: R.select_max(c, R.raw_scorer))["cover_em"] < 20 / 30
    assert R.evaluate_selection(rows, lambda c: R.select_incumbent(c, R.raw_scorer, 0.5))["cover_em"] == 20 / 30
    point = R.evaluate_stopping(rows, R.raw_scorer, 0.85, R.select_first)
    # Correct-first questions stop at batch 1 (2 docs); wrong-first ones are only
    # "confident" at the overconfident wrong batch 3 (6 docs).
    assert abs(point["mean_docs"] - (20 * 2 + 10 * 6) / 30) < 1e-9
    assert point["early_stop_rate"] == 1.0 and abs(point["early_precision"] - 20 / 30) < 1e-9
    none = R.evaluate_stopping(rows, R.raw_scorer, 0.99, R.select_first)
    assert none["early_stop_rate"] == 0.0 and none["early_precision"] is None and none["mean_docs"] == 6


def test_vote_prefers_repeated_answer():
    c = R.annotate(row(cand(1, "Wichita", tc=0.5), cand(2, "Dallas", tc=0.9, start=10),
                       cand(3, "Wichita, Kansas", tc=0.5, start=20)))
    assert R.select_vote(c, R.raw_scorer)["answer"].startswith("Wichita")


def test_audit_runs_and_reads_jsonl(tmp_path):
    rows = make_rows()
    audit = R.audit_features(rows)
    assert set(audit) == set(R.FEATURES)
    assert audit["token_confidence"]["pooled_all"] is not None
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(row(cand(1, "Wichita"))) + "\n")
    assert len(R.read_jsonl(path)) == 1
