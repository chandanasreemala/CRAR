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


def test_abstention_detector_short_refusals_only():
    for refusal in ["Insufficient information", "answer", "None", "Cannot be determined from given information",
                    "There is insufficient information to answer question", "NoAnswer", ""]:
        assert R.is_abstention(refusal), refusal
    for real in ["Wichita", "yes", "Paris, France", "Unknown Pleasures", "Michael Nardone"]:
        assert not R.is_abstention(real), real
    long_hedge = ("Attila Marosi was not mentioned in any of the provided evidence while Michael Nardone "
                  "was born in 1337 so we cannot say who was born first")
    assert not R.is_abstention(long_hedge)  # long sentences are left alone on purpose


def abst_row():
    # batch 1 abstains with sky-high confidence; batch 2 answers correctly; batch 3 answers wrongly.
    return R.annotate(row(
        cand(1, "Insufficient information", tc=1.0, cons=1.0),
        cand(2, "Wichita", tc=0.8, cons=1 / 3, start=10),
        cand(3, "Dallas", tc=0.9, cons=1.0, start=20),
    ))


def test_abstaining_batch_is_never_selected_or_a_stop():
    cands = abst_row()
    assert cands[0]["abstained"] and not cands[1]["abstained"]
    assert R.select_max(cands, R.raw_scorer)["answer"] == "Insufficient information"  # the old failure
    assert R.aware(lambda c: R.select_max(c, R.raw_scorer))(cands)["answer"] == "Dallas"
    assert R.aware(R.select_first)(cands)["answer"] == "Wichita"
    cand_chosen, docs, reason = R.replay_stopping(cands, R.raw_scorer, 0.2, R.aware(R.select_first),
                                                  skip_abstentions=True)
    assert cand_chosen["answer"] == "Wichita" and docs == 4 and reason.startswith("confident")
    # without skipping, the confident refusal stops the search
    assert R.replay_stopping(cands, R.raw_scorer, 0.2, R.select_first)[0]["answer"] == "Insufficient information"


def test_all_abstain_falls_back_to_all_batches():
    cands = R.annotate(row(cand(1, "None"), cand(2, "Insufficient information", start=10)))
    assert R.usable(cands) == cands and R.aware(R.select_first)(cands)["batch_index"] == 1


def test_audit_can_exclude_abstentions_and_batch1_scope_uses_batch_index():
    rows = [abst_row() for _ in range(5)]
    audit = R.audit_features(rows, exclude_abstentions=True)
    assert audit["token_confidence"]["pooled_batch1"] is None  # batch 1 abstained everywhere, none left
    assert audit["token_confidence"]["pooled_later"] is not None


def test_fixed_budget_and_bootstrap_and_stats():
    rows = [abst_row() for _ in range(10)]
    point = R.evaluate_fixed_budget(rows, 2, R.aware(R.select_first))
    assert point["mean_docs"] == 4 and point["cover_em"] == 1.0
    assert R.evaluate_fixed_budget(rows, 1, R.select_first)["cover_em"] == 0.0
    stats = R.abstention_stats(rows)
    assert stats["abstained"] == 10 and stats["abstained_correct"] == 0 and stats["batch1_abstained_rate"] == 1.0
    diff = R.paired_bootstrap([0] * 10, [1] * 10)
    assert diff["diff"] == 1.0 and diff["lo"] == 1.0 and diff["hi"] == 1.0


def test_exact_evidence_support_variant_keeps_feature_name():
    c = cand(1, "Wichita")  # documents contain "wichita kansas"
    assert R.batch_features(c, support="exact")["evidence_support"] == 1.0
    assert R.batch_features(cand(1, "Dallas"), support="exact")["evidence_support"] == 0.0
    assert R.batch_features(cand(1, "yes"), support="exact")["evidence_support"] == 0.5
    assert list(R.batch_features(c, "soft", "exact")) == R.FEATURES


def test_stop_on_agreement():
    ann = R.annotate(row(cand(1, "Insufficient information"), cand(2, "Wichita", start=10),
                         cand(3, "Dallas", start=20), cand(4, "Wichita, Kansas", start=30)))
    chosen, docs, reason = R.stop_on_agreement(ann)
    assert reason == "agreement" and chosen["answer"] == "Wichita" and docs == 8
    ann = R.annotate(row(cand(1, "Wichita"), cand(2, "Dallas", start=10)))
    chosen, docs, reason = R.stop_on_agreement(ann)
    assert reason == "no_agreement" and chosen["answer"] == "Wichita" and docs == 4


def test_within_question_auc_and_bootstrap_ci_use_answering_batches_only():
    ann = R.annotate(row(cand(1, "Insufficient information", tc=1.0), cand(2, "Wichita", tc=0.9, start=10),
                         cand(3, "Dallas", tc=0.3, start=20)))
    assert R.within_question_aucs([ann], "token_confidence") == [1.0]  # refusal excluded
    mean, lo, hi = R.bootstrap_mean_ci([1.0, 1.0, 1.0])
    assert mean == lo == hi == 1.0
