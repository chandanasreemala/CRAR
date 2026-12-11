from dataclasses import replace
from types import SimpleNamespace

from crar.pipeline import CalibratedRankAwarePipeline
from crar.schemas import GeneratedAnswer, RankedDocument


class Generator:
    def __init__(self, answers):
        self.answers = iter(answers)

    def generate(self, question, evidence=None):
        del question, evidence
        answer = next(self.answers)
        return GeneratedAnswer(
            response=f"[Final Answer]: {answer}", answer=answer,
            token_confidence=0.8, consistency=1.0, samples=[],
        )


class Retriever:
    def search(self, question, top_k):
        del question
        return [RankedDocument(str(i), f"document {i}", splade_score=1.0) for i in range(top_k)]

    def document_text(self, doc_id):
        return f"neighbor {doc_id}"


class Ranker:
    def rank(self, question, documents):
        del question
        return [
            replace(document, ranker_score=2.0 - i / 100, combined_score=0.8 - i / 1000)
            for i, document in enumerate(documents)
        ]


class Graph:
    def neighbors(self, doc_id, top_k):
        return [(f"n-{doc_id}-{i}", 10.0 - i, i) for i in range(top_k)]


class Calibrators:
    def __init__(self, accepted):
        self.accepted = accepted

    def confidence(self, stage, features):
        del features
        return {"closed_book": 0.2, "retrieved": 0.95, "nar": 0.96}[stage]

    def accepts(self, stage, confidence):
        del confidence
        return stage == self.accepted


CONFIG = SimpleNamespace(
    candidate_pool_size=10, evidence_top_k=4, seed_evidence_slots=2,
    nar_rounds=2, expand_sources_per_round=2, neighbors_per_source=2,
    direct_score_weight=0.6, inherited_score_weight=0.4,
    depth_penalty=0.02, require_stable_nar_answer=True,
)


def test_pipeline_retrieves_only_after_low_closed_book_confidence():
    pipeline = CalibratedRankAwarePipeline(
        Generator(["wrong", "correct"]), Retriever(), Ranker(), Graph(),
        Calibrators("retrieved"), CONFIG,
    )
    result = pipeline.answer("question")
    assert result["answer"] == "correct"
    assert result["selected_stage"] == "retrieved"
    assert len(result["selected_evidence"]) == 4


def test_pipeline_exits_closed_book_without_retrieval():
    class FailingRetriever:
        def search(self, question, top_k):
            raise AssertionError("retrieval should not run")

    pipeline = CalibratedRankAwarePipeline(
        Generator(["known"]), FailingRetriever(), Ranker(), Graph(),
        Calibrators("closed_book"), CONFIG,
    )
    result = pipeline.answer("question")
    assert result["answer"] == "known"
    assert result["stop_reason"] == "closed_book_confident"


def test_searchain_crar_mer_returns_mer_answer_and_keeps_crar_answer():
    class Searchain:
        def run(self, question):
            assert question == "question"
            return {
                "path": "[Query 1]: subquestion\n[Answer 1]: intermediate",
                "steps": [],
                "planner_outputs": [],
                "provisional_answer": "",
                "evidence": [RankedDocument("s1", "search evidence")],
            }

    class Mer:
        def run(self, **values):
            assert values["searchain_path"]
            assert any(document.doc_id == "s1" for document in values["evidence"])
            return {
                "response": "Reasoning\n[Final Answer]: corrected",
                "answer": "corrected",
            }

    pipeline = CalibratedRankAwarePipeline(
        Generator(["initial"]), Retriever(), Ranker(), Graph(),
        Calibrators("closed_book"), CONFIG, mer=Mer(), searchain=Searchain(),
    )
    result = pipeline.answer("question", variant="searchain-crar-mer")
    assert result["answer"] == "corrected"
    assert result["crar_answer"] == "initial"
    assert result["variant"] == "searchain-crar-mer"
    assert result["mer_response"].endswith("[Final Answer]: corrected")
