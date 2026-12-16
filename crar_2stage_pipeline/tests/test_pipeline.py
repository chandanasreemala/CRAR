from dataclasses import replace
from types import SimpleNamespace

import pytest

from adaptive_retrieval.pipeline import (
    CalibratedAdaptiveRetrievalPipeline,
    relevance_probability,
)
from adaptive_retrieval.schemas import GeneratedAnswer, RankedDocument


class Generator:
    def __init__(self, answers, clusters=None):
        self.answers = iter(answers)
        self.clusters = iter(clusters or [1] * len(answers))
        self.calls = []

    def generate(self, question, evidence):
        self.calls.append((question, list(evidence)))
        answer, clusters = next(self.answers), next(self.clusters)
        samples = [
            {"answer": f"cluster-{index}", "response": "", "token_confidence": 0.8}
            for index in range(clusters)
        ]
        return GeneratedAnswer(
            response=f"[Final Answer]: {answer}", answer=answer,
            token_confidence=0.8, consistency=1 / clusters, samples=samples,
        )


class Retriever:
    def __init__(self):
        self.searches = 0

    def search(self, question, top_k):
        self.searches += 1
        return [
            RankedDocument(str(index), f"seed {index}", splade_score=100 - index)
            for index in range(top_k)
        ]

    def document_text(self, doc_id):
        return f"neighbor {doc_id}"


class Ranker:
    def __init__(self, scores=None):
        self.scores = scores or {}
        self.evaluations = []

    def rank(self, question, documents):
        del question
        self.evaluations.append([document.doc_id for document in documents])
        return sorted(
            [replace(document, ranker_score=self.scores.get(document.doc_id, 1.0)) for document in documents],
            key=lambda document: (-document.ranker_score, document.doc_id),
        )


class Graph:
    def __init__(self, edges):
        self.edges = edges
        self.lookups = []

    def neighbors(self, doc_id, top_k):
        self.lookups.append(doc_id)
        return self.edges.get(doc_id, [])[:top_k]


class Calibrators:
    def __init__(self, confidences, thresholds=(0.9, 0.9)):
        self.confidences = iter(confidences)
        self.thresholds = dict(zip(("stage1", "stage2"), thresholds))

    def confidence(self, stage, features):
        del stage, features
        return next(self.confidences)

    def accepts(self, stage, confidence):
        return confidence >= self.thresholds[stage]


def config(batch=2, budget=4):
    return SimpleNamespace(
        splade_pool_size=10, batch_size=batch, document_budget=budget,
        neighbors_per_source=10,
    )


def test_stage1_has_no_closed_book_generation_and_stops_at_tau1():
    generator, retriever, ranker = Generator(["answer"]), Retriever(), Ranker()
    pipeline = CalibratedAdaptiveRetrievalPipeline(
        generator, retriever, ranker, Graph({}), Calibrators([0.95]), config()
    )
    result = pipeline.answer("question")

    assert retriever.searches == 1
    assert len(generator.calls) == 1
    assert generator.calls[0][1] == ["seed 0", "seed 1"]
    assert ranker.evaluations == [["0", "1"]]
    assert result["stop_reason"] == "stage1_confident"
    assert result["documents_processed"] == 2
    assert result["graph_lookups"] == 0


def test_empty_splade_result_never_falls_back_to_closed_book():
    generator = Generator(["must not be used"])
    retriever = Retriever()
    retriever.search = lambda question, top_k: []
    pipeline = CalibratedAdaptiveRetrievalPipeline(
        generator, retriever, Ranker(), Graph({}), Calibrators([0.95]), config()
    )
    with pytest.raises(RuntimeError, match="refusing a closed-book"):
        pipeline.answer("question")
    assert generator.calls == []


def test_stage2_uses_fresh_unseen_neighbors_and_respects_budget():
    graph = Graph({
        "0": [("n0", 3.0, 0), ("n1", 2.0, 1)],
        "n0": [("n2", 1.0, 0), ("n3", 0.5, 1)],
    })
    pipeline = CalibratedAdaptiveRetrievalPipeline(
        Generator(["a", "b", "c"]), Retriever(), Ranker(), graph,
        Calibrators([0.1, 0.2, 0.3]), config(batch=2, budget=5),
    )
    result = pipeline.answer("question")

    assert result["documents_processed"] == 5
    assert result["cross_encoder_evaluations"] == 5
    assert result["stopping_batch"] == 3
    assert [len(candidate["documents"]) for candidate in result["candidates"]] == [2, 2, 1]
    all_ids = [doc["doc_id"] for candidate in result["candidates"] for doc in candidate["documents"]]
    assert len(all_ids) == len(set(all_ids))
    assert result["splade_searches"] == 1


def test_budget_fallback_returns_highest_calibrated_batch():
    graph = Graph({"0": [("n0", 1.0, 0), ("n1", 0.5, 1)]})
    result = CalibratedAdaptiveRetrievalPipeline(
        Generator(["best", "worse"]), Retriever(), Ranker(), graph,
        Calibrators([0.7, 0.4]), config(),
    ).answer("question")

    assert result["answer"] == "best"
    assert result["selected_batch"] == 1
    assert result["stop_reason"] == "budget_exhausted"


def test_source_priority_is_sigmoid_score_times_confidence_over_clusters():
    document = RankedDocument("d", "text", ranker_score=2.0)
    candidate = SimpleNamespace(calibrated_confidence=0.6, cluster_count=3)
    priority = CalibratedAdaptiveRetrievalPipeline._priority(document, candidate)
    assert priority == pytest.approx(relevance_probability(2.0) * 0.6 / 3)


def test_higher_confidence_lower_cluster_source_is_expanded_first():
    graph = Graph({"high-score": [("wrong", 1.0, 0)], "high-p-over-c": [("right", 1.0, 0)]})
    pipeline = CalibratedAdaptiveRetrievalPipeline(
        Generator([]), Retriever(), Ranker(), graph, Calibrators([]),
        config(batch=1, budget=3),
    )
    high_score = RankedDocument("high-score", "a", ranker_score=3.0)
    high_p_over_c = RankedDocument("high-p-over-c", "b", ranker_score=1.0)
    weak_batch = SimpleNamespace(calibrated_confidence=0.3, cluster_count=3, batch_index=1)
    strong_batch = SimpleNamespace(calibrated_confidence=0.9, cluster_count=1, batch_index=2)

    fresh, _ = pipeline._next_batch(
        [(high_score, weak_batch), (high_p_over_c, strong_batch)], set(), set(), 1
    )

    assert graph.lookups == ["high-p-over-c"]
    assert [document.doc_id for document in fresh] == ["right"]


# --- P4: abstention-aware stopping ------------------------------------------------------

from adaptive_retrieval.config import ExperimentConfig
from adaptive_retrieval.confidence import FirstAnswerPolicy
from adaptive_retrieval.pipeline import ABSTAINED_PRIORITY_CONFIDENCE

REFUSAL = "Insufficient information"


def aware_config(batch=2, budget=6):
    cfg = config(batch=batch, budget=budget)
    cfg.abstention_aware = True
    return cfg


EDGES = {"0": [("n0", 3.0, 0), ("n1", 2.0, 1)], "1": [("n2", 1.0, 0), ("n3", 0.5, 1)]}


def test_unaware_pipeline_still_stops_on_a_confident_refusal():
    result = CalibratedAdaptiveRetrievalPipeline(
        Generator([REFUSAL]), Retriever(), Ranker(), Graph(EDGES), Calibrators([0.99]), config()
    ).answer("question")
    assert result["answer"] == REFUSAL and result["stop_reason"] == "stage1_confident"


def test_aware_pipeline_never_stops_on_or_trusts_a_confident_refusal():
    # The calibrator would give 0.99 to the refusal; awareness must override it with 0.0.
    result = CalibratedAdaptiveRetrievalPipeline(
        Generator([REFUSAL, "Wichita"]), Retriever(), Ranker(), Graph(EDGES),
        Calibrators([0.99, 0.95]), aware_config(),
    ).answer("question")
    assert result["answer"] == "Wichita" and result["stop_reason"] == "stage2_confident"
    assert result["stopping_batch"] == 2 and result["abstained_batches"] == 1
    first, second = result["candidates"]
    assert first["abstained"] and first["calibrated_confidence"] == 0.0
    assert not second["abstained"]


def test_first_answer_policy_needs_no_calibrator_and_stops_at_first_answer():
    result = CalibratedAdaptiveRetrievalPipeline(
        Generator([REFUSAL, "Insufficient information provided", "Wichita", "never reached"]),
        Retriever(), Ranker(), Graph(EDGES), FirstAnswerPolicy(), aware_config(batch=2, budget=8),
    ).answer("question")
    assert result["answer"] == "Wichita" and result["stopping_batch"] == 3
    assert result["abstained_batches"] == 2 and result["documents_processed"] == 6
    assert result["stop_reason"] == "stage2_confident"


def test_first_answer_policy_stops_after_one_batch_when_batch_one_answers():
    generator = Generator(["Wichita"])
    result = CalibratedAdaptiveRetrievalPipeline(
        generator, Retriever(), Ranker(), Graph(EDGES), FirstAnswerPolicy(), aware_config()
    ).answer("question")
    assert result["stop_reason"] == "stage1_confident" and result["documents_processed"] == 2
    assert len(generator.calls) == 1 and result["graph_lookups"] == 0


def test_every_batch_abstains_returns_batch_one_after_the_budget():
    result = CalibratedAdaptiveRetrievalPipeline(
        Generator([REFUSAL, "None", "Cannot be determined"]), Retriever(), Ranker(),
        Graph(EDGES), FirstAnswerPolicy(), aware_config(batch=2, budget=6),
    ).answer("question")
    assert result["stop_reason"] == "budget_exhausted" and result["selected_batch"] == 1
    assert result["abstained_batches"] == 3 and result["documents_processed"] == 6


def test_abstaining_source_ranks_below_answering_source_but_keeps_relevance_order():
    refusing = SimpleNamespace(calibrated_confidence=0.0, cluster_count=1, abstained=True)
    answering = SimpleNamespace(calibrated_confidence=0.5, cluster_count=1, abstained=False)
    pipeline = CalibratedAdaptiveRetrievalPipeline
    strong, weak = RankedDocument("a", "x", ranker_score=3.0), RankedDocument("b", "y", ranker_score=-1.0)
    assert pipeline._priority(strong, refusing) > pipeline._priority(weak, refusing) > 0
    assert pipeline._priority(weak, answering) > pipeline._priority(strong, refusing)
    assert pipeline._priority(strong, refusing) == pytest.approx(
        relevance_probability(3.0) * ABSTAINED_PRIORITY_CONFIDENCE)


def test_config_flags_and_validation():
    assert ExperimentConfig().abstention_aware is False and ExperimentConfig().stop_on_first_answer is False
    ExperimentConfig(abstention_aware=True, stop_on_first_answer=True).validate()
    with pytest.raises(ValueError, match="requires abstention_aware"):
        ExperimentConfig(stop_on_first_answer=True).validate()
    for name in ("wqa_first_answer", "mqa_first_answer"):
        cfg = ExperimentConfig.load(f"configs/{name}.json")
        assert cfg.abstention_aware and cfg.stop_on_first_answer
