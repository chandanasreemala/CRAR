from dataclasses import replace

from crar.nar import RankAwareNar
from crar.schemas import RankedDocument


class Retriever:
    def document_text(self, doc_id):
        return f"text {doc_id}"


class Graph:
    def neighbors(self, doc_id, top_k):
        return [(f"n-{doc_id}-{index}", 10.0 - index, index) for index in range(top_k)]


class Ranker:
    def rank(self, question, documents):
        del question
        return [replace(document, ranker_score=2.0, combined_score=0.88) for document in documents]


def test_nar_reserves_evidence_slots_for_ranked_seeds_and_neighbors():
    seeds = [
        RankedDocument(str(index), f"seed {index}", ranker_score=3.0 - index / 10,
                       combined_score=0.9 - index / 100)
        for index in range(10)
    ]
    nar = RankAwareNar(
        "question", seeds, Retriever(), Graph(), Ranker(),
        evidence_top_k=6, seed_evidence_slots=3,
        expand_sources_per_round=2, neighbors_per_source=2,
        direct_weight=0.6, inherited_weight=0.4, depth_penalty=0.02,
    )
    trace = nar.expand()
    evidence = nar.evidence()
    assert len(trace["expanded_sources"]) == 2
    assert len(evidence) == 6
    assert sum(document.doc_id in nar.seed_ids for document in evidence) == 3
    assert sum(document.doc_id not in nar.seed_ids for document in evidence) == 3
