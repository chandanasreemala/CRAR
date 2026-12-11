from __future__ import annotations

import math
from dataclasses import replace

from .ranker import relevance_probability
from .schemas import RankedDocument


class RankAwareNar:
    """Best-first graph expansion weighted by source, edge rank, and direct relevance."""

    def __init__(
        self,
        question: str,
        seed_documents: list[RankedDocument],
        retriever,
        graph,
        ranker,
        evidence_top_k: int,
        seed_evidence_slots: int,
        expand_sources_per_round: int,
        neighbors_per_source: int,
        direct_weight: float,
        inherited_weight: float,
        depth_penalty: float,
    ):
        self.question = question
        self.seed_ids = [document.doc_id for document in seed_documents]
        self.documents = {document.doc_id: document for document in seed_documents}
        self.retriever = retriever
        self.graph = graph
        self.ranker = ranker
        self.evidence_top_k = evidence_top_k
        self.seed_evidence_slots = seed_evidence_slots
        self.expand_sources_per_round = expand_sources_per_round
        self.neighbors_per_source = neighbors_per_source
        total = direct_weight + inherited_weight
        self.direct_weight = direct_weight / total
        self.inherited_weight = inherited_weight / total
        self.depth_penalty = depth_penalty
        self.expanded: set[str] = set()

    def evidence(self) -> list[RankedDocument]:
        seeds = sorted(
            (self.documents[doc_id] for doc_id in self.seed_ids),
            key=lambda document: (-document.combined_score, document.doc_id),
        )[: self.seed_evidence_slots]
        selected_ids = {document.doc_id for document in seeds}
        neighbors = sorted(
            (
                document for document in self.documents.values()
                if document.doc_id not in selected_ids and document.doc_id not in self.seed_ids
            ),
            key=lambda document: (-document.combined_score, document.depth, document.doc_id),
        )[: self.evidence_top_k - len(seeds)]
        selected_ids.update(document.doc_id for document in neighbors)
        backfill = sorted(
            (
                self.documents[doc_id] for doc_id in self.seed_ids
                if doc_id not in selected_ids
            ),
            key=lambda document: (-document.combined_score, document.doc_id),
        )[: self.evidence_top_k - len(seeds) - len(neighbors)]
        return seeds + neighbors + backfill

    def expand(self) -> dict:
        sources = sorted(
            (document for document in self.documents.values() if document.doc_id not in self.expanded),
            key=lambda document: (-document.combined_score, document.depth, document.doc_id),
        )[: self.expand_sources_per_round]
        neighbor_sources: dict[str, list[tuple[RankedDocument, float, int, float]]] = {}
        for source in sources:
            self.expanded.add(source.doc_id)
            source_neighbors = self.graph.neighbors(source.doc_id, self.neighbors_per_source)
            edge_scores = [score for _, score, _ in source_neighbors]
            minimum = min(edge_scores, default=0.0)
            maximum = max(edge_scores, default=0.0)
            for neighbor_id, edge_score, edge_rank in source_neighbors:
                if neighbor_id in self.documents:
                    continue
                normalized_edge = (
                    (edge_score - minimum) / (maximum - minimum)
                    if maximum > minimum else 1.0
                )
                edge_quality = 0.5 * normalized_edge + 0.5 / math.log2(edge_rank + 2)
                neighbor_sources.setdefault(neighbor_id, []).append(
                    (source, edge_score, edge_rank, edge_quality)
                )
        candidates = [
            RankedDocument(
                doc_id=doc_id,
                text=self.retriever.document_text(doc_id),
                depth=min(source.depth + 1 for source, _, _, _ in origins),
            )
            for doc_id, origins in neighbor_sources.items()
        ]
        directly_ranked = self.ranker.rank(self.question, candidates)
        added = []
        for document in directly_ranked:
            origins = neighbor_sources[document.doc_id]
            source, edge_score, edge_rank, edge_quality = max(
                origins,
                key=lambda item: relevance_probability(item[0].ranker_score) * item[3],
            )
            inherited = relevance_probability(source.ranker_score) * edge_quality
            combined = (
                self.direct_weight * relevance_probability(document.ranker_score)
                + self.inherited_weight * inherited
                - self.depth_penalty * document.depth
            )
            updated = replace(
                document,
                combined_score=combined,
                source_id=source.doc_id,
                edge_rank=edge_rank,
                edge_score=edge_score,
            )
            self.documents[updated.doc_id] = updated
            added.append(updated)
        return {
            "expanded_sources": [document.serializable() for document in sources],
            "added_neighbors": [document.serializable() for document in added],
        }
