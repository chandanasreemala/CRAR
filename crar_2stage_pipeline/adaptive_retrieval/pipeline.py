from __future__ import annotations

import math
from dataclasses import replace

from .abstention import is_abstention
from .metrics import evidence_support, normalize
from .schemas import BatchCandidate


# An abstaining batch keeps a tiny confidence in the *expansion priority* so that the order of its
# documents still follows relevance, but any batch that answered always outranks it.
ABSTAINED_PRIORITY_CONFIDENCE = 1e-3


def relevance_probability(score: float) -> float:
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exponential = math.exp(score)
    return exponential / (1.0 + exponential)


class CalibratedAdaptiveRetrievalPipeline:
    """Fresh-batch adaptive retrieval with confidence-weighted graph expansion."""

    def __init__(self, generator, retriever, ranker, graph, calibrators, config):
        self.generator = generator
        self.retriever = retriever
        self.ranker = ranker
        self.graph = graph
        self.calibrators = calibrators
        self.config = config

    @staticmethod
    def _cluster_count(generated) -> int:
        answers = {
            normalize(sample.get("answer", ""))
            for sample in generated.samples
        }
        answers.discard("")
        if not answers and normalize(generated.answer):
            answers.add(normalize(generated.answer))
        return max(1, len(answers))

    def _candidate(self, batch_index: int, documents) -> BatchCandidate:
        stage = "stage1" if batch_index == 1 else "stage2"
        generated = self.generator.generate(
            self._question, [document.text for document in documents]
        )
        features = {
            "token_confidence": float(generated.token_confidence),
            "answer_consistency": float(generated.consistency),
            "evidence_support": evidence_support(
                generated.answer, [document.text for document in documents]
            ),
            "max_ranker_relevance": max(
                (relevance_probability(document.ranker_score) for document in documents),
                default=0.0,
            ),
        }
        abstained = bool(getattr(self.config, "abstention_aware", False)) and is_abstention(generated.answer)
        # A refusal is not a confident answer, however high its token probability.
        confidence = 0.0 if abstained else self.calibrators.confidence(stage, features)
        return BatchCandidate(
            batch_index=batch_index,
            stage=stage,
            generated=generated,
            calibrated_confidence=confidence,
            confidence_features=features,
            cluster_count=self._cluster_count(generated),
            documents=list(documents),
            abstained=abstained,
        )

    def _accepts(self, candidate: BatchCandidate) -> bool:
        return not candidate.abstained and self.calibrators.accepts(
            candidate.stage, candidate.calibrated_confidence
        )

    @staticmethod
    def _priority(document, candidate: BatchCandidate) -> float:
        confidence = candidate.calibrated_confidence
        if getattr(candidate, "abstained", False):
            confidence = ABSTAINED_PRIORITY_CONFIDENCE
        return relevance_probability(document.ranker_score) * confidence / candidate.cluster_count

    def _next_batch(self, source_records, processed_ids, expanded_ids, remaining):
        ordered_sources = sorted(
            (
                (self._priority(document, candidate), document, candidate)
                for document, candidate in source_records
                if document.doc_id not in expanded_ids
            ),
            key=lambda item: (-item[0], item[1].doc_id),
        )
        pending = {}
        lookups = []
        for priority, source, source_candidate in ordered_sources:
            expanded_ids.add(source.doc_id)
            neighbors = self.graph.neighbors(
                source.doc_id, self.config.neighbors_per_source
            )
            lookups.append({
                "source_id": source.doc_id,
                "source_batch": source_candidate.batch_index,
                "source_priority": priority,
                "neighbors_returned": len(neighbors),
            })
            for neighbor_id, edge_score, edge_rank in neighbors:
                if neighbor_id in processed_ids or neighbor_id in pending:
                    continue
                try:
                    text = self.retriever.document_text(neighbor_id)
                except (KeyError, IndexError):
                    continue
                pending[neighbor_id] = replace(
                    source,
                    doc_id=neighbor_id,
                    text=text,
                    title="",
                    splade_score=0.0,
                    ranker_score=0.0,
                    combined_score=0.0,
                    source_id=source.doc_id,
                    edge_rank=edge_rank,
                    edge_score=edge_score,
                    depth=source.depth + 1,
                )
                if len(pending) >= remaining:
                    return list(pending.values()), lookups
        return list(pending.values()), lookups

    def answer(self, question: str, force_all_batches: bool = False) -> dict:
        self._question = question
        splade = self.retriever.search(question, self.config.splade_pool_size)
        initial = splade[: min(self.config.batch_size, self.config.document_budget)]
        if not initial:
            raise RuntimeError("SPLADE returned no documents; refusing a closed-book generation")
        ranked = self.ranker.rank(question, initial)
        if not ranked:
            raise RuntimeError("The cross-encoder returned an empty first batch")
        candidates = [self._candidate(1, ranked)]
        processed_ids = {document.doc_id for document in ranked}
        source_records = [(document, candidates[0]) for document in ranked]
        expanded_ids: set[str] = set()
        graph_trace = []
        cross_encoder_evaluations = len(ranked)

        if not force_all_batches and self._accepts(candidates[0]):
            return self._result(
                candidates[0], candidates, graph_trace, len(processed_ids),
                cross_encoder_evaluations, "stage1_confident",
            )

        stop_reason = "budget_exhausted"
        while len(processed_ids) < self.config.document_budget:
            remaining = min(
                self.config.batch_size,
                self.config.document_budget - len(processed_ids),
            )
            if getattr(self.config, "expansion", "graph") == "splade_next":
                fresh = [d for d in splade if d.doc_id not in processed_ids][:remaining]
                lookups = []
            else:
                fresh, lookups = self._next_batch(
                    source_records, processed_ids, expanded_ids, remaining
                )
            graph_trace.extend(lookups)
            if not fresh:
                stop_reason = "graph_exhausted" if getattr(self.config, "expansion", "graph") == "graph" else "pool_exhausted"
                break
            ranked = self.ranker.rank(question, fresh)
            cross_encoder_evaluations += len(ranked)
            processed_ids.update(document.doc_id for document in ranked)
            candidate = self._candidate(len(candidates) + 1, ranked)
            candidates.append(candidate)
            source_records.extend((document, candidate) for document in ranked)
            if not force_all_batches and self._accepts(candidate):
                return self._result(
                    candidate, candidates, graph_trace, len(processed_ids),
                    cross_encoder_evaluations, "stage2_confident",
                )

        selected = max(
            candidates,
            key=lambda item: (item.calibrated_confidence, -item.batch_index),
        )
        return self._result(
            selected, candidates, graph_trace, len(processed_ids),
            cross_encoder_evaluations, stop_reason,
        )

    @staticmethod
    def _result(selected, candidates, graph_trace, documents_processed,
                cross_encoder_evaluations, stop_reason) -> dict:
        generation_calls = len(candidates)
        generations = sum(max(1, len(item.generated.samples)) for item in candidates)
        return {
            "abstained_batches": sum(item.abstained for item in candidates),
            "answer": selected.generated.answer,
            "response": selected.generated.response,
            "model_confidence": selected.calibrated_confidence,
            "selected_stage": selected.stage,
            "selected_batch": selected.batch_index,
            "stopping_batch": candidates[-1].batch_index,
            "stop_reason": stop_reason,
            "selected_evidence": [doc.serializable() for doc in selected.documents],
            "candidates": [candidate.serializable() for candidate in candidates],
            "graph_trace": graph_trace,
            "documents_processed": documents_processed,
            "cross_encoder_evaluations": cross_encoder_evaluations,
            "graph_lookups": len(graph_trace),
            "generation_calls": generation_calls,
            "generations": generations,
            "splade_searches": 1,
            "reasoning_path": "\n".join(
                f"batch={item.batch_index} stage={item.stage} "
                f"answer={item.generated.answer!r} "
                f"confidence={item.calibrated_confidence:.8f} "
                f"clusters={item.cluster_count}"
                for item in candidates
            ),
        }
