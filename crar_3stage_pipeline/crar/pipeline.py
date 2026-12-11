from __future__ import annotations

from .metrics import evidence_support, normalize
from .nar import RankAwareNar
from .ranker import relevance_probability
from .schemas import CandidateAnswer


class CalibratedRankAwarePipeline:
    def __init__(
        self, generator, retriever, ranker, graph, calibrators, config,
        mer=None, searchain=None,
    ):
        self.generator = generator
        self.retriever = retriever
        self.ranker = ranker
        self.graph = graph
        self.calibrators = calibrators
        self.config = config
        self.mer = mer
        self.searchain = searchain

    def _candidate(self, stage: str, round_index, generated, evidence) -> CandidateAnswer:
        features = {
            "token_confidence": generated.token_confidence,
            "answer_consistency": generated.consistency,
            "evidence_support": evidence_support(
                generated.answer, [document.text for document in evidence]
            ) if evidence else 0.0,
            "max_ranker_relevance": max(
                (relevance_probability(document.ranker_score) for document in evidence),
                default=0.0,
            ),
        }
        confidence = self.calibrators.confidence(stage, features)
        return CandidateAnswer(
            stage=stage,
            round_index=round_index,
            generated=generated,
            model_confidence=confidence,
            confidence_features=features,
            evidence=evidence,
        )

    def answer(
        self, question: str, force_all_stages: bool = False,
        variant: str = "plain-crar",
    ) -> dict:
        if variant not in {"plain-crar", "crar-mer", "searchain-crar-mer"}:
            raise ValueError(f"Unknown CRAR variant: {variant}")
        if variant != "plain-crar" and self.mer is None:
            raise ValueError(f"{variant} requires a meta-evidence reasoner")
        if variant == "searchain-crar-mer" and self.searchain is None:
            raise ValueError("searchain-crar-mer requires a Searchain reasoner")

        candidates = []
        nar_traces = []
        searchain_trace = (
            self.searchain.run(question) if variant == "searchain-crar-mer" else None
        )

        closed = self._candidate(
            "closed_book", None, self.generator.generate(question), []
        )
        candidates.append(closed)
        if not force_all_stages and self.calibrators.accepts("closed_book", closed.model_confidence):
            result = self._result(
                closed, candidates, [], nar_traces, "closed_book_confident"
            )
            return self._finalize(question, result, variant, searchain_trace)

        splade = self.retriever.search(question, self.config.candidate_pool_size)
        combined = {document.doc_id: document for document in splade}
        if searchain_trace:
            for document in searchain_trace["evidence"]:
                combined.setdefault(document.doc_id, document)
        ranked = self.ranker.rank(question, list(combined.values()))
        initial_evidence = ranked[: self.config.evidence_top_k]
        retrieved = self._candidate(
            "retrieved", None,
            self.generator.generate(question, [document.text for document in initial_evidence]),
            initial_evidence,
        )
        candidates.append(retrieved)
        if not force_all_stages and self.calibrators.accepts("retrieved", retrieved.model_confidence):
            result = self._result(
                retrieved, candidates, ranked, nar_traces, "retrieved_confident"
            )
            return self._finalize(question, result, variant, searchain_trace)

        explorer = RankAwareNar(
            question=question,
            seed_documents=ranked,
            retriever=self.retriever,
            graph=self.graph,
            ranker=self.ranker,
            evidence_top_k=self.config.evidence_top_k,
            seed_evidence_slots=self.config.seed_evidence_slots,
            expand_sources_per_round=self.config.expand_sources_per_round,
            neighbors_per_source=self.config.neighbors_per_source,
            direct_weight=self.config.direct_score_weight,
            inherited_weight=self.config.inherited_score_weight,
            depth_penalty=self.config.depth_penalty,
        )
        previous_answer = retrieved.generated.answer
        for round_index in range(self.config.nar_rounds):
            trace = explorer.expand()
            evidence = explorer.evidence()
            generated = self.generator.generate(
                question, [document.text for document in evidence]
            )
            candidate = self._candidate("nar", round_index, generated, evidence)
            stable = normalize(candidate.generated.answer) == normalize(previous_answer)
            trace.update(
                round_index=round_index,
                selected_evidence=[document.serializable() for document in evidence],
                answer=candidate.generated.answer,
                model_confidence=candidate.model_confidence,
                stable_with_previous=stable,
            )
            nar_traces.append(trace)
            candidates.append(candidate)
            if (
                not force_all_stages
                and self.calibrators.accepts("nar", candidate.model_confidence)
                and (stable or not self.config.require_stable_nar_answer)
            ):
                result = self._result(
                    candidate, candidates, ranked, nar_traces, "nar_confident"
                )
                return self._finalize(question, result, variant, searchain_trace)
            previous_answer = candidate.generated.answer

        grounded = [candidate for candidate in candidates if candidate.stage != "closed_book"]
        selected = max(grounded, key=lambda candidate: candidate.model_confidence)
        result = self._result(
            selected, candidates, ranked, nar_traces, "budget_exhausted"
        )
        return self._finalize(question, result, variant, searchain_trace)

    def _finalize(self, question: str, result: dict, variant: str, searchain_trace) -> dict:
        result["variant"] = variant
        result["crar_answer"] = result["answer"]
        result["mer_response"] = None
        result["searchain_trace"] = None
        result["searchain_evidence"] = []
        searchain_path = ""
        mer_evidence = list(result["selected_evidence"])
        if searchain_trace:
            searchain_path = searchain_trace["path"]
            result["searchain_trace"] = {
                key: value for key, value in searchain_trace.items() if key != "evidence"
            }
            result["searchain_evidence"] = [
                document.serializable() for document in searchain_trace["evidence"]
            ]
            known_ids = {document["doc_id"] for document in mer_evidence}
            mer_evidence.extend(
                document.serializable()
                for document in searchain_trace["evidence"]
                if document.doc_id not in known_ids
            )
        if searchain_path:
            result["reasoning_path"] = (
                f"[Searchain]\n{searchain_path}\n\n[CRAR]\n"
                f"{result['reasoning_path']}"
            )
        if variant != "plain-crar":
            from .schemas import RankedDocument

            evidence_objects = [RankedDocument(**document) for document in mer_evidence]
            mer_result = self.mer.run(
                question=question,
                evidence=evidence_objects,
                crar_reasoning_path=result["reasoning_path"],
                crar_response=result["response"],
                searchain_path=searchain_path,
            )
            result["answer"] = mer_result["answer"]
            result["mer_response"] = mer_result["response"]
            result["reasoning_path"] += f"\n\n[MER]\n{mer_result['response']}"
            result["selected_evidence"] = mer_evidence
        return result

    @staticmethod
    def _result(selected, candidates, initial_ranked, nar_traces, stop_reason) -> dict:
        path_lines = [
            f"Stage={candidate.stage} round={candidate.round_index} "
            f"answer={candidate.generated.answer!r} confidence={candidate.model_confidence:.8f}"
            for candidate in candidates
        ]
        return {
            "answer": selected.generated.answer,
            "response": selected.generated.response,
            "model_confidence": selected.model_confidence,
            "selected_stage": selected.stage,
            "selected_round": selected.round_index,
            "stop_reason": stop_reason,
            "selected_evidence": [document.serializable() for document in selected.evidence],
            "initial_ranked": [document.serializable() for document in initial_ranked],
            "candidates": [candidate.serializable() for candidate in candidates],
            "nar_traces": nar_traces,
            "reasoning_path": "\n".join(path_lines),
        }
