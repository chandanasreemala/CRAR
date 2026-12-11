from __future__ import annotations

import math
from dataclasses import replace

from .schemas import RankedDocument


def relevance_probability(score: float) -> float:
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exponential = math.exp(score)
    return exponential / (1.0 + exponential)


class SunarCrossEncoderRanker:
    def __init__(
        self,
        model_name: str,
        device: str,
        batch_size: int,
        local_files_only: bool = False,
    ):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name,
            device=device,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.batch_size = batch_size

    def rank(self, question: str, documents: list[RankedDocument]) -> list[RankedDocument]:
        if not documents:
            return []
        scores = self.model.predict(
            [(question, document.text) for document in documents],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        ranked = [
            replace(
                document,
                ranker_score=float(score),
                combined_score=relevance_probability(float(score)),
            )
            for document, score in zip(documents, scores)
        ]
        return sorted(ranked, key=lambda document: (-document.combined_score, document.doc_id))
