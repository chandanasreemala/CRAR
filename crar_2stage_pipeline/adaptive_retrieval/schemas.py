from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class RankedDocument:
    doc_id: str
    text: str
    title: str = ""
    splade_score: float = 0.0
    ranker_score: float = 0.0
    combined_score: float = 0.0
    source_id: str | None = None
    edge_rank: int | None = None
    edge_score: float | None = None
    depth: int = 0

    def serializable(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GeneratedAnswer:
    response: str
    answer: str
    token_confidence: float
    consistency: float
    samples: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class BatchCandidate:
    batch_index: int
    stage: str
    generated: GeneratedAnswer
    calibrated_confidence: float
    confidence_features: dict[str, float]
    cluster_count: int
    documents: list[RankedDocument]
    abstained: bool = False

    def serializable(self) -> dict:
        return {
            "batch_index": self.batch_index,
            "stage": self.stage,
            "response": self.generated.response,
            "answer": self.generated.answer,
            "token_confidence": self.generated.token_confidence,
            "consistency": self.generated.consistency,
            "samples": self.generated.samples,
            "calibrated_confidence": self.calibrated_confidence,
            "model_confidence": self.calibrated_confidence,
            "confidence_features": self.confidence_features,
            "cluster_count": self.cluster_count,
            "abstained": self.abstained,
            "documents": [document.serializable() for document in self.documents],
            "evidence": [document.serializable() for document in self.documents],
        }
