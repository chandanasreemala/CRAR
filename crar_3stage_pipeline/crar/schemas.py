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
class CandidateAnswer:
    stage: str
    round_index: int | None
    generated: GeneratedAnswer
    model_confidence: float
    confidence_features: dict[str, float]
    evidence: list[RankedDocument]

    def serializable(self) -> dict:
        return {
            "stage": self.stage,
            "round_index": self.round_index,
            "response": self.generated.response,
            "answer": self.generated.answer,
            "token_confidence": self.generated.token_confidence,
            "consistency": self.generated.consistency,
            "samples": self.generated.samples,
            "model_confidence": self.model_confidence,
            "confidence_features": self.confidence_features,
            "evidence": [document.serializable() for document in self.evidence],
        }
