from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "bfloat16"
    device_map: str = "auto"
    splade_device: str = "cuda"
    ranker_model: str = "nreimers/mmarco-mMiniLMv2-L12-H384-v1"
    ranker_device: str = "cuda"
    ranker_batch_size: int = 64
    seed: int = 42
    answer_max_tokens: int = 256
    confidence_samples: int = 3
    sampling_temperature: float = 0.1
    sampling_top_p: float = 0.9
    mer_max_tokens: int = 256
    searchain_max_steps: int = 4
    searchain_evidence_per_step: int = 3
    candidate_pool_size: int = 100
    evidence_top_k: int = 10
    seed_evidence_slots: int = 5
    nar_rounds: int = 5
    expand_sources_per_round: int = 10
    neighbors_per_source: int = 10
    direct_score_weight: float = 0.6
    inherited_score_weight: float = 0.4
    depth_penalty: float = 0.02
    require_stable_nar_answer: bool = True
    local_files_only: bool = False

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open(encoding="utf-8") as stream:
            values = json.load(stream)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        result = cls(**values)
        result.validate()
        return result

    def validate(self) -> None:
        positive = {
            "ranker_batch_size": self.ranker_batch_size,
            "answer_max_tokens": self.answer_max_tokens,
            "mer_max_tokens": self.mer_max_tokens,
            "confidence_samples": self.confidence_samples,
            "candidate_pool_size": self.candidate_pool_size,
            "evidence_top_k": self.evidence_top_k,
            "nar_rounds": self.nar_rounds,
            "expand_sources_per_round": self.expand_sources_per_round,
            "neighbors_per_source": self.neighbors_per_source,
            "searchain_max_steps": self.searchain_max_steps,
            "searchain_evidence_per_step": self.searchain_evidence_per_step,
        }
        if any(value < 1 for value in positive.values()):
            raise ValueError(f"Size settings must be positive: {positive}")
        if self.evidence_top_k > self.candidate_pool_size:
            raise ValueError("evidence_top_k cannot exceed candidate_pool_size")
        if not 0 <= self.seed_evidence_slots <= self.evidence_top_k:
            raise ValueError("seed_evidence_slots must be between zero and evidence_top_k")
        if self.direct_score_weight < 0 or self.inherited_score_weight < 0:
            raise ValueError("Rank-aware weights must be non-negative")
        if self.direct_score_weight + self.inherited_score_weight <= 0:
            raise ValueError("At least one rank-aware weight must be positive")
        if not 0 < self.sampling_top_p <= 1 or self.sampling_temperature <= 0:
            raise ValueError("Sampling temperature and top_p are invalid")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def as_dict(self) -> dict:
        return asdict(self)
