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
    splade_pool_size: int = 100
    batch_size: int = 10
    document_budget: int = 100
    neighbors_per_source: int = 10
    local_files_only: bool = False
    # P4: an abstaining batch (short refusal) is a non-answer: confidence 0, never accepted.
    abstention_aware: bool = False
    # P4: stop at the first batch that answers; needs no calibrator. Requires abstention_aware.
    stop_on_first_answer: bool = False
    # P5: where later batches come from. "graph" = neighbours of processed documents (default);
    # "splade_next" = the next unused SPLADE ranks (control arm, same budget, no graph).
    expansion: str = "graph"

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open(encoding="utf-8") as stream:
            values = json.load(stream)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        sizes = {
            "ranker_batch_size": self.ranker_batch_size,
            "answer_max_tokens": self.answer_max_tokens,
            "confidence_samples": self.confidence_samples,
            "splade_pool_size": self.splade_pool_size,
            "batch_size": self.batch_size,
            "document_budget": self.document_budget,
            "neighbors_per_source": self.neighbors_per_source,
        }
        if any(value < 1 for value in sizes.values()):
            raise ValueError(f"Size settings must be positive: {sizes}")
        if self.batch_size > self.splade_pool_size:
            raise ValueError("batch_size cannot exceed splade_pool_size")
        if self.batch_size > self.document_budget:
            raise ValueError("batch_size cannot exceed document_budget")
        if not 0 < self.sampling_top_p <= 1 or self.sampling_temperature <= 0:
            raise ValueError("Sampling temperature and top_p are invalid")
        if self.stop_on_first_answer and not self.abstention_aware:
            raise ValueError("stop_on_first_answer requires abstention_aware")
        if self.expansion not in {"graph", "splade_next"}:
            raise ValueError("expansion must be 'graph' or 'splade_next'")
        if self.expansion == "splade_next" and self.splade_pool_size < self.document_budget:
            raise ValueError("splade_next needs splade_pool_size >= document_budget")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def as_dict(self) -> dict:
        return asdict(self)
