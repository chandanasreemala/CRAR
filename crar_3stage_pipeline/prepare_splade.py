#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from crar.retrieval import build_splade_index


HERE = Path(__file__).resolve().parent
DATA = HERE / "assets/data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build this method's SPLADE index directly from SUNAR's corpus."
    )
    parser.add_argument(
        "--corpus", type=Path, default=DATA / "wiki_musique_corpus.json"
    )
    parser.add_argument("--output", type=Path, default=HERE / "indices/splade")
    parser.add_argument("--model", default="naver/splade_v2_max")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--document-max-length", type=int, default=64)
    parser.add_argument("--query-max-length", type=int, default=128)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    sizes = [
        args.batch_size, args.shard_size,
        args.document_max_length, args.query_max_length,
    ]
    if min(sizes) < 1:
        parser.error("All batch, shard, and token-length settings must be positive")
    build_splade_index(
        corpus_path=args.corpus,
        destination=args.output,
        pooling_source=HERE / "assets/source/SPLADE.py",
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        document_max_length=args.document_max_length,
        query_max_length=args.query_max_length,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()
