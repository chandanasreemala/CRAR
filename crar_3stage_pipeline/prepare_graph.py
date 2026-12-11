#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from crar.retrieval import build_graph_index


HERE = Path(__file__).resolve().parent
DATA = HERE / "assets/data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build this method's SQLite index directly from SUNAR's corpus graph."
    )
    parser.add_argument(
        "--source", type=Path,
        default=DATA / "intermediate_outputs/gar_graph.json",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE / "indices/gar_graph.sqlite"
    )
    args = parser.parse_args()
    count = build_graph_index(args.source, args.output)
    print(f"Indexed {count} SUNAR graph nodes into {args.output}")


if __name__ == "__main__":
    main()
