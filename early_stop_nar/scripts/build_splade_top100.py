#!/usr/bin/env python3
"""Freeze the top-100 SPLADE documents for every test question.

WQA: taken from SUNAR's own ranking file (wqa_splade.json), in the exact order
     SUNAR's code would use (score descending, stable on ties).
MQA: SUNAR saved no ranked list with document ids for MQA, so it is retrieved
     here with the same SPLADE model and pooling (naver/splade_v2_max, via the
     copied baselines/dragin_family/splade_index.py). On 30 WQA questions this
     index reproduced SUNAR's ranking with 99.9% top-100 overlap.

Usage (SUNAR conda env, GPU for MQA):
  python scripts/build_splade_top100.py --dataset wqa
  CUDA_VISIBLE_DEVICES=0 python scripts/build_splade_top100.py --dataset mqa
  CUDA_VISIBLE_DEVICES=0 python scripts/build_splade_top100.py --dataset wqa --check 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "baselines/dragin_family"))

from nar_pipeline.data import digest, paths, read_json, test_set  # noqa: E402

TOP_K = 100


def authors_wqa(questions):
    ranking = read_json(paths()["wqa_splade_authors"])
    out = {}
    for q in questions:
        # Same expression as SUNAR's get_answer(): sorted(..., key=score, reverse=True)[:100]
        ranked = sorted(zip(list(ranking[q["qid"]].keys()), list(ranking[q["qid"]].values())),
                        key=lambda x: x[1], reverse=True)[:TOP_K]
        out[q["qid"]] = [[doc_id, float(score)] for doc_id, score in ranked]
    return out


def retriever():
    from splade_index import SpladeRetriever

    return SpladeRetriever(paths()["corpus"], paths()["splade_index"], device="cuda", local_files_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["wqa", "mqa"], required=True)
    p.add_argument("--check", type=int, metavar="N", help="WQA only: compare the index with SUNAR's file on N questions")
    args = p.parse_args()
    questions = test_set(args.dataset)

    if args.check:
        if args.dataset != "wqa":
            p.error("--check needs SUNAR's WQA file")
        ref, r = authors_wqa(questions[:args.check]), retriever()
        o10 = o100 = 0.0
        for q in questions[:args.check]:
            got = [h["doc_id"] for h in r.search(q["question"], TOP_K)]
            want = [d for d, _ in ref[q["qid"]]]
            o100 += len(set(got) & set(want)) / TOP_K
            o10 += len(set(got[:10]) & set(want[:10])) / 10
        print(f"overlap@100={o100 / args.check:.3f} overlap@10={o10 / args.check:.3f} on {args.check} questions")
        return

    if args.dataset == "wqa":
        ranked, source = authors_wqa(questions), f"SUNAR wqa_splade.json (sha256 {digest(paths()['wqa_splade_authors'])})"
    else:
        r = retriever()
        ranked = {}
        for i, q in enumerate(questions, 1):
            ranked[q["qid"]] = [[h["doc_id"], h["score"]] for h in r.search(q["question"], TOP_K)]
            if i % 100 == 0:
                print(f"{i}/{len(questions)}", flush=True)
        source = "naver/splade_v2_max index " + str(paths()["splade_index"])
    out = Path(paths()["splade_top100"][args.dataset])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "top_k": TOP_K, "source": source, "questions": ranked}))
    print(f"wrote {out} ({len(ranked)} questions)")


if __name__ == "__main__":
    main()
