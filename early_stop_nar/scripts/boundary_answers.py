#!/usr/bin/env python3
"""Answer after every batch of a finished SUNAR plain run.

For each question and each k: take the documents SUNAR had scored after batch k,
pick its top 10, and ask SUNAR's final-step prompt. The answers show what we
would get by stopping after k batches.

The settings are SUNAR's (same prompt, temperature 0.3, 256 tokens). Every call
for one question starts from the same random seed, so answers differ between
depths only because the documents differ. If the top 10 does not change, the
previous answer is reused.

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/boundary_answers.py results/qwen2.5-7b-instruct/wqa/sunar-plain

Writes boundary_answers.jsonl into the run folder. Running it again resumes.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from nar_pipeline import data as D  # noqa: E402
from nar_pipeline.metrics import extract_answer, generation_metrics  # noqa: E402
from run_nar import append, completed  # noqa: E402


def top10(batches: list[dict]) -> list[str]:
    """SUNAR's top 10 after these batches: score = ce_score / (penalty / 2), as in get_answer()."""
    scores = Counter()
    for b in batches:
        for doc_id, score in zip(b["doc_ids"], b["ce_scores"]):
            scores[doc_id] = score / (b["penalty"] / 2)
    ranked = [(d, s) for d, s in scores.most_common()]
    return [d for d, _ in sorted(ranked, key=lambda x: x[1], reverse=True)[:10]]


def boundaries(row: dict, ask) -> list[dict]:
    """ask(document_ids) -> (raw answer, prompt tokens, generated tokens)."""
    batches = row["nar"][0]["batches"]
    out, previous = [], None
    for k in range(1, len(batches) + 1):
        # The last depth uses the list SUNAR itself saved.
        ids = row["nar"][0]["final_top10_ids"] if k == len(batches) else top10(batches[:k])
        if previous and ids == previous["top10"]:
            entry = {**previous, "batch": k, "reused": True, "prompt_tokens": 0, "generated_tokens": 0}
        else:
            raw, prompt_tokens, generated_tokens = ask(ids)
            answer = extract_answer(raw)
            entry = {"batch": k, "top10": ids, "answer_raw": raw, "answer": answer,
                     **generation_metrics(answer, row["gold_answers"]), "reused": False,
                     "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens}
        out.append(entry)
        previous = entry
    return out


def rebuild_check(rows: list[dict]) -> tuple[int, int]:
    """How many questions give SUNAR's saved final top 10 when rebuilt: (same order, same documents)."""
    same_order = same_set = 0
    for row in rows:
        rebuilt, saved = top10(row["nar"][0]["batches"]), row["nar"][0]["final_top10_ids"]
        same_order += rebuilt == saved
        same_set += set(rebuilt) == set(saved)
    return same_order, same_set


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="a finished sunar-plain run folder")
    p.add_argument("--max-questions", type=int)
    p.add_argument("--check-only", action="store_true", help="only check the rebuilt top 10 (no GPU)")
    args = p.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text())
    if config["method"] != "sunar" or config["reasoning"] != "plain":
        raise SystemExit("needs a sunar-plain run")
    rows = [json.loads(line) for line in (args.run_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    same_order, same_set = rebuild_check(rows)
    print(f"rebuilt final top 10: same order {same_order}/{len(rows)}, same documents {same_set}/{len(rows)}")
    if args.check_only:
        return

    out = args.run_dir / "boundary_answers.jsonl"
    done = completed(out)
    pending = [r for r in rows if r["qid"] not in done][: args.max_questions]
    if not pending:
        print("All questions already complete")
        return

    import torch
    from transformers import set_seed

    from nar_pipeline import sunar_nar
    from nar_pipeline.llm_engines import CountingLLM, get_llm_engine

    corpus = D.corpus()
    llm = CountingLLM(get_llm_engine(config["model"], config["temperature"], 1))
    sunar_nar.setup(llm, None, None, None, config["batch_prompt"])

    for position, row in enumerate(pending, 1):
        def ask(ids):
            set_seed(config["seed"] + row["question_index"])
            llm.reset()
            docs = [corpus[int(i)].text() for i in ids]
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), torch.inference_mode():
                raw = sunar_nar.final_answer_from_docs(row["question"], docs)
            return raw, llm.prompt_tokens, llm.generated_tokens

        result = boundaries(row, ask)
        append(out, {"qid": row["qid"], "question_index": row["question_index"], "gold_answers": row["gold_answers"],
                     "sunar_answer": row["predictions"]["plain"], "boundaries": result})
        print(f"{position}/{len(pending)} cover_em by depth: {[int(e['cover_em']) for e in result]}", flush=True)


if __name__ == "__main__":
    main()
