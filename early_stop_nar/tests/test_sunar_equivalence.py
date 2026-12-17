"""Our copy of SUNAR's NAR must behave exactly like SUNAR's original code.

The original functions are read from nar_pipeline/original/run_sunar.py (a
verbatim copy of SUNAR's script) and executed side by side with
nar_pipeline/sunar_nar.py on a synthetic corpus and graph, with fake models that
record every call. No GPU, no model downloads.

Run:  python -m unittest discover -s tests -v      (from early_stop_nar/)
"""
from __future__ import annotations

import ast
import hashlib
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from nar_pipeline import sunar_nar  # noqa: E402
from nar_pipeline.stopping import AbstentionStopper, RecordOnlyStopper  # noqa: E402


def h(text: str) -> int:
    return int(hashlib.sha256(str(text).encode()).hexdigest(), 16)


class FakeTorch:
    """Just enough of torch for SUNAR's NLI lines; no GPU needed."""

    @staticmethod
    def tensor(value, device=None):
        return value

    @staticmethod
    def argmax(value, dim=None):
        return value


class FakeNLI:
    def __call__(self, encoded):
        label = h(encoded) % 3  # 0 = contradiction for about a third of the pairs
        return {"logits": [label]}


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return [h(text) % 1000]


class FakeCrossEncoder:
    def __init__(self, log):
        self.log = log

    def predict(self, pairs):
        self.log.append(("ce", pairs[0][0], pairs[0][1][:20]))
        return [(h(pairs[0][0] + "|" + pairs[0][1]) % 10_000) / 10_000.0]


class FakeLLM:
    """Deterministic answers; a batch 'refuses' unless it contains a gold document."""

    def __init__(self, log, top_n=10):
        self.log, self.top_n = log, top_n

    def _answers(self, user_prompt):
        if "GOLD" in user_prompt:
            return ["[Answer]: found it.\n[Final Answer]: Paris." for _ in range(self.top_n)]
        options = ["[Final Answer]: Insufficient information.", "[Final Answer]: Not provided",
                   "[Final Answer]: Lyon"]
        return [options[h(user_prompt + str(i)) % 3] for i in range(self.top_n)]

    def get_chat_completion_without_stop_multiple(self, user_prompt, system_prompt):
        self.log.append(("llm_multi", h(user_prompt), h(system_prompt)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=t))
                                        for t in self._answers(user_prompt)])

    def get_chat_completion_without_stop(self, user_prompt, system_prompt):
        self.log.append(("llm_single", h(user_prompt), h(system_prompt)))
        return "[Answer]: final.\n[Final Answer]: Lyon."


def synthetic(seed=0, n_docs=600, gold=(431,)):
    rng = random.Random(seed)
    corpus = [SimpleNamespace(text=(lambda t: (lambda: t))(f"doc {i} {'GOLD' if i in gold else ''} text {rng.random()}"))
              for i in range(n_docs)]
    # Top-1000-style SPLADE dict for the question (only 300 docs here), with some tied scores.
    ids = rng.sample(range(n_docs), 300)
    response = {"q1": {str(d): round(rng.random(), 2) for d in ids}}
    graph = {str(d): {str(n): rng.random() for n in rng.sample(range(n_docs), 20)} for d in range(n_docs)}
    return corpus, response, graph


def load_original_functions(globals_):
    """Exec SUNAR's original functions (self_con, get_answer_consistency, get_answer)."""
    src = (PROJECT / "nar_pipeline/original/run_sunar.py").read_text()
    tree = ast.parse(src)
    wanted = {"self_con", "get_answer_consistency", "get_answer"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "run_sunar.py", "exec"), globals_)
    return globals_


def run_original(corpus, response, graph, query="Who? q"):
    log = []
    g = load_original_functions({"Counter": Counter, "torch": FakeTorch, "print": lambda *a, **k: None,
                                 "cross_enc": FakeCrossEncoder(log), "llm_instance": FakeLLM(log),
                                 "tokenizer": FakeTokenizer(), "model": FakeNLI()})
    docs, penalty = g["get_answer"](response, "q1", corpus, query, graph)
    return docs, penalty, log


def run_copy(corpus, response, graph, query="Who? q", stopper=None, trace=None):
    log = []
    sunar_nar.setup(FakeLLM(log), FakeCrossEncoder(log), FakeTokenizer(), FakeNLI())
    sunar_nar.torch = FakeTorch
    sunar_nar.print = lambda *a, **k: None  # silence SUNAR's prints (module-level name lookup)
    docs, penalty = sunar_nar.get_answer(response, "q1", corpus, query, graph, stopper=stopper, trace=trace)
    return docs, penalty, log


class TestEquivalence(unittest.TestCase):
    def test_no_stopper_is_identical_to_sunar(self):
        for seed in range(5):
            corpus, response, graph = synthetic(seed)
            a = run_original(corpus, response, graph)
            b = run_copy(corpus, response, graph)
            self.assertEqual(a, b, f"seed {seed}: copied NAR differs from SUNAR's original")

    def test_record_only_stopper_changes_nothing(self):
        corpus, response, graph = synthetic(1)
        a = run_original(corpus, response, graph)
        trace = {"batches": [], "final_top10_ids": []}
        b = run_copy(corpus, response, graph, stopper=RecordOnlyStopper(), trace=trace)
        self.assertEqual(a, b)
        self.assertEqual(sum(len(x["doc_ids"]) for x in trace["batches"]), 100)  # full budget
        self.assertTrue(all(len(x["doc_ids"]) <= 16 for x in trace["batches"]))
        self.assertEqual(trace["batches"][0]["pool"], "splade")

    def test_our_stop_sees_a_prefix_of_sunar_batches(self):
        for seed in range(8):
            corpus, response, graph = synthetic(seed, gold=tuple(range(0, 600, 37)))
            full = {"batches": [], "final_top10_ids": []}
            run_copy(corpus, response, graph, stopper=RecordOnlyStopper(), trace=full)
            stopper, early = AbstentionStopper(), {"batches": [], "final_top10_ids": []}
            run_copy(corpus, response, graph, stopper=stopper, trace=early)
            k = len(early["batches"])
            self.assertEqual([b["doc_ids"] for b in early["batches"]], [b["doc_ids"] for b in full["batches"][:k]])
            if stopper.stopped:
                self.assertFalse(stopper.decisions[-1]["refusal"])
                self.assertTrue(all(d["refusal"] for d in stopper.decisions[:-1]))
            else:
                self.assertEqual(k, len(full["batches"]))


class TestGenerated(unittest.TestCase):
    def test_generated_file_is_up_to_date(self):
        current = (PROJECT / "nar_pipeline/sunar_nar.py").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(PROJECT / "scripts/make_sunar_nar.py"), "--output", str(Path(tmp, "sunar_nar.py"))],
                           check=True, capture_output=True)
            self.assertEqual(Path(tmp, "sunar_nar.py").read_text(), current,
                             "sunar_nar.py was edited by hand or is stale; rerun scripts/make_sunar_nar.py")

    def test_plain_final_prompt_equals_sunar_batch_prompt(self):
        """SUNAR's final step without decomposition reuses SUNAR's per-batch prompt text exactly."""
        log = []
        sunar_nar.setup(FakeLLM(log), FakeCrossEncoder(log), FakeTokenizer(), FakeNLI())
        sunar_nar.torch, sunar_nar.print = FakeTorch, (lambda *a, **k: None)
        docs = [f"doc {i}" for i in range(10)]
        sunar_nar.get_answer_consistency(None, None, None, "Q?", evidence=docs)
        sunar_nar.final_answer_from_docs("Q?", docs)
        multi, single = log[0], log[1]
        self.assertEqual(multi[1:], single[1:])  # same user and system prompt


if __name__ == "__main__":
    unittest.main()
