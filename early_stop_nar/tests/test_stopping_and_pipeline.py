"""Stopping rule, metric copies and the plain / Self-Ask runners (fake models, no GPU)."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nar_pipeline import sunar_nar  # noqa: E402
from nar_pipeline.stopping import AbstentionStopper, RecordOnlyStopper, batch_answer, is_abstention, is_refusal, sample_answer  # noqa: E402
from test_sunar_equivalence import FakeCrossEncoder, FakeLLM, FakeNLI, FakeTokenizer, FakeTorch, synthetic  # noqa: E402


def functions(path, names):
    tree = ast.parse(Path(path).read_text())
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}


class TestRule(unittest.TestCase):
    def test_refusals(self):
        for text in ["", "Unknown", "Insufficient information", "Not provided in the evidence",
                     "The information is not available", "cannot be determined", "none"]:
            self.assertTrue(is_refusal(text), text)
        for text in ["Paris", "Małgorzata Braunek", "No", "Yes"]:
            self.assertFalse(is_refusal(text), text)

    def test_length_limit_is_a_setting(self):
        long_refusal = "There is no information provided about the mother of the director of the film Polish-Russian War"
        self.assertTrue(is_refusal(long_refusal))               # default: no limit (chosen)
        self.assertTrue(is_refusal(long_refusal, max_words=30))
        self.assertFalse(is_refusal(long_refusal, max_words=12))  # the old CRAR rule
        self.assertFalse(is_abstention(long_refusal))             # old function, kept unchanged
        for text in ["Paris", "Insufficient information", "not provided"]:  # short answers agree
            self.assertEqual(is_refusal(text, max_words=12), is_abstention(text))

    def test_sample_answer(self):
        self.assertEqual(sample_answer("[Answer]: x\n[Final Answer]: Paris.\nmore"), "Paris")
        self.assertEqual(sample_answer("[Final Answer]:\n\n Lyon"), "Lyon")
        self.assertEqual(sample_answer("no marker here"), "")

    def test_majority(self):
        answer, refusal, per = batch_answer(["[Final Answer]: Paris", "[Final Answer]: not provided", "[Final Answer]: paris."])
        self.assertEqual((answer, refusal), ("Paris", False))
        self.assertEqual(per, ["Paris", "not provided", "paris"])
        self.assertEqual(batch_answer(["[Final Answer]: Rome", "[Final Answer]: Oslo"])[:2], ("Rome", False))  # tie -> earliest
        # Refusals in many wordings must not let one stray answer win.
        mixed = ["[Final Answer]: Not provided", "[Final Answer]: Information not available",
                 "[Final Answer]: Lyon", "[Final Answer]: Insufficient information"]
        self.assertTrue(batch_answer(mixed)[1])
        self.assertTrue(batch_answer(["[Final Answer]: Lyon", "[Final Answer]: unknown"])[1])  # half/half -> keep retrieving
        self.assertEqual(batch_answer(["[Final Answer]: Lyon"])[:2], ("Lyon", False))  # one sample = the plain rule
        self.assertEqual(batch_answer(["no final answer line"])[:2], ("", True))

    def test_stoppers(self):
        s = AbstentionStopper()
        self.assertFalse(s(["[Final Answer]: Insufficient information"] * 3))
        self.assertTrue(s(["[Final Answer]: Paris"] * 3))
        self.assertTrue(s.stopped and s.answer == "Paris" and len(s.decisions) == 2)
        u = AbstentionStopper()
        u(["cut off mid sen", "[Final Answer]: Paris"])
        self.assertEqual(u.decisions[0]["unmarked_samples"], ["cut off mid sen"])
        r = RecordOnlyStopper()
        self.assertFalse(r(["[Final Answer]: Paris"]))
        self.assertFalse(r.stopped)
        self.assertFalse(r.decisions[0]["refusal"])

    def test_abstention_copy_is_unchanged(self):
        original = PROJECT / "nar_pipeline/original/abstention_crar2stage.py"
        self.assertEqual(functions(original, {"is_abstention"}), functions(PROJECT / "nar_pipeline/stopping.py", {"is_abstention"}))

    def test_metric_copy_is_unchanged(self):
        names = {"normalize", "generation_metrics", "extract_answer", "retrieval_metrics"}
        self.assertEqual(functions(PROJECT / "baselines/dragin_family/common.py", names),
                         functions(PROJECT / "nar_pipeline/metrics.py", names))


def fake_setup(log, llm=None):
    sunar_nar.setup(llm or FakeLLM(log), FakeCrossEncoder(log), FakeTokenizer(), FakeNLI())
    sunar_nar.torch, sunar_nar.print = FakeTorch, (lambda *a, **k: None)


class TestPlain(unittest.TestCase):
    def test_sunar_and_ours(self):
        corpus, response, graph = synthetic(3, gold=(7, 8, 9))
        log = []
        fake_setup(log)
        sunar = sunar_nar.run_plain("Who? q", "q1", response, corpus, graph, make_stopper=RecordOnlyStopper)
        self.assertFalse(sunar["stopped_early"])
        self.assertEqual(sunar["nar_runs"][0]["trace"]["batches"][-1]["docs_scored"], 100)
        self.assertEqual(log[-1][0], "llm_single")  # SUNAR's final step
        log.clear()
        fake_setup(log)
        ours = sunar_nar.run_plain("Who? q", "q1", response, corpus, graph, make_stopper=AbstentionStopper)
        batches = ours["nar_runs"][0]["trace"]["batches"]
        if ours["stopped_early"]:
            self.assertNotIn("llm_single", [e[0] for e in log])  # no extra call after stopping
            self.assertLess(batches[-1]["docs_scored"], 100 + 1)
        else:  # every batch refused: SUNAR's final step is the fallback
            self.assertEqual(log[-1][0], "llm_single")


class ScriptedLLM(FakeLLM):
    """Self-Ask: one follow-up question, then a final answer."""

    def __init__(self, log):
        super().__init__(log)
        self.turn = 0

    def get_chat_completion(self, user_prompt, system_prompt, stop):
        self.log.append(("llm_chat", user_prompt[-40:]))
        if user_prompt.startswith("Follow up:"):
            return "Intermediate: Director A"
        self.turn += 1
        if self.turn <= 2:  # SUNAR asks twice before the loop
            return "Yes.\nFollow up: Who directed the film?"
        return "So the final answer is\n[Final Answer]: Person B"


class TestSelfAsk(unittest.TestCase):
    def test_runs_and_hooks_each_loop(self):
        corpus, response, graph = synthetic(4, gold=(11,))
        log = []
        fake_setup(log, ScriptedLLM(log))
        out = sunar_nar.run_selfask("Who is the mother of the director of X?", "q1", response, corpus, graph,
                                    make_stopper=AbstentionStopper)
        self.assertIn("Person B", out["sequential_reasoner_answer"])
        self.assertIn("Lyon", out["meta_reasoner_answer"])
        self.assertEqual(len(out["nar_runs"]), 1)
        self.assertEqual(out["nar_runs"][0]["query"], "Who directed the film?")
        self.assertFalse(out["followups_capped"])


if __name__ == "__main__":
    unittest.main()
