import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from boundary_answers import boundaries, top10  # noqa: E402


def batch(ids, scores, penalty):
    return {"doc_ids": ids, "ce_scores": scores, "penalty": penalty}


class Boundaries(unittest.TestCase):
    def test_penalty_changes_the_ranking(self):
        self.assertEqual(top10([batch(["a"], [0.9], 4), batch(["b"], [0.5], 2)]), ["b", "a"])

    def test_unchanged_top10_is_not_asked_again(self):
        first = [str(i) for i in range(10)]
        row = {"gold_answers": ["x"], "nar": [{"final_top10_ids": first,
               "batches": [batch(first, [1.0] * 10, 2), batch(["z"], [0.1], 2)]}]}
        calls = []
        out = boundaries(row, lambda ids: (calls.append(ids) or "[Final Answer]: x", 5, 1))
        self.assertEqual(len(calls), 1)
        self.assertEqual([e["reused"] for e in out], [False, True])
        self.assertEqual(out[1]["cover_em"], out[0]["cover_em"])
        self.assertEqual(out[1]["prompt_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
