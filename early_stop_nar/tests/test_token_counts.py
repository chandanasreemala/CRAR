import unittest
from types import SimpleNamespace

from nar_pipeline.llm_engines import CountingLLM
from nar_pipeline.stopping import RecordOnlyStopper


class Words:  # one token per word
    def apply_chat_template(self, messages, **_):
        return " ".join(m["content"] for m in messages)

    def encode(self, text, **_):
        return text.split()


class Engine:
    top_n = 2
    pipeline = SimpleNamespace(tokenizer=Words())

    def get_chat_completion_without_stop(self, user, system):
        return "one two three"

    def get_chat_completion_without_stop_multiple(self, user, system):
        texts = ["[Final Answer]: a", "b c"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=t)) for t in texts])


class TokenCounts(unittest.TestCase):
    def test_batch_and_total_counts(self):
        llm = CountingLLM(Engine())
        stopper = RecordOnlyStopper(usage=lambda: llm.last_sampled)
        out = llm.get_chat_completion_without_stop_multiple("u v", "s")
        stopper([c.message.content for c in out.choices])
        llm.get_chat_completion_without_stop("u", "s")
        self.assertEqual((stopper.decisions[0]["prompt_tokens"], stopper.decisions[0]["generated_tokens"]), (3, 5))
        self.assertEqual((llm.snapshot()["prompt_tokens"], llm.snapshot()["generated_tokens"]), (5, 8))
        llm.reset()
        self.assertEqual(llm.snapshot()["generated_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
