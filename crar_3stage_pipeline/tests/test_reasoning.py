from crar.reasoning import SearchainReasoner
from crar.schemas import RankedDocument


class Generator:
    def __init__(self):
        self.outputs = iter(
            [
                "[Follow-up]: Who directed the film?",
                "Reasoning\n[Final Answer]: Jane Director",
                "[Final Answer]: Jane Director",
            ]
        )

    def generate_text(self, system_prompt, user_prompt, max_new_tokens=None):
        del system_prompt, user_prompt, max_new_tokens
        return next(self.outputs)


class Retriever:
    def search(self, query, top_k):
        assert query == "Who directed the film?"
        assert top_k == 100
        return [RankedDocument("1", "Jane Director directed the film.")]


class Ranker:
    def rank(self, question, documents):
        del question
        return documents


def test_searchain_retrieves_for_follow_up_and_records_chain():
    result = SearchainReasoner(
        Generator(), Retriever(), Ranker(), max_steps=2, evidence_per_step=1
    ).run("Who directed it?")
    assert result["steps"][0]["answer"] == "Jane Director"
    assert result["evidence"][0].doc_id == "1"
    assert result["provisional_answer"] == "Jane Director"
    assert "[Query 1]" in result["path"]
