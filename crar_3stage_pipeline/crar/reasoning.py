from __future__ import annotations

import re

from .metrics import extract_final_answer


MER_SYSTEM_PROMPT = """You are a meta-evidence reasoner for multi-hop factual question answering.
Review the earlier reasoning and the retrieved evidence, correct any unsupported conclusion, and
derive the answer. End with exactly one concise line in the form `[Final Answer]: answer`."""


SEARCHAIN_SYSTEM_PROMPT = """You solve multi-hop questions by asking one follow-up question at a
time. Given the original question and completed follow-up answers, output exactly one next action:
`[Follow-up]: question` when another fact is needed, or `[Final Answer]: answer` when the chain
is complete. Do not output both actions."""


INTERMEDIATE_SYSTEM_PROMPT = """Answer the follow-up factual question using only the supplied
evidence. Think through conflicts, then end with exactly one concise line in the form
`[Final Answer]: answer`."""


class SearchainReasoner:
    """Live Searchain-style decomposition with retrieval for every follow-up."""

    def __init__(
        self, generator, retriever, ranker, max_steps: int,
        evidence_per_step: int, candidate_pool_size: int = 100,
    ):
        self.generator = generator
        self.retriever = retriever
        self.ranker = ranker
        self.max_steps = max_steps
        self.evidence_per_step = evidence_per_step
        self.candidate_pool_size = candidate_pool_size

    @staticmethod
    def _follow_up(text: str) -> str | None:
        patterns = (
            r"\[(?:Follow[- ]?up|Unsolved Query|Query(?:\s+\d+)?)\]\s*:\s*(.+)",
            r"(?:Follow[- ]?up|Unsolved Query)\s*:\s*(.+)",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                return match.group(1).strip().splitlines()[0].strip()
        return None

    def run(self, question: str) -> dict:
        steps = []
        documents = {}
        planner_outputs = []
        final_answer = ""
        for _ in range(self.max_steps):
            history = "\n".join(
                f"[Follow-up {index}]: {step['question']}\n"
                f"[Intermediate Answer {index}]: {step['answer']}"
                for index, step in enumerate(steps, 1)
            )
            user_prompt = (
                f"Original question: {question}\n\n"
                f"Completed chain:\n{history or '(none)'}\n\n"
                "Provide the next action."
            )
            planner = self.generator.generate_text(SEARCHAIN_SYSTEM_PROMPT, user_prompt)
            planner_outputs.append(planner)
            follow_up = self._follow_up(planner)
            if not follow_up:
                final_answer = extract_final_answer(planner)
                break
            retrieved = self.retriever.search(follow_up, self.candidate_pool_size)
            ranked = self.ranker.rank(follow_up, retrieved)
            evidence = ranked[: self.evidence_per_step]
            evidence_text = "\n".join(
                f"[{index}] {document.text}" for index, document in enumerate(evidence, 1)
            )
            response = self.generator.generate_text(
                INTERMEDIATE_SYSTEM_PROMPT,
                f"Follow-up question: {follow_up}\n\nEvidence:\n{evidence_text}",
            )
            answer = extract_final_answer(response)
            steps.append(
                {
                    "question": follow_up,
                    "answer": answer,
                    "response": response,
                    "evidence": [document.serializable() for document in evidence],
                }
            )
            for document in evidence:
                documents.setdefault(document.doc_id, document)
        path = "\n".join(
            f"[Query {index}]: {step['question']}\n[Answer {index}]: {step['answer']}"
            for index, step in enumerate(steps, 1)
        )
        if final_answer:
            path = f"{path}\n[Provisional Final Answer]: {final_answer}".strip()
        return {
            "path": path,
            "steps": steps,
            "planner_outputs": planner_outputs,
            "provisional_answer": final_answer,
            "evidence": list(documents.values()),
        }


class MetaEvidenceReasoner:
    def __init__(self, generator, max_tokens: int):
        self.generator = generator
        self.max_tokens = max_tokens

    def run(
        self,
        question: str,
        evidence,
        crar_reasoning_path: str,
        crar_response: str,
        searchain_path: str = "",
    ) -> dict:
        evidence_text = "\n".join(
            f"[{index}] {document.text}" for index, document in enumerate(evidence, 1)
        )
        user_prompt = f"""Question: {question}

Searchain decomposition:
{searchain_path or "(not used)"}

CRAR reasoning trace:
{crar_reasoning_path}

CRAR selected response:
{crar_response}

Evidence:
{evidence_text or "(no retrieved evidence)"}

Produce the corrected final answer."""
        response = self.generator.generate_text(
            MER_SYSTEM_PROMPT, user_prompt, max_new_tokens=self.max_tokens
        )
        return {"response": response, "answer": extract_final_answer(response)}
