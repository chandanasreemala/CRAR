from __future__ import annotations


SYSTEM_PROMPT = """You answer multi-hop factual questions. Think through the necessary links, but do not invent missing facts. End with exactly one line in the form `[Final Answer]: answer`. Keep the final answer concise."""


def closed_book_prompt(question: str) -> str:
    return f"Answer this question from your knowledge.\n\nQuestion: {question}"


def evidence_prompt(question: str, documents: list[str]) -> str:
    evidence = "\n".join(f"[{index}] {text}" for index, text in enumerate(documents, 1))
    return f"""Use only the evidence below to answer the question. Resolve all required hops. If some evidence is irrelevant, ignore it.

Question: {question}

Evidence:
{evidence}"""
