from __future__ import annotations

import re
import string
from collections import Counter


def normalize(text: str) -> str:
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def extract_final_answer(text: str) -> str:
    cleaned = re.sub(r"<\|[^>]+\|>|</s>", "", str(text)).strip()
    matches = list(re.finditer(r"\[Final Answer\]\s*:", cleaned, re.I))
    if matches:
        cleaned = cleaned[matches[-1].end():].strip()
        return cleaned.splitlines()[0].strip().rstrip(".") if cleaned else ""
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return lines[-1].rstrip(".") if lines else ""


def cover_em_f1(prediction: str, answers: list[str]) -> dict[str, float]:
    prediction = normalize(prediction)
    best_f1 = 0.0
    for answer in answers:
        gold = normalize(answer)
        if (prediction in {"yes", "no", "noanswer"} or gold in {"yes", "no", "noanswer"}) and prediction != gold:
            continue
        predicted_tokens, gold_tokens = prediction.split(), gold.split()
        overlap = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
        denominator = len(predicted_tokens) + len(gold_tokens)
        best_f1 = max(best_f1, 2 * overlap / denominator if denominator else 1.0)
    cover_em = any(normalize(answer) and normalize(answer) in prediction for answer in answers)
    return {"cover_em": float(cover_em), "f1": best_f1}


def evidence_support(answer: str, evidence: list[str]) -> float:
    answer_tokens = normalize(answer).split()
    if not answer_tokens:
        return 0.0
    evidence_tokens = set(normalize(" ".join(evidence)).split())
    return sum(token in evidence_tokens for token in answer_tokens) / len(answer_tokens)
