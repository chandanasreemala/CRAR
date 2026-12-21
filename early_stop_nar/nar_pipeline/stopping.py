"""The training-free stopping rule: stop at the first batch that answers.

After SUNAR scores a batch, its LLM has already answered the question from that
batch (SUNAR samples several answers per batch for its uncertainty feedback).
We read those answers and stop as soon as the batch's answer is not a refusal.

Two pieces:

1. `is_refusal` decides whether one answer is a refusal: a fixed list of
   phrases ("insufficient", "not provided", "no information", ...), no
   training. `is_abstention` is the old CRAR version, copied unchanged; it
   only counts answers of at most 12 words and is kept for comparison.
   The pipeline uses `is_refusal` with no length limit (user's choice).
2. `batch_answer` turns the batch's sampled outputs into one decision: each
   sample is checked with `is_abstention`; the batch answers if most samples
   answer, and its answer is the most frequent non-refusal answer. An output
   without a "[Final Answer]:" line counts as an empty answer, i.e. a refusal.
"""
from __future__ import annotations

import re
from collections import Counter

from .metrics import normalize

# ---- copied unchanged from crar_2stage_pipeline/adaptive_retrieval/abstention.py ----
_ABSTAIN_EXACT = {"", "answer", "none", "unknown", "noanswer", "no answer", "na", "n a"}
_ABSTAIN_PATTERN = re.compile(
    r"\b(insufficient|cannot be determined|cannot determine|not determinable|"
    r"not enough information|no information|information (is )?not available|"
    r"cannot be answered|unable to (answer|determine)|impossible to determine|"
    r"information required|"
    r"(not|none) (provided|specified|mentioned|stated|given|available)|"
    r"none of (the )?(provided|given))\b"
)


MAX_ABSTENTION_TOKENS = 12


def is_abstention(answer: str) -> bool:
    """True if the answer is a short refusal (or an extraction failure).

    Only short answers count: long hedging sentences that name both entities of a
    comparison question can still be "correct" under Cover-EM containment, so they
    are left alone rather than guessed at.
    """
    n = normalize(answer)
    if n in _ABSTAIN_EXACT:
        return True
    return len(n.split()) <= MAX_ABSTENTION_TOKENS and bool(_ABSTAIN_PATTERN.search(n))
# ---- end of copied code ----


def is_refusal(answer: str, max_words: int | None = None) -> bool:
    """The rule this project uses: is this answer a refusal?

    Same phrases as `is_abstention` above, but the length limit is a setting.
    max_words=None (the default, chosen by the user on 2026-12-17) means no limit:
    any answer containing a refusal phrase counts as a refusal, however long.
    max_words=12 reproduces the old CRAR rule exactly.
    """
    n = normalize(answer)
    if n in _ABSTAIN_EXACT:
        return True
    if max_words is not None and len(n.split()) > max_words:
        return False
    return bool(_ABSTAIN_PATTERN.search(n))


_FINAL = re.compile(r"\[Final Answer\]\s*:", re.I)


def sample_answer(text: str) -> str:
    """The final answer of one sampled output, or "" if it has no final-answer line."""
    text = re.sub(r"<\|[^>]+\|>|</s>", "", str(text))
    matches = list(_FINAL.finditer(text))
    if not matches:
        return ""
    for line in text[matches[-1].end():].splitlines():
        line = line.strip()
        if line:
            return line.rstrip(".").strip()
    return ""


def batch_answer(samples: list[str], max_words: int | None = None) -> tuple[str, bool, list[str]]:
    """Decide one batch from its sampled outputs.

    Each sample is checked on its own with `is_refusal`. The batch answers
    only if most samples answer (strictly more than half; a tie counts as a
    refusal, so retrieval continues). Its answer is then the most frequent
    non-refusal answer (earliest sample wins a tie). With one sample this is
    exactly the single-answer rule.

    Why per sample: refusals come in many wordings ("not provided", "no
    information about ..."), so a plain majority vote over the texts would
    split the refusals and let one stray answer win.

    Returns (answer, refusal, every sample's extracted answer).
    """
    answers = [sample_answer(s) for s in samples]
    answering = [a for a in answers if not is_refusal(a, max_words)]
    if not answers or 2 * len(answering) <= len(answers):
        refusals = [a for a in answers if is_refusal(a, max_words)]
        return (refusals[0] if refusals else ""), True, answers
    keys = [normalize(a) for a in answering]
    counts = Counter(keys)
    best = max(counts.values())
    for answer, key in zip(answering, keys):  # earliest sample wins a tie
        if counts[key] == best:
            return answer, False, answers
    raise AssertionError("unreachable")


class AbstentionStopper:
    """Called by SUNAR's NAR loop after every batch; True means stop now.

    One instance serves one NAR loop (one question, or one sub-question in the
    Self-Ask variant). It remembers the answer it stopped on.
    """

    def __init__(self, max_words: int | None = None, usage=None):
        self.max_words = max_words
        self.usage = usage  # returns the token counts of the batch just answered
        self.stopped = False
        self.answer = ""
        self.decisions: list[dict] = []

    def __call__(self, samples: list[str]) -> bool:
        answer, refusal, per_sample = batch_answer(samples, self.max_words)
        self.decisions.append({
            "answer": answer,
            "refusal": refusal,
            "sample_answers": per_sample,
            "samples_without_final_answer": sum(not _FINAL.search(str(s)) for s in samples),
            "unmarked_samples": [str(s) for s in samples if not _FINAL.search(str(s))],  # raw text, to check truncation
            **(self.usage() if self.usage else {}),
        })
        if not refusal:
            self.stopped, self.answer = True, answer
        return not refusal


class RecordOnlyStopper(AbstentionStopper):
    """Never stops; records the same per-batch decisions.

    Used for SUNAR runs, so a SUNAR run also shows where our rule *would*
    have stopped, at no extra cost.
    """

    def __call__(self, samples: list[str]) -> bool:
        super().__call__(samples)
        self.stopped = False
        return False
