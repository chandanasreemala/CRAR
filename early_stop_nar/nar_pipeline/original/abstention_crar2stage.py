"""Detection of abstaining answers (short refusals), shared by the live pipeline and the replay.

The generator often declines to answer ("insufficient information") and does so with very high
token probability and agreement. Such a batch is not a confident answer, so it must never be
selected, never trigger a stop, and never win a vote.
"""
from __future__ import annotations

import re

from .metrics import normalize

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
