"""Offline replay of forced-collection traces.

Every row in a ``--collect-calibration`` ``results.jsonl`` holds all batches of
a question (answers, samples, documents, ranker scores), so features and
stopping/selection policies can be recomputed and compared without any model
call. Nothing here imports torch or sklearn.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from .metrics import cover_em_f1, evidence_support, normalize

# The same four feature names the live pipeline and fit_calibrator.py use.
FEATURES = [
    "token_confidence",
    "answer_consistency",
    "evidence_support",
    "max_ranker_relevance",
]


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def label(candidate: dict, row: dict) -> int:
    return int(cover_em_f1(candidate["answer"], row["gold_answers"])["cover_em"])


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    e = math.exp(value)
    return e / (1.0 + e)


# --- answer matching -------------------------------------------------------

def same_answer(a: str, b: str) -> bool:
    """Containment or token-F1 >= 0.5 on normalized text ("Wichita" == "Wichita, Kansas")."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if {na, nb} & {"yes", "no", "noanswer"}:
        return False
    if f" {na} " in f" {nb} " or f" {nb} " in f" {na} ":
        return True
    ta, tb = na.split(), nb.split()
    overlap = sum((Counter(ta) & Counter(tb)).values())
    return 2 * overlap / (len(ta) + len(tb)) >= 0.5


def cluster_answers(answers: list[str]) -> list[list[int]]:
    """Greedy clustering of answer indexes by ``same_answer``."""
    clusters: list[list[int]] = []
    for index, answer in enumerate(answers):
        for cluster in clusters:
            if same_answer(answers[cluster[0]], answer):
                cluster.append(index)
                break
        else:
            clusters.append([index])
    return clusters


# --- abstentions -----------------------------------------------------------
# The generator often declines to answer ("insufficient information") and does so
# with very high token probability and agreement. Such a batch is not a confident
# answer, so it must never be selected, never trigger a stop, and never win a vote.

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


def usable(cands: list[dict]) -> list[dict]:
    """Candidates that actually answer; if every batch abstained, fall back to all of them."""
    kept = [c for c in cands if not c["abstained"]]
    return kept or cands


# --- features -------------------------------------------------------------

CONSISTENCY_VARIANTS = ("original", "soft")
SUPPORT_VARIANTS = ("original", "exact")


def batch_features(candidate: dict, consistency: str = "original",
                   support: str = "original") -> dict[str, float]:
    """The four pipeline features for one stored batch, under their original names.

    ``consistency="original"`` reproduces the stored value (exact normalized-string
    agreement). ``consistency="soft"`` computes the same feature but merges answers
    that contain each other ("Wichita" / "Wichita, Kansas"). ``support="exact"`` computes
    ``evidence_support`` as 1 if the whole normalized answer appears in the evidence, else 0
    (0.5 for yes/no, whose string carries no grounding information). Nothing else changes.
    """
    docs = candidate.get("documents") or candidate.get("evidence") or []
    texts = [d["text"] for d in docs]
    if consistency == "soft":
        samples = candidate.get("samples") or [{"answer": candidate["answer"]}]
        clusters = cluster_answers([s.get("answer", "") for s in samples])
        answer_consistency = max(len(c) for c in clusters) / len(samples)
    else:
        answer_consistency = float(candidate["consistency"])
    return {
        "token_confidence": float(candidate["token_confidence"]),
        "answer_consistency": answer_consistency,
        "evidence_support": (
            _exact_support(candidate["answer"], texts) if support == "exact"
            else evidence_support(candidate["answer"], texts)
        ),
        "max_ranker_relevance": max((_sigmoid(float(d.get("ranker_score", 0.0))) for d in docs), default=0.0),
    }


def _exact_support(answer: str, texts: list[str]) -> float:
    n = normalize(answer)
    if n in {"yes", "no"}:
        return 0.5
    return float(bool(n) and f" {n} " in " " + normalize(" ".join(texts)) + " ")


def annotate(row: dict, consistency: str = "original", support: str = "original") -> list[dict]:
    """Candidates in batch order with ``features``, ``label`` and cumulative ``docs``."""
    candidates = sorted(row["candidates"], key=lambda c: c["batch_index"])
    seen: set[str] = set()
    annotated = []
    for candidate in candidates:
        for doc in candidate.get("documents") or candidate.get("evidence") or []:
            seen.add(doc["doc_id"])
        annotated.append({
            **candidate,
            "features": batch_features(candidate, consistency, support),
            "label": label(candidate, row),
            "abstained": is_abstention(candidate["answer"]),
            "docs": len(seen),
        })
    return annotated


# --- metrics ---------------------------------------------------------------

def auroc(scores: list[float], labels: list[int]) -> float | None:
    """Mann-Whitney AUROC with tie handling; None if one class is missing."""
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives
    )
    return wins / (len(positives) * len(negatives))


def audit_features(rows: list[list[dict]], names: list[str] = FEATURES,
                   exclude_abstentions: bool = False) -> dict:
    """Pooled AUROC (stopping view) and within-question AUROC (selection view)."""
    if exclude_abstentions:
        rows = [[c for c in cands if not c["abstained"]] for cands in rows]
        rows = [cands for cands in rows if cands]
    report: dict[str, dict] = {}
    for scope, picker in (
        ("batch1", lambda cands: [c for c in cands if c["batch_index"] == 1]),
        ("later", lambda cands: [c for c in cands if c["batch_index"] > 1]),
        ("all", lambda cands: cands),
    ):
        pooled = [c for cands in rows for c in picker(cands)]
        for name in names:
            report.setdefault(name, {})[f"pooled_{scope}"] = auroc(
                [c["features"][name] for c in pooled], [c["label"] for c in pooled]
            )
    for name in names:
        values = []
        for cands in rows:
            result = auroc([c["features"][name] for c in cands], [c["label"] for c in cands])
            if result is not None:
                values.append(result)
        report[name]["within_question"] = sum(values) / len(values) if values else None
        report[name]["within_question_n"] = len(values)
    return report


# --- scorers and policies --------------------------------------------------

Scorer = Callable[[dict], float]


def raw_scorer(candidate: dict) -> float:
    """Current collection-time confidence: token_confidence * answer_consistency."""
    f = candidate["features"]
    return f["token_confidence"] * f["answer_consistency"]


def feature_scorer(name: str) -> Scorer:
    return lambda candidate: candidate["features"][name]


def fixed_weight_scorer(weights: dict[str, float], stats: dict[str, tuple[float, float]]) -> Scorer:
    """Z-scored weighted sum; ``stats`` are (mean, std) from a fitting split. No learning."""
    def score(candidate: dict) -> float:
        total = 0.0
        for name, weight in weights.items():
            mean, std = stats[name]
            total += weight * ((candidate["features"][name] - mean) / std if std else 0.0)
        return total
    return score


def feature_stats(rows: list[list[dict]], names: list[str]) -> dict[str, tuple[float, float]]:
    stats = {}
    values = {n: [c["features"][n] for cands in rows for c in cands] for n in names}
    for n, v in values.items():
        mean = sum(v) / len(v)
        stats[n] = (mean, math.sqrt(sum((x - mean) ** 2 for x in v) / len(v)))
    return stats


def select_first(cands: list[dict], scorer: Scorer | None = None) -> dict:
    return cands[0]


def select_max(cands: list[dict], scorer: Scorer) -> dict:
    return max(cands, key=lambda c: (scorer(c), -c["batch_index"]))


def select_incumbent(cands: list[dict], scorer: Scorer, delta: float) -> dict:
    """Keep batch 1 unless a later batch beats the incumbent by more than ``delta``."""
    best = cands[0]
    for c in cands[1:]:
        if scorer(c) > scorer(best) + delta:
            best = c
    return best


def select_vote(cands: list[dict], scorer: Scorer, offset: float = 0.0) -> dict:
    """Confidence-weighted vote across batches; returns the best batch of the winning cluster.

    ``offset`` is added to every score so that negative z-scores still count as a vote.
    """
    clusters = cluster_answers([c["answer"] for c in cands])
    def weight(cluster):
        return sum(max(scorer(cands[i]) + offset, 0.0) for i in cluster)
    winner = max(clusters, key=lambda cl: (weight(cl), -min(cl)))
    return max((cands[i] for i in winner), key=lambda c: (scorer(c), -c["batch_index"]))


def replay_stopping(
    cands: list[dict], scorer: Scorer, tau: float,
    fallback: Callable[[list[dict]], dict], skip_abstentions: bool = False,
) -> tuple[dict, int, str]:
    """Stop at the first batch with scorer >= tau, else fall back to a selection policy.

    The fallback sees all batches, so it is charged the full document cost.
    Returns (selected candidate, documents processed, stop reason).
    """
    for c in cands:
        if skip_abstentions and c["abstained"]:
            continue  # a refusal is not a confident answer
        if scorer(c) >= tau:
            return c, c["docs"], f"confident_batch{min(c['batch_index'], 2)}"
    return fallback(cands), cands[-1]["docs"], "exhausted"


def evaluate_selection(rows: list[list[dict]], chooser: Callable[[list[dict]], dict]) -> dict:
    chosen = [chooser(cands) for cands in rows]
    n = len(rows)
    return {
        "cover_em": sum(c["label"] for c in chosen) / n,
        "questions": n,
        "mean_docs": sum(cands[-1]["docs"] for cands in rows) / n,
    }


def evaluate_stopping(rows, scorer, tau, fallback, skip_abstentions: bool = False) -> dict:
    outcomes = [replay_stopping(cands, scorer, tau, fallback, skip_abstentions) for cands in rows]
    n = len(rows)
    early = [o for o in outcomes if o[2] != "exhausted"]
    return {
        "tau": tau,
        "cover_em": sum(o[0]["label"] for o in outcomes) / n,
        "mean_docs": sum(o[1] for o in outcomes) / n,
        "early_stop_rate": len(early) / n,
        "early_precision": (sum(o[0]["label"] for o in early) / len(early)) if early else None,
    }


def oracle(rows: list[list[dict]]) -> float:
    return sum(any(c["label"] for c in cands) for cands in rows) / len(rows)


# --- abstention-aware policies and fixed-budget reference -------------------

def aware(chooser: Callable[[list[dict]], dict]) -> Callable[[list[dict]], dict]:
    """Run any selection rule on the batches that actually answered."""
    return lambda cands: chooser(usable(cands))


def evaluate_fixed_budget(rows: list[list[dict]], batches: int,
                          chooser: Callable[[list[dict]], dict]) -> dict:
    """Process exactly the first ``batches`` batches for every question, then choose."""
    chosen = [chooser(cands[:batches]) for cands in rows]
    n = len(rows)
    return {
        "batches": batches,
        "cover_em": sum(c["label"] for c in chosen) / n,
        "mean_docs": sum(cands[:batches][-1]["docs"] for cands in rows) / n,
    }


def abstention_stats(rows: list[list[dict]]) -> dict:
    cands = [c for q in rows for c in q]
    flagged = [c for c in cands if c["abstained"]]
    return {
        "candidates": len(cands),
        "abstained": len(flagged),
        "abstained_rate": len(flagged) / len(cands),
        "abstained_correct": sum(c["label"] for c in flagged),
        "batch1_abstained_rate": (
            sum(c["abstained"] for c in cands if c["batch_index"] == 1)
            / max(1, sum(1 for c in cands if c["batch_index"] == 1))
        ),
        "questions_all_abstained": sum(all(c["abstained"] for c in q) for q in rows),
    }


def paired_bootstrap(a: list[int], b: list[int], samples: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(b) - mean(a) over questions (95% interval)."""
    import random
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(
        sum(b[i] - a[i] for i in (rng.randrange(n) for _ in range(n))) / n
        for _ in range(samples)
    )
    return {"diff": sum(b) / n - sum(a) / n,
            "lo": diffs[int(0.025 * samples)], "hi": diffs[int(0.975 * samples) - 1]}


# --- P3: signal among answering batches ------------------------------------

def answering(cands: list[dict]) -> list[dict]:
    return [c for c in cands if not c["abstained"]]


def within_question_aucs(rows: list[list[dict]], name: str) -> list[float]:
    """Per-question AUROC of one feature among that question's answering batches."""
    values = []
    for cands in rows:
        a = answering(cands)
        result = auroc([c["features"][name] for c in a], [c["label"] for c in a])
        if result is not None:
            values.append(result)
    return values


def bootstrap_mean_ci(values: list[float], samples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    import random
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return sum(values) / n, means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def stop_on_agreement(cands: list[dict], need: int = 2) -> tuple[dict, int, str]:
    """Stop once ``need`` answering batches give the same answer (no feature, no training).

    Falls back to the first answering batch (all batches processed) if none agree.
    Returns (selected candidate, documents processed, stop reason).
    """
    seen: list[dict] = []
    for c in cands:
        if c["abstained"]:
            continue
        matches = [p for p in seen if same_answer(p["answer"], c["answer"])]
        if len(matches) + 1 >= need:
            return matches[0] if matches else c, c["docs"], "agreement"
        seen.append(c)
    return usable(cands)[0], cands[-1]["docs"], "no_agreement"
