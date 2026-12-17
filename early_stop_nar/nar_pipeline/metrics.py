"""Answer scoring, copied from baselines/dragin_family/common.py.

Every method in this folder (baselines, SUNAR, ours, and the rescored old
outputs) is scored with these same functions, so the numbers are comparable.
"""
import math
import re
import string
from collections import Counter


def normalize(text):
    text = str(text).lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def generation_metrics(prediction, answers):
    pred = normalize(prediction)
    f1 = 0.0
    for answer in answers:
        gold = normalize(answer)
        if (pred in {'yes', 'no', 'noanswer'} or gold in {'yes', 'no', 'noanswer'}) and pred != gold:
            continue
        p, g = pred.split(), gold.split()
        overlap = sum((Counter(p) & Counter(g)).values())
        score = 2 * overlap / (len(p) + len(g)) if p or g else 1.0
        f1 = max(f1, score)
    return {'cover_em': float(any(normalize(a) and normalize(a) in pred for a in answers)), 'f1': f1}


def extract_answer(text):
    text = re.sub(r'<\|[^>]+\|>|</s>', '', text).strip()
    matches = list(re.finditer(r'\[Final Answer\]\s*:|the answer is\s*', text, re.I))
    if matches:
        lines = text[matches[-1].end():].splitlines()
        text = lines[0].strip() if lines else ''
    return text.rstrip('.')


def retrieval_metrics(ranked_ids, gold_ids, ks):
    """Binary relevance metrics over corpus IDs, matching DEXTER/SUNAR qrels."""
    if gold_ids is None:
        return {f'{metric}@{k}': None for k in ks for metric in ('recall', 'ndcg')}
    gold = set(gold_ids)
    if not gold:
        raise ValueError('Empty retrieval ground truth')
    ranked = list(dict.fromkeys(ranked_ids))
    result = {}
    for k in ks:
        hits = [int(t in gold) for t in ranked[:k]]
        result[f'recall@{k}'] = sum(hits) / len(gold)
        dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
        result[f'ndcg@{k}'] = dcg / ideal
    return result
