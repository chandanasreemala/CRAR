"""Small dependency-free data, provenance and evaluation utilities."""
import hashlib
import json
import math
import re
import string
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
# [PATHS] This copy lives in SUNAR/early_stop_nar/baselines/dragin_family.
# PROJECT is early_stop_nar; SUNAR is still used only to locate the shared data files.
PROJECT = BASE.parents[1]
SUNAR = PROJECT.parent
ROOT = SUNAR.parent


def model_slug(model):
    """Folder name for a model id, e.g. Qwen/Qwen2.5-7B-Instruct -> qwen2.5-7b-instruct."""
    return str(model).split('/')[-1].lower()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def write_json(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def read_rows(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return read_json(path)


def title_key(title):
    # SUNAR maps corpus titles using the portion before " - ". Normalize whitespace too.
    return ' '.join(str(title).split(' - ')[0].split())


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
