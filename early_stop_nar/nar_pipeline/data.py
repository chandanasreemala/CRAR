"""Load the frozen test sets, corpus, SPLADE lists and graph from paths.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def paths() -> dict:
    raw = json.loads((PROJECT / "paths.json").read_text())

    def resolve(value):
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, str) and ("/" in value) and not value.startswith(("nreimers", "FacebookAI")):
            return (PROJECT / value).resolve()
        return value

    return {k: resolve(v) for k, v in raw.items() if not k.startswith("_")}


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def digest(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def test_set(dataset: str) -> list[dict]:
    """The frozen SUNAR test set: WQA 1,200 questions, MQA 1,252 questions."""
    data = read_json(paths()["test_sets"][dataset])
    expected = {"wqa": 1200, "mqa": 1252}[dataset]
    if len(data["questions"]) != expected:
        raise ValueError(f"{dataset} test set has {len(data['questions'])} questions, expected {expected}")
    return data["questions"]


def splade_response(dataset: str) -> dict:
    """{qid: {doc_id: score}} in rank order, the shape SUNAR's get_answer() expects."""
    data = read_json(paths()["splade_top100"][dataset])
    return {qid: dict((doc_id, score) for doc_id, score in ranked) for qid, ranked in data["questions"].items()}


class _Doc:
    """DEXTER Evidence stand-in: SUNAR's code calls corpus[int(id)].text()."""

    __slots__ = ("_text",)

    def __init__(self, text):
        self._text = text

    def text(self):
        return self._text


def corpus() -> list:
    raw = read_json(paths()["corpus"])
    if list(raw)[:3] != ["0", "1", "2"] or len(raw) != 563424:
        raise ValueError("Unexpected corpus layout")
    # DEXTER loads the documents in file order, so list index == document id.
    return [_Doc(raw[str(i)]["text"]) for i in range(len(raw))]


def graph() -> dict:
    """SUNAR's document graph {doc_id: {neighbour_id: score}} (gar_graph.json)."""
    return read_json(paths()["graph"])
