from __future__ import annotations

import ast
import os
import sqlite3
from pathlib import Path

from .io_utils import atomic_json, digest, fingerprint, read_json
from .schemas import RankedDocument


def _title(value: str) -> str:
    return " ".join(str(value).split(" - ")[0].split())


class SpladeRetriever:
    """Exact sparse-cosine retrieval from this method's SUNAR-derived index."""

    def __init__(
        self,
        corpus_path: str | Path,
        index_path: str | Path,
        pooling_source: str | Path,
        device: str,
        local_files_only: bool = False,
    ):
        import torch
        from scipy.sparse import load_npz
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.corpus_path = Path(corpus_path)
        self.corpus = read_json(self.corpus_path)
        index_path = Path(index_path)
        manifest = read_json(index_path / "manifest.json")
        signature = manifest["signature"]
        if not manifest.get("complete"):
            raise ValueError("SPLADE index is incomplete")
        if signature["corpus_sha256"] != digest(self.corpus_path):
            raise ValueError("SPLADE index and corpus differ")
        self.ids = read_json(index_path / "doc_ids.json")
        if fingerprint(self.ids) != signature["doc_ids_sha256"] or self.ids != list(self.corpus):
            raise ValueError("SPLADE IDs do not match the corpus")
        self.shards = []
        for shard in sorted(manifest["shards"], key=lambda item: item["start"]):
            path = index_path / shard["file"]
            if digest(path) != shard["sha256"]:
                raise ValueError(f"Corrupt SPLADE shard: {path}")
            self.shards.append((shard["start"], load_npz(path)))

        source = Path(pooling_source)
        if signature.get("pooling_source_sha256") != digest(source):
            raise ValueError("SUNAR SPLADE pooling source changed after index creation")
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        pooling = next(
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward"
        )
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[pooling], type_ignores=[]), str(source), "exec"), namespace)
        pooling_type = type("SunarSpladePooling", (torch.nn.Module,), {"forward": namespace["forward"]})
        self.tokenizer = AutoTokenizer.from_pretrained(
            signature["model"], local_files_only=local_files_only
        )
        transformer = AutoModelForMaskedLM.from_pretrained(
            signature["model"], local_files_only=local_files_only
        )
        self.model = pooling_type()
        self.model.transformer = transformer
        self.model.to(device).eval()
        self.device = device
        self.query_max_length = signature["query_max_length"]

    def _encode(self, query: str):
        import torch
        from scipy.sparse import csr_matrix

        batch = self.tokenizer(
            [query], padding=True, truncation=True,
            max_length=self.query_max_length, return_tensors="pt",
        )
        with torch.inference_mode():
            vector = self.model(**{key: value.to(self.device) for key, value in batch.items()})
            vector = torch.nn.functional.normalize(vector, p=2, dim=1)
        return csr_matrix(vector.float().cpu().numpy())

    def search(self, query: str, top_k: int) -> list[RankedDocument]:
        import numpy as np

        query_vector = self._encode(query)
        candidates = []
        for start, matrix in self.shards:
            scores = (matrix @ query_vector.T).toarray().ravel()
            order = np.lexsort((np.arange(len(scores)), -scores))[:top_k]
            candidates.extend((float(scores[index]), start + int(index)) for index in order)
        candidates.sort(key=lambda item: (-item[0], item[1]))
        result = []
        for score, index in candidates[:top_k]:
            doc_id = str(self.ids[index])
            document = self.corpus[doc_id]
            result.append(
                RankedDocument(
                    doc_id=doc_id,
                    title=_title(document.get("title", "")),
                    text=self.document_text(doc_id),
                    splade_score=score,
                )
            )
        return result

    def document_text(self, doc_id: str) -> str:
        document = self.corpus[str(doc_id)]
        title = str(document.get("title", "")).strip()
        body = str(document.get("text", "")).strip()
        return f"{title}: {body}" if title else body


def build_splade_index(
    corpus_path: str | Path,
    destination: str | Path,
    pooling_source: str | Path,
    model_name: str = "naver/splade_v2_max",
    device: str = "cuda",
    batch_size: int = 256,
    shard_size: int = 10_000,
    document_max_length: int = 64,
    query_max_length: int = 128,
    local_files_only: bool = False,
) -> None:
    """Build a resumable SPLADE index directly from SUNAR's corpus."""
    import torch
    from scipy.sparse import csr_matrix, save_npz, vstack
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    corpus_path = Path(corpus_path)
    destination = Path(destination)
    corpus = read_json(corpus_path)
    ids = list(corpus)
    source = Path(pooling_source)
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    pooling = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[pooling], type_ignores=[]), str(source), "exec"), namespace)
    pooling_type = type("SunarSpladePooling", (torch.nn.Module,), {"forward": namespace["forward"]})
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    transformer = AutoModelForMaskedLM.from_pretrained(
        model_name, local_files_only=local_files_only
    )
    encoder = pooling_type()
    encoder.transformer = transformer
    encoder.to(device).eval()

    signature = {
        "corpus_sha256": digest(corpus_path),
        "model": model_name,
        "document_max_length": document_max_length,
        "query_max_length": query_max_length,
        "similarity": "cosine",
        "pooling_source_sha256": digest(source),
        "documents": len(ids),
        "doc_ids_sha256": fingerprint(ids),
        "shard_size": shard_size,
    }
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    previous = read_json(manifest_path) if manifest_path.exists() else None
    if previous and previous["signature"] != signature:
        raise ValueError("SPLADE settings or corpus changed; choose a new index directory")
    manifest = previous or {"signature": signature, "shards": [], "complete": False}
    if manifest.get("complete"):
        print(f"SPLADE index is already complete: {destination}")
        return
    atomic_json(destination / "doc_ids.json", ids)
    atomic_json(manifest_path, manifest)

    for start in range(0, len(ids), shard_size):
        end = min(start + shard_size, len(ids))
        filename = f"documents-{start:07d}-{end:07d}.npz"
        prior = next((item for item in manifest["shards"] if item["file"] == filename), None)
        if prior:
            if digest(destination / filename) != prior["sha256"]:
                raise ValueError(f"Corrupt SPLADE shard: {filename}")
            continue
        encoded_batches = []
        for left in range(start, end, batch_size):
            batch_ids = ids[left:min(left + batch_size, end)]
            texts = [
                (str(corpus[doc_id].get("title", "")) + " " + str(corpus[doc_id].get("text", ""))).strip()
                for doc_id in batch_ids
            ]
            tokenized = tokenizer(
                texts, padding=True, truncation=True,
                max_length=document_max_length, return_tensors="pt",
            )
            with torch.inference_mode():
                vectors = encoder(**{key: value.to(device) for key, value in tokenized.items()})
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            encoded_batches.append(csr_matrix(vectors.float().cpu().numpy()))
        temporary = destination / f"{filename}.tmp.npz"
        save_npz(temporary, vstack(encoded_batches, format="csr"))
        os.replace(temporary, destination / filename)
        manifest["shards"].append(
            {
                "file": filename,
                "start": start,
                "end": end,
                "sha256": digest(destination / filename),
            }
        )
        atomic_json(manifest_path, manifest)
        print(f"Indexed {end}/{len(ids)} SUNAR corpus documents", flush=True)
    manifest["complete"] = True
    atomic_json(manifest_path, manifest)


class SqliteNeighborGraph:
    def __init__(self, path: str | Path):
        uri = f"file:{Path(path).resolve()}?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)

    def neighbors(self, doc_id: str, top_k: int) -> list[tuple[str, float, int]]:
        rows = self.connection.execute(
            "SELECT neighbor_id, score, rank FROM neighbors "
            "WHERE doc_id = ? ORDER BY rank LIMIT ?",
            (str(doc_id), int(top_k)),
        ).fetchall()
        return [(str(neighbor), float(score), int(rank)) for neighbor, score, rank in rows]

    def metadata(self) -> dict[str, str]:
        return dict(self.connection.execute("SELECT key, value FROM metadata").fetchall())

    def close(self) -> None:
        self.connection.close()


def build_graph_index(source: str | Path, destination: str | Path) -> int:
    """Stream SUNAR's graph JSON into an independent read-only SQLite index."""
    try:
        import ijson
    except ImportError as error:
        raise RuntimeError("Install ijson before preparing the graph index") from error

    source = Path(source)
    destination = Path(destination)
    if not source.exists():
        raise FileNotFoundError(f"Missing SUNAR graph: {source}")
    if destination.exists():
        raise FileExistsError(
            f"Destination already exists: {destination}. Move it aside to rebuild."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(
            f"Incomplete temporary index exists: {temporary}. Inspect or remove it first."
        )

    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE neighbors ("
            "doc_id TEXT NOT NULL, rank INTEGER NOT NULL, "
            "neighbor_id TEXT NOT NULL, score REAL NOT NULL, "
            "PRIMARY KEY (doc_id, rank)) WITHOUT ROWID"
        )
        documents = 0
        with source.open("rb") as stream:
            for doc_id, neighbors in ijson.kvitems(stream, ""):
                if isinstance(neighbors, dict):
                    ordered = sorted(
                        neighbors.items(),
                        key=lambda item: (-float(item[1]), str(item[0])),
                    )
                else:
                    ordered = [(neighbor_id, 0.0) for neighbor_id in neighbors]
                connection.executemany(
                    "INSERT INTO neighbors VALUES (?, ?, ?, ?)",
                    (
                        (str(doc_id), rank, str(neighbor_id), float(score))
                        for rank, (neighbor_id, score) in enumerate(ordered)
                    ),
                )
                documents += 1
                if documents % 10_000 == 0:
                    connection.commit()
                    print(f"Indexed {documents} SUNAR graph nodes", flush=True)
        connection.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            [
                ("source", str(source.resolve())),
                ("source_sha256", digest(source)),
                ("documents", str(documents)),
            ],
        )
        connection.commit()
    except BaseException:
        connection.close()
        raise
    connection.close()
    os.replace(temporary, destination)
    return documents
