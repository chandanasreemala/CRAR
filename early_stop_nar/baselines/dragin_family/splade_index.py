"""Persistent exact sparse cosine search using SUNAR's SPLADE model and pooling."""
import argparse
import ast
from pathlib import Path
from common import BASE, SUNAR, digest, fingerprint, read_json, title_key, write_json

# [PATHS] Verbatim copy of SUNAR/dexter/retriever/sparse/SPLADE.py (same SHA-256, so the existing index validates).
SOURCE = BASE / 'original/SPLADE.py'
# The prebuilt index (data, not code) is reused from its original location.
DEFAULT_INDEX = SUNAR / 'baseline_experiments/indices/splade'


class Encoder:
    def __init__(self, model_name, device='cuda', local_files_only=False):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        # Execute SUNAR's original forward method, without loading its unrelated framework imports.
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SpladeNaver')
        forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=[forward], type_ignores=[]), str(SOURCE), 'exec'), namespace)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        transformer = AutoModelForMaskedLM.from_pretrained(model_name, local_files_only=local_files_only)
        model_type = type('SunarSpladePooling', (torch.nn.Module,), {'forward': namespace['forward']})
        self.model = model_type()
        self.model.transformer = transformer
        self.model.to(device).eval()
        self.device = device

    def encode(self, texts, max_length):
        import torch
        from scipy.sparse import csr_matrix
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
        with torch.inference_mode():
            vectors = self.model(**{k: v.to(self.device) for k, v in batch.items()})
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        return csr_matrix(vectors.float().cpu().numpy())


def index_signature(corpus, model, doc_length, query_length):
    return {'corpus_sha256': digest(corpus), 'model': model, 'document_max_length': doc_length,
            'query_max_length': query_length, 'similarity': 'cosine', 'pooling_source_sha256': digest(SOURCE)}


def build(args):
    from scipy.sparse import save_npz, vstack
    corpus = read_json(args.corpus)
    ids = list(corpus)
    args.index.mkdir(parents=True, exist_ok=True)
    signature = index_signature(args.corpus, args.model, args.document_max_length, args.query_max_length)
    signature.update({'documents': len(ids), 'doc_ids_sha256': fingerprint(ids), 'shard_size': args.shard_size})
    meta_path = args.index / 'manifest.json'
    previous = read_json(meta_path) if meta_path.exists() else None
    if previous and previous['signature'] != signature:
        raise ValueError('Index settings/corpus changed; choose a new index directory')
    manifest = previous or {'signature': signature, 'shards': [], 'complete': False}
    if manifest['complete']:
        print('Index already complete:', args.index)
        return
    write_json(args.index / 'doc_ids.json', ids)
    write_json(meta_path, manifest)
    encoder = Encoder(args.model, args.device, args.local_files_only)
    for start in range(0, len(ids), args.shard_size):
        end = min(start + args.shard_size, len(ids))
        name = f'documents-{start:07d}-{end:07d}.npz'
        entry = next((s for s in manifest['shards'] if s['file'] == name), None)
        if entry:
            if digest(args.index / name) != entry['sha256']:
                raise ValueError(f'Corrupt index shard: {name}')
            continue
        batches = []
        for left in range(start, end, args.batch_size):
            texts = [(str(corpus[d].get('title', '')) + ' ' + str(corpus[d].get('text', ''))).strip()
                     for d in ids[left:min(left + args.batch_size, end)]]
            batches.append(encoder.encode(texts, args.document_max_length))
        temp = args.index / (name + '.tmp.npz')
        save_npz(temp, vstack(batches, format='csr'))
        temp.replace(args.index / name)
        manifest['shards'].append({'file': name, 'start': start, 'end': end, 'sha256': digest(args.index / name)})
        write_json(meta_path, manifest)
        print(f'Indexed {end}/{len(ids)} documents', flush=True)
    manifest['complete'] = True
    write_json(meta_path, manifest)


class SpladeRetriever:
    def __init__(self, corpus_path, index, device='cuda', local_files_only=False):
        from scipy.sparse import load_npz
        self.corpus = read_json(corpus_path)
        index = Path(index)
        self.manifest = read_json(index / 'manifest.json')
        signature = self.manifest['signature']
        if not self.manifest['complete']:
            raise ValueError('SPLADE index is incomplete; resume index construction')
        if signature['corpus_sha256'] != digest(corpus_path):
            raise ValueError('SPLADE index and experiment corpus differ')
        if signature['pooling_source_sha256'] != digest(SOURCE):
            raise ValueError('SUNAR pooling source changed after indexing')
        self.ids = read_json(index / 'doc_ids.json')
        if fingerprint(self.ids) != signature['doc_ids_sha256'] or self.ids != list(self.corpus):
            raise ValueError('Index document IDs do not match corpus')
        self.shards = []
        for shard in sorted(self.manifest['shards'], key=lambda s: s['start']):
            path = index / shard['file']
            if digest(path) != shard['sha256']:
                raise ValueError(f'Corrupt index shard: {path}')
            matrix = load_npz(path)
            if matrix.shape[0] != shard['end'] - shard['start']:
                raise ValueError('Index shard row count mismatch')
            self.shards.append((shard['start'], matrix))
        self.encoder = Encoder(signature['model'], device, local_files_only)
        self.query_max_length = signature['query_max_length']

    def search(self, query, topk):
        import numpy as np
        query_vector = self.encoder.encode([query], self.query_max_length)
        candidates = []
        for start, matrix in self.shards:
            scores = (matrix @ query_vector.T).toarray().ravel()
            # Stable corpus-order tie breaking; do not compare scores across generated queries.
            order = np.lexsort((np.arange(len(scores)), -scores))[:topk]
            candidates.extend((float(scores[i]), start + int(i)) for i in order)
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        return [{'doc_id': self.ids[i], 'score': score, 'title': title_key(self.corpus[self.ids[i]]['title'])}
                for score, i in candidates[:topk]]

    def text(self, doc_id):
        # Original DRAGIN receives passage text; SUNAR SPLADE indexes title + text.
        return self.corpus[doc_id]['text']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, default=SUNAR / 'data/wiki_musique_corpus.json')
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--model', default='naver/splade_v2_max')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--shard-size', type=int, default=10000)
    p.add_argument('--document-max-length', type=int, default=64)
    p.add_argument('--query-max-length', type=int, default=128)
    p.add_argument('--local-files-only', action='store_true')
    args = p.parse_args()
    if min(args.batch_size, args.shard_size, args.document_max_length, args.query_max_length) < 1:
        p.error('Sizes and lengths must be positive')
    build(args)


if __name__ == '__main__':
    main()
