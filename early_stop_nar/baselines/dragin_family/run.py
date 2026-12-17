"""Run local DRAGIN methods with a shared SUNAR corpus and online SPLADE."""
import argparse
import fcntl
import importlib.metadata
import json
import os
import time
import traceback
from pathlib import Path
from common import BASE, PROJECT, digest, model_slug, extract_answer, fingerprint, generation_metrics, read_json, retrieval_metrics, write_json
from splade_index import DEFAULT_INDEX
from source_adapter import METHODS, build_generator, build_method, demonstrations, original_classes, source_fingerprints


def evaluate_retrieval(events, gold_ids, ks):
    """Macro-average retrieval quality across a response's retrieval calls."""
    calls = [
        retrieval_metrics([hit['doc_id'] for hit in event['hits']], gold_ids, ks)
        for event in events
    ]
    result = {}
    for k in ks:
        for metric in ('recall', 'ndcg'):
            key = f'{metric}@{k}'
            result[key] = sum(call[key] for call in calls) / len(calls) if calls else None
    return result


def read_completed(path):
    """Read compact completed results; malformed data is never silently skipped."""
    result = {}
    if path.exists():
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid checkpoint {path}:{i}; inspect before resuming') from exc
            result[row['qid']] = row
    return result


def append(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['wqa', 'mqa'], required=True)
    p.add_argument('--method', choices=list(METHODS), required=True)
    # [PATHS] Shared test sets in early_stop_nar/data; results in early_stop_nar/results/<model>/.
    p.add_argument('--prepared-dir', type=Path, default=PROJECT / 'data')
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--output-dir', type=Path, help='default: early_stop_nar/results/<model>')
    p.add_argument('--model', default='meta-llama/Llama-3.1-8B-Instruct')
    p.add_argument('--generate-max-length', type=int, default=64)
    p.add_argument('--retrieve-topk', type=int, default=3)
    p.add_argument('--retrieval-ks', type=int, nargs='+', default=[3, 5, 10, 20, 50, 100])
    p.add_argument('--fewshot', type=int, default=6)
    p.add_argument('--threshold', type=float)
    p.add_argument('--max-questions', type=int)
    p.add_argument('--start-index', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    p.add_argument('--device-map', default='auto', help='Transformers device map or one device such as cuda:1')
    p.add_argument('--splade-device', default='cuda')
    p.add_argument('--allow-cpu', action='store_true')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--allow-missing-qrels', action='store_true', help='Explicit generation-only MQA run; retrieval metrics will be null')
    p.add_argument('--fail-fast', action='store_true')
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = PROJECT / 'results' / model_slug(args.model)
    if min(args.generate_max_length, args.retrieve_topk, *args.retrieval_ks) < 1 or args.start_index < 0:
        p.error('Lengths and cutoffs must be positive; start index must be nonnegative')
    if args.max_questions is not None and args.max_questions < 1:
        p.error('--max-questions must be positive')
    data = read_json(args.prepared_dir / f'{args.dataset}.json')
    if data['fingerprint'] != fingerprint({k: v for k, v in data.items() if k != 'fingerprint'}):
        raise ValueError('Prepared manifest changed; regenerate it')
    corpus_path = Path(data['corpus']['path'])
    if digest(corpus_path) != data['corpus']['sha256']:
        raise ValueError('Corpus changed after dataset preparation')
    if args.method != 'wo-rag' and not data['retrieval_ground_truth_available'] and not args.allow_missing_qrels:
        raise ValueError('Raw MQA support labels missing. Run prepare.py --mqa-questions FILE first.')
    import torch
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('No CUDA GPU available. Restore GPU access before running Llama-3.1-8B; --allow-cpu explicitly permits slow CPU execution.')
    index_meta = None
    if args.method != 'wo-rag':
        index_meta = read_json(args.index / 'manifest.json')
        if not index_meta['complete'] or index_meta['signature']['corpus_sha256'] != data['corpus']['sha256']:
            raise ValueError('A complete SPLADE index over the same corpus is required')
    config = {
        'generate_max_length': args.generate_max_length, 'retrieve_topk': args.retrieve_topk,
        'retrieval_ks': sorted(set(args.retrieval_ks)), 'fewshot': args.fewshot,
        'hallucination_threshold': args.threshold if args.threshold is not None else (0.8 if args.method == 'dragin' else 0.1),
        'sentence_solver': 'avg', 'check_real_words': True, 'retrieve_keep_top_k': 25, 'use_counter': True,
    }
    packages = {}
    for name in ['torch', 'transformers', 'spacy', 'scipy', 'numpy', 'accelerate']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    provenance = {
        'dataset': args.dataset, 'method': args.method, 'model': args.model, 'dtype': args.dtype,
        'device_map': args.device_map,
        'seed': args.seed, 'config': config, 'prepared_fingerprint': data['fingerprint'],
        'sources': source_fingerprints(), 'index_fingerprint': fingerprint(index_meta) if index_meta else None,
        'adapter_sources': {p.name: digest(p) for p in sorted(BASE.glob('*.py'))},
        'packages': packages, 'prompt_format': 'original_dragin_plain_text',
    }
    # [PATHS] A non-default threshold gets its own folder, e.g. dragin-t1.0, so runs never collide.
    run_name = args.method if args.threshold is None else f'{args.method}-t{args.threshold}'
    run_dir = args.output_dir / args.dataset / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # One writer per method/dataset. Separate output roots permit independent experiments.
    with (run_dir / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = run_dir / 'config.json'
        if config_path.exists() and read_json(config_path) != provenance:
            raise ValueError('Run configuration/source changed; use a different --output-dir')
        write_json(config_path, provenance)
        output = run_dir / 'results.jsonl'
        errors = run_dir / '.errors.jsonl'
        completed = read_completed(output)
        selected = list(enumerate(data['questions']))[args.start_index:]
        if args.max_questions is not None:
            selected = selected[:args.max_questions]
        pending = [(i, q) for i, q in selected if q['qid'] not in completed]
        if not pending:
            print('All selected questions already complete')
            return
        from transformers import set_seed
        original = original_classes()
        generator = build_generator(
            original,
            args.model,
            args.dtype,
            device_map=args.device_map,
            local_files_only=args.local_files_only,
        )
        retriever = None
        if args.method != 'wo-rag':
            from splade_index import SpladeRetriever
            retriever = SpladeRetriever(corpus_path, args.index, args.splade_device, args.local_files_only)
        model = build_method(original, args.method, generator, retriever, config)
        demo = demonstrations(args.fewshot)
        for i, q in pending:
            set_seed(args.seed + i)  # Resume produces the same per-question random state.
            model.retrieval_events = []
            started = time.perf_counter()
            try:
                with torch.inference_mode():
                    raw, metadata = model.inference(q['question'], demo, f"Question: {q['question']}\nAnswer:", return_metadata=True)
                prediction = extract_answer(raw)
                generation = generation_metrics(prediction, q['answers'])
                retrieval = evaluate_retrieval(
                    model.retrieval_events,
                    q['gold_doc_ids'],
                    config['retrieval_ks'],
                )
                # Keep the visible result schema intentionally compact. Config,
                # provenance and errors live in separate files in the run folder.
                row = {
                    'qid': q['qid'],
                    'question': q['question'],
                    'model_response': prediction,
                    'gold_answer': q['answers'][0],
                    'retrieved_docs': [
                        {'query': event['query'], 'documents': event['hits']}
                        for event in model.retrieval_events
                    ],
                    'model_confidence': metadata.get('model_confidence'),
                }
                for k in config['retrieval_ks']:
                    row[f'recall@{k}'] = retrieval[f'recall@{k}']
                    row[f'ndcg@{k}'] = retrieval[f'ndcg@{k}']
                row.update(cover_em=generation['cover_em'], f1=generation['f1'])
                append(output, row)
                status = 'complete'
            except Exception as exc:
                error = {
                    'qid': q['qid'],
                    'question_index': i,
                    'question': q['question'],
                    'error': f'{type(exc).__name__}: {exc}',
                    'traceback': traceback.format_exc(),
                }
                append(errors, error)
                status = 'error'
                if args.fail_fast:
                    raise
            print(
                f"{args.dataset}/{args.method} {i + 1}/{len(data['questions'])}: "
                f"{status} ({time.perf_counter() - started:.2f}s)",
                flush=True,
            )


if __name__ == '__main__':
    main()
