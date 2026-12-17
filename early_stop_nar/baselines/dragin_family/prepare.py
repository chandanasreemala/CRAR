"""Freeze the exact SUNAR question selections and retrieval ground truth."""
import argparse
from collections import Counter
from pathlib import Path
from common import BASE, PROJECT, SUNAR, digest, fingerprint, read_json, read_rows, title_key, write_json


def select_questions(dataset, rows, reference, expected):
    if dataset == 'wqa':
        selected = rows[:expected]
        if reference is not None and [r['question'] for r in selected] != [r['query'] for r in reference]:
            raise ValueError('First 1200 WQA questions differ from saved SUNAR questions')
    else:
        # DEXTER's musique/dev.json is the exact 1,252-row SUNAR subset and is
        # ordered identically to the saved SUNAR outputs. Two question strings
        # intentionally occur twice, so identity must come from the row ID and
        # position rather than from question-text lookup.
        if len(rows) != expected:
            raise ValueError(f'Expected the {expected}-row DEXTER MQA dev file; got {len(rows)}')
        if [row['question'] for row in rows] != [ref['query'] for ref in reference]:
            raise ValueError('DEXTER MQA rows do not match the saved SUNAR question order')
        selected = []
        for row, ref in zip(rows, reference):
            if not (str(row.get('id', '')).startswith('2hop') or len(row.get('question_decomposition', [])) == 2):
                raise ValueError(f"Non-two-hop MQA question: {row.get('id')}")
            selected.append(row)
    if len(selected) != expected:
        raise ValueError(f'Expected {expected} questions, found {len(selected)}')
    return selected


def gold_titles(row, dataset, mode):
    if dataset == 'wqa':
        titles = ([c[0] for c in row['context']] if mode == 'sunar_context'
                  else [fact[0] for fact in row['supporting_facts']])
    else:
        titles = [p['title'] for p in row['paragraphs'] if mode == 'sunar_context' or p.get('is_supporting')]
    result = sorted({title_key(t) for t in titles})
    if not result:
        raise ValueError('Missing supporting-document annotations')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, default=SUNAR / 'data/wiki_musique_corpus.json')
    p.add_argument('--wqa-questions', type=Path, default=SUNAR / 'data/2wikimultihopQA/dev.json')
    p.add_argument('--mqa-questions', type=Path, help='Raw MuSiQue JSON or JSONL with paragraphs and support labels')
    p.add_argument('--qrels-mode', choices=['supporting', 'sunar_context'], default='supporting')
    p.add_argument('--output-dir', type=Path, default=PROJECT / 'data')
    args = p.parse_args()
    corpus = read_json(args.corpus)
    counts = Counter(title_key(d['title']) for d in corpus.values())
    first_doc_for_title = {}
    for doc_id, document in corpus.items():
        first_doc_for_title.setdefault(title_key(document['title']), str(doc_id))
    corpus_meta = {'path': str(args.corpus.resolve()), 'sha256': digest(args.corpus), 'documents': len(corpus)}
    report = {'corpus': corpus_meta, 'qrels_mode': args.qrels_mode, 'datasets': {}}
    for dataset, expected, raw_path, ref_path in [
        ('wqa', 1200, args.wqa_questions, SUNAR / 'data/sunar_searchain_saved_evidences.json'),
        ('mqa', 1252, args.mqa_questions, SUNAR / 'data/sunar_searchchain_saved_evidences_mqa.json'),
    ]:
        reference = read_json(ref_path)
        if len(reference) != expected:
            raise ValueError(f'{ref_path}: expected {expected} rows')
        rows = select_questions(dataset, read_rows(raw_path), reference, expected) if raw_path else None
        questions = []
        missing = []
        answer_differences = []
        for i, ref in enumerate(reference):
            row = rows[i] if rows is not None else None
            question = row['question'] if row else ref['query']
            # Score against the answer used in the existing SUNAR result, so all
            # baselines are directly comparable. Keep the DEXTER answer as an
            # alias when its spelling/format differs (six MQA rows).
            answers = [ref['correct_answer']]
            if row is not None and row['answer'].strip() != ref['correct_answer'].strip():
                answers.append(row['answer'])
                answer_differences.append({
                    'qid': str(row.get('_id', row.get('id'))),
                    'sunar_answer': ref['correct_answer'],
                    'dexter_answer': row['answer'],
                })
            titles = gold_titles(row, dataset, args.qrels_mode) if row else None
            absent = [t for t in titles or [] if t not in counts]
            if absent:
                missing.append({'question': question, 'titles': absent})
            questions.append({
                'qid': str(row.get('_id', row.get('id'))) if row else 'question-' + fingerprint(question)[:24],
                'question': question,
                'answers': answers,
                'gold_titles': titles,
                # SUNAR's loaders resolve a gold title with list.index(), i.e.
                # the first matching corpus document. Preserve that exact qrel.
                'gold_doc_ids': [first_doc_for_title[t] for t in titles] if titles else None,
            })
        if len({q['qid'] for q in questions}) != expected:
            raise ValueError(f'Duplicate {dataset} question IDs')
        manifest = {
            'dataset': dataset, 'corpus': corpus_meta, 'qrels_mode': args.qrels_mode,
            'reference_sha256': digest(ref_path),
            'raw_questions_sha256': digest(raw_path) if raw_path else None,
            'questions': questions,
            'answer_differences': answer_differences,
            'missing_corpus_titles': missing,
            'retrieval_ground_truth_available': rows is not None,
        }
        manifest['fingerprint'] = fingerprint(manifest)
        write_json(args.output_dir / f'{dataset}.json', manifest)
        report['datasets'][dataset] = {
            'questions': len(questions), 'retrieval_ground_truth_available': rows is not None,
            'questions_with_missing_corpus_titles': len(missing),
            'answer_differences': len(answer_differences),
        }
    write_json(args.output_dir / 'validation.json', report)
    print(__import__('json').dumps(report, indent=2))


if __name__ == '__main__':
    main()
