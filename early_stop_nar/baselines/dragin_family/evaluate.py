"""Create a compact aggregate table from per-method result files."""
import argparse
import csv
import io
import json
from pathlib import Path
from common import BASE, PROJECT, read_json, write_json
from run import read_completed


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(run_dir):
    config = read_json(run_dir / 'config.json')
    path = run_dir / 'results.jsonl'
    rows = list(read_completed(path).values())
    result = {
        'dataset': config['dataset'],
        'method': config['method'],
        'responses': len(rows),
        'model_confidence': mean([r.get('model_confidence') for r in rows]),
    }
    for k in config['config']['retrieval_ks']:
        for metric in ['recall', 'ndcg']:
            key = f'{metric}@{k}'
            result[key] = mean([r.get(key) for r in rows])
    result['cover_em'] = mean([r['cover_em'] for r in rows])
    result['f1'] = mean([r['f1'] for r in rows])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True, help='early_stop_nar/results/<model>')
    args = p.parse_args()
    # [PATHS] results/<model>/ also holds SUNAR/our runs; summarise only the four baselines here.
    runs = [p for p in sorted(args.output_dir.glob('*/*/config.json'))
            if read_json(p).get('method') in {'dragin', 'flare', 'wo-rag', 'sr-rag'}]
    summaries = [summarize(path.parent) for path in runs]
    if not summaries:
        raise SystemExit('No baseline runs found; no result summary has been fabricated.')
    write_json(args.output_dir / 'summary.json', summaries)
    output = io.StringIO()
    keys = list(dict.fromkeys(key for row in summaries for key in row))
    writer = csv.DictWriter(output, fieldnames=keys, delimiter='\t')
    writer.writeheader()
    writer.writerows(summaries)
    (args.output_dir / 'summary.tsv').write_text(output.getvalue())
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
