"""Verify and summarize complete MegaDepth-1500 runs, or a diagnostic prefix."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def pose_auc(errors, threshold):
    errors = np.asarray(errors)
    valid = errors < threshold
    tail = np.where(valid, errors, 0).max(axis=-1)
    return 100 * (np.maximum(threshold-errors, 0).sum(axis=-1) + .5 * tail) / (errors.shape[-1] * threshold)


def load(paths):
    table = defaultdict(dict)
    for path in paths:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                method, index = row['method'], int(row['index'])
                assert index not in table[method], (method, index)
                table[method][index] = row
    return table


def summarize(table, expected, partial=False):
    assert set(table) == set(expected)
    ids = sorted(set.intersection(*(set(rows) for rows in table.values())))
    assert ids and (partial or ids == list(range(1500)))
    rows = {method: [table[method][i] for i in ids] for method in expected}
    keys = [[r['pair'] for r in values] for values in rows.values()]
    assert all(key == keys[0] for key in keys)
    if 'fixed8' in rows:
        for method in ('fixed8', 'random0', 'random1', 'random2'):
            assert [r['windows'] for r in rows[method]] == [r['windows'] for r in rows['route8']]
    result = {}
    for method, values in rows.items():
        error = np.array([float(r['error']) for r in values])
        assert (error >= 0).all()
        ms = np.array([1000 * float(r['seconds']) for r in values[10:]])
        roots = sum(int(r['roots']) for r in values)
        result[method] = dict(
            pairs=len(error), auc=[float(pose_auc(error, t)) for t in (5, 10, 20)],
            p50=float(np.median(ms)) if len(ms) else None,
            p90=float(np.percentile(ms, 90)) if len(ms) else None,
            windows_per_root=sum(int(r['windows']) for r in values) / roots if roots else 0,
            failed=int(np.isinf(error).sum()),
        )
    baseline = 'direct' if 'direct' in rows else expected[0]
    errors = {method: np.array([float(r['error']) for r in values]) for method, values in rows.items()}
    rng = np.random.default_rng(411)
    indices = rng.integers(len(ids), size=(2000, len(ids)))
    for method, error in errors.items():
        differences = pose_auc(error[indices], 20) - pose_auc(errors[baseline][indices], 20)
        result[method]['vs_' + baseline] = [
            result[method]['auc'][-1] - result[baseline]['auc'][-1],
            *np.percentile(differences, [2.5, 97.5]).tolist(),
        ]
    return result


MAIN = ('direct', '211', 'route8')
ABLATION = ('route8', 'fixed8', 'random0', 'random1', 'random2', 'stop', 'loop', '111', 'route4', 'route12')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('stage', choices=('main', 'ablation', 'loftr'))
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    paths = sorted(args.directory.glob(f'{args.stage}-*.csv'))
    settings = {'main': MAIN, 'ablation': ABLATION, 'loftr': ('loftr',)}
    result = summarize(load(paths), settings[args.stage], args.partial)
    if not args.partial:
        (args.directory / f'{args.stage}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
