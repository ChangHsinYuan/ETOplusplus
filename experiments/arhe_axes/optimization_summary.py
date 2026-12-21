"""Summarize complete 240-pair development runs for the Fine-gain pilot."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from standard_summary import load, pose_auc, summarize


def difference(left, right, indices):
    diff = pose_auc(left[indices], 20) - pose_auc(right[indices], 20)
    return [
        float(pose_auc(left, 20)-pose_auc(right, 20)),
        *np.percentile(diff, [2.5, 97.5]).tolist(),
    ]


def run(csv_path):
    rows = load([csv_path])
    expected = set(range(240))
    assert rows and all(set(row) == expected for row in rows.values())
    result = summarize(rows, tuple(rows), partial=True)
    assert all(v['pairs'] == 240 for v in result.values())
    comparisons = {}
    indices = np.random.default_rng(411).integers(240, size=(2000, 240))
    errors = {k: np.array([float(v[i]['error']) for i in range(240)]) for k, v in rows.items()}
    for budget in (4, 8):
        for a, b in [(f'old{budget}', 'stop'), (f'fine{budget}', f'old{budget}'),
                     (f'pre{budget}', f'old{budget}'), (f'fine{budget}', f'pre{budget}')]:
            if a in rows and b in rows:
                comparisons[f'{a}_vs_{b}'] = difference(errors[a], errors[b], indices)
    for a, b in [('old4', 'old8'), ('pre4', 'old8'), ('pre4', 'stop')]:
        if a in rows and b in rows:
            comparisons[f'{a}_vs_{b}'] = difference(errors[a], errors[b], indices)
    output = dict(results=result, paired=comparisons)
    csv_path.with_suffix('.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))

    fig, ax = plt.subplots(figsize=(6.5, 4.1), layout='constrained')
    for method, v in result.items():
        delta, low, high = v['vs_direct']
        p50 = v['p50']
        ax.errorbar(p50, delta, yerr=[[delta-low], [high-delta]], marker='o', capsize=3)
        labels = {'direct': 'ETO', 'stop': 'One update', 'old4': 'Frozen 4', 'old8': 'Frozen 8',
                  'pre4': 'Pre-Fine 4', 'pre8': 'Pre-Fine 8', 'fine4': 'Post-Fine 4', 'fine8': 'Post-Fine 8'}
        offsets = {'old4': (-55, -18), 'old8': (-58, -18), 'pre4': (8, 10), 'pre8': (8, 9),
                   'fine4': (8, 8), 'fine8': (8, -15)}
        ax.annotate(labels[method], (p50, delta), xytext=offsets.get(method, (6, 7)),
                    textcoords='offset points', fontsize=9)
    ax.axhline(0, color='#8d9cab', lw=.8)
    ax.set(xlabel='Single-pair P50 (ms)', ylabel='AUC@20 change vs. ETO',
           title='Routing on 240 held-out pairs' if csv_path.stem.startswith('confirmation') else 'Routing on 240 development pairs')
    ax.grid(alpha=.22)
    ax.margins(.19)
    fig.savefig(csv_path.with_suffix('.png'), dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    run(parser.parse_args().csv)
