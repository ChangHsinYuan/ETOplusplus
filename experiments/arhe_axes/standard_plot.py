import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main(directory):
    main = json.loads((directory / 'main.json').read_text())
    ablation = json.loads((directory / 'ablation.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    left, right = axes
    for key, label in [('direct', 'ETO'), ('211', 'Fixed 211'), ('route8', 'Adaptive 8')]:
        row = main[key]
        left.scatter(row['p50'], row['auc'][-1], label=label, s=42)
    left.set(xlabel='Single-pair P50 (ms)', ylabel='Pose AUC@20', title='Accuracy and latency')
    left.legend(frameon=False)
    for key, label, marker in [('route4', 'Adaptive budget', 'o'), ('route8', None, 'o'),
                               ('route12', None, 'o'), ('fixed8', 'Fixed allocation', 's'),
                               ('random0', 'Random permutations', 'x'), ('random1', None, 'x'),
                               ('random2', None, 'x')]:
        row = ablation[key]
        right.scatter(row['windows_per_root'], row['auc'][-1], label=label, marker=marker, s=45,
                      color={'o': '#087f78', 's': '#233c58', 'x': '#c0683a'}[marker])
    right.set(xlabel='Executed windows per root', ylabel='Pose AUC@20', title='Window allocation')
    right.legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(alpha=.22)
        axis.spines[['top', 'right']].set_visible(False)
    fig.savefig(directory / 'standard_tradeoff.png', dpi=220)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
