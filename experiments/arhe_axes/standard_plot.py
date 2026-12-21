import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def latency_panel(ax, summary):
    for key, label in [('direct', 'ETO'), ('211', 'Fixed 211'), ('route8', 'Adaptive 8')]:
        row = summary[key]
        delta, low, high = row['vs_direct']
        ax.errorbar(row['p50'], delta, yerr=[[delta-low], [high-delta]],
                    label=label, marker='o', capsize=4, linestyle='none')
    ax.axhline(0, color='#9aa5b1', linewidth=.9, zorder=0)
    ax.set(xlabel='Single-pair P50 (ms)', ylabel='AUC@20 change vs. ETO',
           title='Accuracy and latency on MegaDepth-1500')
    ax.legend(frameon=False, fontsize=8)


def main(directory, primary_only=False):
    summary = json.loads((directory / 'main.json').read_text())
    if primary_only:
        fig, ax = plt.subplots(figsize=(5.4, 3.3), layout='constrained')
        latency_panel(ax, summary)
        ax.grid(alpha=.22)
        fig.savefig(directory / 'standard_primary.png', dpi=220)
        return
    ablation = json.loads((directory / 'ablation.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), layout='constrained')
    left, right = axes
    latency_panel(left, summary)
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
    parser.add_argument('--primary-only', action='store_true')
    args = parser.parse_args()
    main(args.directory, args.primary_only)
