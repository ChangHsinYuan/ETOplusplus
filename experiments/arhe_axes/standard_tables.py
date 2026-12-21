"""Render paper-ready MegaDepth tables from validated full-run summaries."""
import argparse
import json
from pathlib import Path


def read_summary(path):
    values = json.loads(path.read_text())
    assert all(x['pairs'] == 1500 for x in values.values())
    return values


def table_row(label, values):
    return ' & '.join((label, *(f'{value:.2f}' for value in values))) + r' \\'


def main(root):
    primary = read_summary(root / 'main.json')
    ablation = read_summary(root / 'ablation.json')
    loftr = read_summary(root / 'loftr.json')['loftr']
    labels = {'direct': 'ETO (released)', '211': 'ARHE 211',
              'route8': 'ARHE adaptive', 'fixed8': 'Fixed spatial',
              'random0': 'Random 1', 'random1': 'Random 2',
              'random2': 'Random 3', 'stop': 'Single root update',
              'loop': 'Repeated root update', '111': 'Recursive 111',
              'route4': 'Adaptive budget 4', 'route12': 'Adaptive budget 12'}
    delta, low, high = primary['route8']['vs_direct']
    body = [
        r'\begin{table}[t]', r'\centering', r'\small',
        r'\begin{tabular}{lrrrrr}', r'\toprule',
        r'Method & AUC@5 & @10 & @20 & P50 & P90 \\', r'\midrule',
    ]
    for key, row in [('loftr', loftr), *primary.items()]:
        body.append(table_row(labels.get(key, 'LoFTR (outdoor)'), [*row['auc'], row['p50'], row['p90']]))
    body.extend([
        r'\bottomrule', r'\end{tabular}',
        r'\caption{MegaDepth-1500 pose AUC percentages and single-pair latency in ms.'
        r' We time LoFTR on a separate RTX 3090 in the same server.}',
        r'\label{tab:standard-megadepth}', r'\end{table}', '',
        f'Adaptive ARHE changes AUC@20 by {delta:+.2f} points relative to ETO'
        rf' (95\% paired interval [{low:+.2f}, {high:+.2f}]).', '',
        r'\begin{table}[t]', r'\centering', r'\small',
        r'\begin{tabular}{lrr}', r'\toprule',
        r'Allocation & Windows/root & AUC@20 \\', r'\midrule',
    ])
    for key in ('stop', 'loop', '111', 'route4', 'route8', 'fixed8', 'random0', 'random1', 'random2', 'route12'):
        row = ablation[key]
        body.append(table_row(labels[key], [row['windows_per_root'], row['auc'][-1]]))
    body.extend([
        r'\bottomrule', r'\end{tabular}',
        r'\caption{Actual windows per root and pose AUC@20 on MegaDepth-1500.'
        r' Fixed, random and budget-eight adaptive policies share per-pair action histograms.}',
        r'\label{tab:standard-budget}', r'\end{table}', '',
        r'\begin{figure}[t]', r'\centering',
        r'\includegraphics[width=\linewidth]{paper/standard_tradeoff.png}',
        r'\caption{Accuracy versus latency and executed windows on MegaDepth-1500.}',
        r'\label{fig:standard-tradeoff}', r'\end{figure}', '',
    ])
    (root / 'standard_tables.tex').write_text('\n'.join(body))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
