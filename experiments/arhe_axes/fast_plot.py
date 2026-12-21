import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    fast = Path('fast')
    timing = json.loads((fast / 'timing.json').read_text())
    fig, ax = plt.subplots(figsize=(8, 3.7), layout='constrained')
    y = np.arange(3)
    methods = ['direct', '211', 'route']
    cpu_key = 'hybrid_same_card' if 'hybrid_same_card' in timing else 'hybrid'
    for key, name, color, offset in [
        (cpu_key, 'CPU local estimator', '#a4afbc', .16),
        ('dense', 'GPU local estimator', '#0e817b', -.16),
    ]:
        for i, method in enumerate(methods):
            row = timing[key][method]
            p50, p90 = row['p50'], row['p90']
            ax.barh(y[i] + offset, p50, .26, color=color,
                    label=name if i == 0 else None, zorder=2)
            ax.plot([p50, p90], [y[i] + offset] * 2, color='#293f52', lw=1, zorder=3)
            ax.scatter([p90], [y[i] + offset], s=11, color='#293f52', zorder=3)
            ax.text(p90 * 1.1, y[i] + offset, f'{p50:,.0f}', va='center', fontsize=10)
    ax.set(xscale='log', xlim=(20, 5400), yticks=y,
           yticklabels=['Direct ETO', 'ARHE 211', 'ARHE routing'],
           xlabel='Single-pair latency (ms, log scale)')
    ax.set_title('GPU batching removes most local refinement latency', loc='left',
                 color='#132e44', weight='bold', pad=42)
    ax.invert_yaxis()
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.11), ncols=2, frameon=False,
              borderaxespad=0)
    ax.grid(axis='x', which='major', color='#d7e0e8')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', length=0)
    fig.savefig(fast / 'latency.png', dpi=200)


if __name__ == '__main__':
    main()
