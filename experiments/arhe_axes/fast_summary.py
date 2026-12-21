import json
from pathlib import Path

import numpy as np

from e4_stats import auc, compare, read


def latency(path, max_batch=13):
    records = [json.loads(line) for line in path.read_text().splitlines()
               if line.startswith('{')]
    methods = sorted({r['method'] for r in records})
    result = {}
    for name in methods:
        rows = [r for r in records
                if r['method'] == name and 1 <= r['batch'] < max_batch]
        assert len(rows) == max_batch - 1, (path, name, len(rows))
        ms = np.array([r['sec'] * 1000 for r in rows])
        roots = sum(r['roots'] for r in rows)
        result[name] = dict(
            pairs=len(rows), p50=float(np.median(ms)),
            p90=float(np.percentile(ms, 90)),
            peak_mib=max((r['peak_mib'] for r in rows if 'peak_mib' in r), default=None),
            windows_per_root=sum(r['windows'] for r in rows) / roots if roots else 0,
        )
    return result


def quality(rows):
    assert np.isfinite(rows).all() and rows[:, 1].sum() == 331797
    return dict(
        auc=[float(auc(rows[:, 0], t)) for t in (5, 10, 20)],
        p1=float(100 * rows[:, 2].sum() / rows[:, 1].sum()),
        p3=float(100 * rows[:, 3].sum() / rows[:, 1].sum()),
    )


def main():
    fast = Path('fast')
    timings = {
        'hybrid': latency(Path('free/eto_pipeline_b1.log')),
        'dense': latency(fast / 'dense_b1.log'),
        'sparse': latency(fast / 'sparse_b1.log'),
    }
    matched = fast / 'old_gpu5_b1.log'
    if matched.is_file():
        timings['hybrid_same_card'] = latency(matched)
    print(json.dumps(timings, indent=2))
    (fast / 'timing.json').write_text(json.dumps(timings, indent=2) + '\n')
    paths = sorted(fast.glob('official*.csv'))
    if not paths:
        return
    gpu = read(paths)
    hybrid = read(sorted(Path('free').glob('official*.csv')))
    assert set(gpu) == set(hybrid) == {'direct', '111', '211', 'route'}
    scores = {
        key: dict(gpu=quality(gpu[key]), hybrid=quality(hybrid[key]),
                  vs_hybrid=compare(gpu[key], hybrid[key]),
                  vs_direct=compare(gpu[key], gpu['direct']))
        for key in gpu
    }
    (fast / 'quality.json').write_text(json.dumps(scores, indent=2) + '\n')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
