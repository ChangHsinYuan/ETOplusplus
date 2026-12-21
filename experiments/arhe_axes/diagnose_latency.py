import json,statistics
from pathlib import Path
p=Path('diag')
samples=[json.loads(x) for x in (p/'benchmark.log').read_text().splitlines() if x.startswith('{')]
assert len(samples)==13
samples=samples[1:]
times={}
for name in ('direct','211','222'):
    rows=[]
    for x in samples:
        rows.append([250*x['coarse'],250*x['geometry'].get(name,0),250*x['fine'].get(name,0)])
    total=[sum(r) for r in rows]
    times[name]=dict(coarse=statistics.median(r[0] for r in rows),
                     local=statistics.median(r[1] for r in rows),
                     fine=statistics.median(r[2] for r in rows),
                     total=statistics.median(total),
                     spread=statistics.quantiles(total,n=4)[::2])
print(times)
(p/'latency.json').write_text(json.dumps(times,indent=2))
