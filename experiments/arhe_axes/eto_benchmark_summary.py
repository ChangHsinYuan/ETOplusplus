import json
from pathlib import Path
import numpy as np

p=Path('free')
out={}
for variant in ('eager','copy_hook','compiled'):
    f=p/f'eto_benchmark_{variant}.json'
    if f.exists():
        r=json.loads(f.read_text())
        out[variant]={n:{k:v for k,v in row.items() if k!='wall_ms'} for n,row in r['rows'].items()}
raw=json.loads((p/'eto_benchmark_paired.json').read_text())
out['paired']={n:{k:{key:v for key,v in z.items() if key!='wall_ms'} for k,z in a.items()} for n,a in raw['rows'].items()}
out['pipeline']={}
for n in (1,4):
    f=p/f'eto_pipeline_b{n}.log'
    lines=[json.loads(line) for line in f.read_text().splitlines() if line.startswith('{')]
    assert len(lines)==39
    out['pipeline'][str(n)]={}
    for name in ('direct','211','route'):
        rows=[r for r in lines if r['method']==name and r['batch']>0]
        t=np.array([r['sec']*1000 for r in rows])
        out['pipeline'][str(n)][name]=dict(p50=float(np.median(t)),p90=float(np.percentile(t,90)),
                                          per_pair=float(np.median(t)/n),
                                          memory=float(max(r['peak_mib'] for r in rows)),
                                          windows=sum(r['windows'] for r in rows)/max(1,sum(r['roots'] for r in rows)))
(p/'eto_timing.json').write_text(json.dumps(out,indent=2))
print(out)
