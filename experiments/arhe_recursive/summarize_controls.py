from pathlib import Path
import numpy as np,json,csv
from collections import defaultdict
rows=defaultdict(dict)
times=defaultdict(list)
for r in range(6):
    for j,k,n,t in map(str.split,Path(f'ctrl{r}.log').read_text().splitlines()):
        times[k].append((int(n),float(t)))
for path in [*Path('.').glob('ctrl?.csv'),*Path('.').glob('rec?.csv'),*Path('.').glob('dev?.csv')]:
    for i,k,*v in csv.reader(path.open()):
        assert int(i) not in rows[k]
        rows[k][int(i)]=list(map(float,v))
def auc(x,t):
    return (np.maximum(0,t-x).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(t*x.shape[-1])
boot=np.random.default_rng(1219).integers(240,size=(2000,240))
stats={}
samples={}
for k in ['joint','fixed','wide','narrow','recurse8','child8','independent']:
    assert len(rows[k])==240
    a,n,p,q,e=np.array([rows[k][i] for i in range(240)]).T
    assert np.isfinite(n).all() and not np.isnan(a).any()
    assert np.array_equal(n,[rows['joint'][i][1] for i in range(240)])
    samples[k]=auc(a[boot],20)
    stats[k]=dict(auc=[auc(a,t) for t in (5,10,20)],p1=100*p.sum()/n.sum())
    if k in times:
        assert len(times[k])==60
        count,sec=np.sum(times[k],0)
        stats[k].update(crops=count,ms=sec*1000/240)
assert rows['narrow']==rows['loop16']
diff={}
for a,b in [('fixed','joint'),('narrow','wide'),('narrow','fixed'),('independent','child8'),('independent','recurse8')]:
    diff[a+'-'+b]=[stats[a]['auc'][2]-stats[b]['auc'][2],*np.percentile(samples[a]-samples[b],[2.5,97.5])]
print(stats,diff)
Path('controls.json').write_text(json.dumps(dict(stats=stats,diff=diff),indent=2))
