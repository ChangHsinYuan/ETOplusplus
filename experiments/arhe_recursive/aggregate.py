"""Aggregate paired development data from the server adapter."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

rows = defaultdict(dict)
recursive = '--recursive' in sys.argv
files = [*Path('.').glob('extra[0-3].csv'), *Path('.').glob('dev[0-3].csv'), *Path(sys.argv[1]).glob('baseline[0-3].csv')]
if recursive:
    files.extend(Path('.').glob('rec[0-3].csv'))
fine = '--fine' in sys.argv
if fine:
    assert recursive
    files.extend(Path('.').glob('p3_[0-5].csv'))
    files.extend(Path(sys.argv[1]).glob('finebaseline[0-5].csv'))
    files.extend((Path(sys.argv[1]).parent/'arhe_clean18').glob('fine[0-9].csv'))
budget = '--budget' in sys.argv
if budget:
    assert fine
    files.extend(Path('.').glob('budget[0-3].csv'))
for path in files:
    for i,key,*r in csv.reader(path.open()):
        assert int(i) not in rows[key]
        rows[key][int(i)] = list(map(float,r))
boot = np.random.default_rng(1219).integers(240,size=(2000,240))
def auc(x,t):
    return ((np.maximum(0,t-x).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t))
samples = {}
results = {}
for key,group in rows.items():
    assert set(group)==set(range(240))
    a,n,p,q,e = np.array([group[i] for i in range(240)]).T
    assert np.array_equal(n,[rows['init'][i][1] for i in range(240)])
    assert not np.isnan(a).any()
    samples[key] = auc(a[boot],20)
    results[key] = dict(auc=[auc(a,t) for t in [5,10,20]],p1=100*p.sum()/n.sum(),
                        p3=100*q.sum()/n.sum(),error16=e.sum()/n.sum(),points=int(n.sum()))
ci = {a+' minus '+b:np.percentile(samples[a]-samples[b],[2.5,97.5]).tolist()
      for a,b in [('child0','parent'),('child8','child0'),('child0','init'),('child0','H1'),('child8','H1'),('child8','parent8'),('parent8','parent')]}
if recursive:
    for a,b in [('joint','child8'),('joint','joint_base'),('loop16','joint'),('recurse8','joint'),('recurse8','loop16'),('recurse8','H1'),('joint','H1')]:
        ci[a+' minus '+b] = np.percentile(samples[a]-samples[b],[2.5,97.5]).tolist()
if fine:
    for a,b in [('recurse8','Fine'),('recurse8Fine','recurse8'),('recurse8Fine','H3Fine'),('recurse8Fine','Fine')]:
        ci[a+' minus '+b] = np.percentile(samples[a]-samples[b],[2.5,97.5]).tolist()
if budget:
    for a,b in [('strong','random'),('weak','random'),('strong','recurse8'),('weak','recurse8')]:
        ci[a+' minus '+b] = np.percentile(samples[a]-samples[b],[2.5,97.5]).tolist()
print(json.dumps(results))
print(ci)
Path('fine.json' if fine else 'recursive.json' if recursive else 'p1.json').write_text(json.dumps(dict(dev240=results,paired_auc20_ci=ci),indent=2))
