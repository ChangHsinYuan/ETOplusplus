from pathlib import Path
import json,csv,numpy as np
from collections import defaultdict
r=defaultdict(dict)
for kind in ['basic','explicit','withfine','tree31','more','repeat','point']:
    for path in Path('.').glob(kind+'_*.csv'):
        for i,key,*row in csv.reader(path.open()):
            assert int(i) not in r[key]
            r[key][int(i)]=list(map(float,row))
def auc(x,t):
    return (np.maximum(0,t-x).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t)
boot=np.random.default_rng(1219).integers(240,size=(2000,240))
res={}
samples={}
for key in sorted(r):
    if len(r[key])!=240:continue
    x,n,p,u,e=np.array([r[key][i] for i in range(240)]).T
    assert not np.isnan(x).any() and n.sum()==294415
    res[key]=[auc(x,t) for t in (5,10,20)]+[p.sum()*100/n.sum(),u.sum()*100/n.sum()]
    samples[key]=auc(x[boot],20)
    print(key,round(res[key][2],2),round(res[key][3],2))
for k in res:
    ref='warp31_1'
    for s in [31,32,33]:
        if str(s) in k:ref=f'warp{s}_1'
    res[k]+=np.percentile(samples[k]-samples[ref],[2.5,97.5]).tolist()
Path('metrics.json').write_text(json.dumps(res,indent=2))

