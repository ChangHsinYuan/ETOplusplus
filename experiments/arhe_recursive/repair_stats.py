from repair import *
from collections import defaultdict
r=defaultdict(dict)
for i in range(16):
    for j,n,*v in csv.reader(open(f'recovery/eval{i}.csv')):
        r[n][int(j)]=list(map(float,v))
for i in range(16):
    for j,n,*v in csv.reader(open(f'recovery/check{i}.csv')):
        r[n][int(j)]=list(map(float,v))
assert len(r)==23 and all(len(a)==240 for a in r.values())
def auc(x,t):
    return (np.maximum(0,t-x).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t)
boot=np.random.default_rng(1219).integers(240,size=(2000,240))
res={}
s={}
for n in r:
    a,c,p,q,e=np.array([r[n][i] for i in range(240)]).T
    assert c.sum()==294415 and not np.isnan(a).any()
    s[n]=auc(a[boot],20)
    res[n]=dict(auc=[auc(a,t) for t in [5,10,20]],px=p.sum()*100/c.sum(),px3=q.sum()*100/c.sum(),capped=e.sum()/c.sum(),h1=0,h3=0,lost=0,gained=0)
for j in range(60):
    ids,g,out,cfg,src,dst=torch.load(f'cache/pad{j}.pt',weights_only=True)
    p=torch.load(f'recovery/pred{j}.pt',weights_only=True)
    p.update(torch.load(f'recovery/checkpred{j}.pt',weights_only=True))
    cols=torch.arange(16)
    w=cfg['tight'][1][torch.arange(len(ids))[:,None]*4+cols%4//2+cols//8*2]
    d=(g-w[...,:2,2]).abs().amax(-1)
    valid=g[...,0]>=0
    hard=(d>w[...,0,0]) & (d<=w[...,0,0]*1.5+8)&valid
    for n,x in p.items():
        e=(x-g).norm(dim=-1)
        a=(p['base_half' if n.endswith('_half') else 'base']-g).norm(dim=-1)
        res[n]['h1']+=int((hard&(e<1)).sum())
        res[n]['h3']+=int((hard&(e<3)).sum())
        res[n]['lost']+=int(((e>=1)&(a<1)&valid).sum())
        res[n]['gained']+=int(((e<1)&(a>=1)&valid).sum())
assert res['base']['h1']==2 and res['base']['h3']==1118
for n,v in res.items():
    ref={'context':'window','search':'window','all':'window','split':'transfer','range':'transfer','resolution':'transfer','resolution_half':'transfer_half','transfer':'same'}.get(n,'base_half' if n.endswith('_half') else 'base')
    v['ref']=ref
    v['ci']=np.percentile(s[n]-s[ref],[2.5,97.5]).tolist()
    print(n,*(round(x,2) for x in [v['auc'][2],v['px'],v['h1'],v['h3'],*v['ci']]))
Path('repair.json').write_text(json.dumps(res,indent=2))
