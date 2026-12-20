from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np

ROOT=Path('e4')
def auc(x,t):
    return (np.maximum(t-x,0).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t)

def read(paths, include=None):
    r=defaultdict(dict)
    for path in paths:
        for i,k,*v in csv.reader(path.open()):
            if include is not None and k not in include:continue
            assert int(i) not in r[k]
            r[k][int(i)]=list(map(float,v))
    assert all(set(v)==set(range(240)) for v in r.values())
    return {k:np.array([v[i] for i in range(240)]) for k,v in r.items()}

def summarise(z):
    assert (z[...,1].sum(-1)==294415).all() and not np.isnan(z).any()
    x=z[...,0]
    return dict(auc=[float(auc(x,t).mean()) for t in (5,10,20)],
        p1=float((100*z[...,2].sum(-1)/z[...,1].sum(-1)).mean()),
        p3=float((100*z[...,3].sum(-1)/z[...,1].sum(-1)).mean()),
        by_seed=auc(x,20).mean(0).tolist() if x.ndim==3 else auc(x,20).tolist())

BOOT=np.random.default_rng(411).integers(240,size=(2000,240))
def compare(z,ref):
    x=z[...,0]
    y=ref[...,0]
    assert np.array_equal(z[...,1].reshape(-1,240)[0],ref[...,1].reshape(-1,240)[0])
    diff=auc(x[...,BOOT],20).reshape(-1,len(BOOT)).mean(0)-auc(y[...,BOOT],20).reshape(-1,len(BOOT)).mean(0)
    return [float(auc(x,20).mean()-auc(y,20).mean()),*np.percentile(diff,[2.5,97.5]).tolist()]

def fine():
    z=read([*sorted(ROOT.glob('fine[0-9]*.csv')),*sorted(ROOT.glob('finebase*.csv'))],{'DirectFine','211Fine','222Fine'})
    assert set(z)=={'DirectFine','211Fine','222Fine'}
    hist=read(sorted(Path('../arhe_clean18').glob('fine[0-9].csv')))['Fine']
    assert np.allclose(hist,z['DirectFine'],atol=.0001)
    result={key:summarise(value) for key,value in z.items()}
    gaps={key:compare(z[key],z['DirectFine']) for key in ('211Fine','222Fine')}
    extra=read(sorted(ROOT.glob('finerepeat*.csv')))
    assert set(extra)=={f'{name}_{s}Fine' for name in ('211','222') for s in (32,33)}
    for key in ('211','222'):
        stack=np.stack([z[key+'Fine'],*[extra[f'{key}_{s}Fine'] for s in (32,33)]])
        result[key+'Fine']=summarise(stack)
        gaps[key+'Fine']=compare(stack,z['DirectFine'])
    route_files=sorted(ROOT.glob('learnfine*.csv'))
    if route_files:
        ra=read(route_files)
        for budget in (8,22):
            stack=np.stack([ra[f'learned{budget}_{seed}Fine'] for seed in (31,32,33)])
            result[f'learned{budget}Fine']=summarise(stack)
            gaps[f'learned{budget}Fine']=compare(stack,z['DirectFine'])
        fixed=np.stack([z['211Fine'],*[extra[f'211_{s}Fine'] for s in (32,33)]])
        for budget in (8,22):
            stack=np.stack([ra[f'learned{budget}_{seed}Fine'] for seed in (31,32,33)])
            gaps[f'learned{budget}Fine-vs-211Fine']=compare(stack,fixed)
    # Compare the exact no-Fine outputs from the same checkpoint.
    raw=[read(sorted(ROOT.parent.glob(f'e3/s{seed}_*.csv'))) for seed in (31,32,33)]
    coarse=read(sorted(ROOT.parent.glob('basic_*.csv')),{'raw'})['raw']
    result['DirectCoarse']=summarise(coarse)
    coarse_gaps={}
    for key in ('211','222'):
        stack=np.stack([v[key] for v in raw])
        coarse_gaps[key]=compare(stack,coarse)
        result[key]=summarise(stack)
        gaps[key]=compare(stack,z['DirectFine'])
    (ROOT/'fine.json').write_text(json.dumps(dict(metrics=result,paired_vs_direct=gaps,paired_vs_coarse=coarse_gaps),indent=2))
    print(result,gaps)

def routing():
    runs=[read(sorted(ROOT.glob(f'route{s}_*.csv'))) for s in (31,32,33)]
    stats=defaultdict(list)
    for seed in (31,32,33):
        costs=defaultdict(list)
        for _,name,n,*v in (row for f in ROOT.glob(f'cost{seed}_*.csv') for row in csv.reader(f.open())):
            assert int(n)==sum(map(int,v))
            costs[name].append(np.array(v,int))
        for name,z in costs.items():
            assert len(z)==240
            arr=np.array(z)
            assert arr.sum()==32067
            stats[name].append(arr)
    for budget in (8,22):
        learned=np.array(stats[f'learned{budget}'])
        for rep in range(3):
            assert np.array_equal(learned,np.array(stats[f'random{budget}_{rep}']))
    z={n:np.stack([run[n] for run in runs]) for n in runs[0]}
    for budget in (8,22):
        z[f'random{budget}']=np.stack([z.pop(f'random{budget}_{i}') for i in range(3)])
    out={n:summarise(r) for n,r in z.items()}
    for n,v in out.items():
        if n in ('stop','loop','recurse','recurse_loop','deep'):
            v['calls']={'stop':1,'loop':2,'recurse':21,'recurse_loop':22,'deep':42}[n]
        else:
            a=np.array(stats[n if not n.startswith('random') else n+'_0']).sum((0,1))
            v['calls']=float(a@np.array([1,2,21,22,42])/a.sum())
            v['action_fraction']=(a/a.sum()).tolist()
    gaps={}
    for budget in (8,22):
        for a,b in [('oracle','learned'),('learned','random'),('oracle','random')]:
            gaps[f'{a}{budget}-{b}{budget}']=compare(z[f'{a}{budget}'],z[f'{b}{budget}'])
    for n in ('recurse','recurse_loop','deep'):
        old=json.loads(Path('e3/results.json').read_text())['paths'][{'recurse':'111','recurse_loop':'211','deep':'222'}[n]]
        assert np.allclose(old['by_seed'],out[n]['by_seed'])
    print(out,gaps)
    (ROOT/'route.json').write_text(json.dumps(dict(metrics=out,paired=gaps),indent=2))

if __name__=='__main__':
    import sys
    {'fine':fine,'route':routing}[sys.argv[1]]()
