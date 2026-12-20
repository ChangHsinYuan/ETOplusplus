"""Aggregate 3 checkpoints and random policies without treating repeats as new pairs."""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np

def auc(x,t):
    return ((np.maximum(t-x,0).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t))

def main():
    root=Path('e3')
    reference={}
    for file in Path('.').glob('more_*.csv'):
        for i,name,*v in csv.reader(file.open()):
            reference[(name,int(i))]=np.array(v,float)
    rows=defaultdict(dict)
    costs=defaultdict(list)
    for seed in [31,32,33]:
        for j in range(60):
            file=root/f's{seed}_{j}.csv'
            for i,n,*v in csv.reader(file.open()):
                i=int(i)
                assert i//4==j and (seed,i) not in rows[n]
                r=np.array(v,float)
                ref=reference[(f'mix{seed}_8',i)]
                assert r[1]==ref[1] and not np.isnan(r).any()
                if n=='111':assert np.allclose(r,ref,atol=.0001),(i,r,ref)
                rows[n][seed,i]=r
            for n,(num,t) in json.loads(file.with_suffix('.json').read_text()).items():
                costs[n].append((num,t))
    assert len(rows)==15 and all(len(r)==720 for r in rows.values())
    boot=np.random.default_rng(312).integers(240,size=(2000,240))
    entries={}
    samples={}
    paths={'111':21,'211':22,'121':25,'112':37,'222':42,'333':63,'mid':22,'leaf':22,'four':25}
    for key,cost in paths.items():
        names=[key] if key in rows else [key+str(i) for i in range(3)]
        z=np.array([[[rows[n][s,i] for i in range(240)] for s in [31,32,33]] for n in names])
        x=z[:,:,:,0]
        count=z[:,:,:,1].sum(2)
        assert (count==294415).all()
        per_seed=auc(x,20).mean(0)
        samples[key]=np.mean([auc(a[boot],20) for a in x.reshape(-1,240)],axis=0)
        entries[key]=dict(calls=cost,auc=[float(auc(x,t).mean()) for t in [5,10,20]],
                         by_seed=per_seed.tolist(),p1=float((100*z[:,:,:,2].sum(2)/count).mean()),
                         p3=float((100*z[:,:,:,3].sum(2)/count).mean()))
        if key.isdigit():
            prefix=[key[:l]+str(r) for l in range(3) for r in range(1,int(key[l])+1)]
            total=np.concatenate([np.array(costs[p]) for p in prefix])
            assert total[:,0].sum()==cost*32067*3
            entries[key]['ms_without_first_features']=float(total[:,1].sum()*1000/720)
        print(key,*(round(i,3) for i in entries[key]['auc']),round(entries[key]['p1'],2),per_seed.round(2))
    compare={}
    for a,b in [(k,'111') for k in paths if k!='111']+[('211','mid'),('211','leaf'),('mid','leaf'),('121','four'),('333','222')]:
        diff=entries[a]['auc'][2]-entries[b]['auc'][2]
        compare[a+'-'+b]=[float(diff),*np.percentile(samples[a]-samples[b],[2.5,97.5]).tolist()]
        print(a,b,np.round(compare[a+'-'+b],2))
    (root/'results.json').write_text(json.dumps(dict(paths=entries,paired=compare),indent=2))
if __name__=='__main__':
    main()
