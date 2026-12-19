from p1 import *
import collections
torch.set_num_threads(1)
rows=collections.defaultdict(dict)
tim=collections.defaultdict(list)
for r in range(12):
    for i,key,*v in csv.reader(open(f'pad{r}.csv')):
        rows[key][int(i)]=list(map(float,v))
    for line in open(f'pad{r}.log'):
        i,name,n,t=line.split()
        tim[name].append(float(t))
assert len(rows)==10 and all(len(x)==240 for x in rows.values())
stats=collections.defaultdict(list)
choices={}
for j in range(60):
    ids,g,out,cfg,src,dst=torch.load(f'cache/pad{j}.pt',weights_only=True)
    def group(x):
        return x[:,order].reshape(-1,4,2)
    y=group(g)
    v=y[...,0]>=0
    e={k:(group(p)-y).norm(dim=-1) for k,p in out.items()}
    inside={}
    for name,(scale,w) in cfg.items():
        inside[name]=project(torch.linalg.inv(w),y).abs().amax(-1)<=1
        stats[name].append(torch.stack([e[name][v],inside[name][v],torch.tensor([5,3,3,3]).expand_as(v)[v]],1))
    for tag,a,b in [('recover','tight','T8'),('context','S0','S8'),('hurt','S0','S8')]:
        diff=e[a]-e[b]
        if tag=='hurt':diff=-diff
        ok=v & inside[b] & (e[a]<8) & (e[b]<8) & (diff>.6)
        if tag=='recover':ok &= ~inside[a]
        else:ok &= (torch.arange(4)>0)
        if tag not in choices and ok.any():
            i,q=divmod(int(diff.masked_fill(~ok,-100).argmax()),4)
            choices[tag]=(j,i,q,a,b)
print(choices)
for tag,(j,i,q,a,b) in choices.items():
    ids,g,out,cfg,src,dst=torch.load(f'cache/pad{j}.pt',weights_only=True)
    data=torch.load(root/f'val{j:03}.pt',weights_only=True)
    ident=ids[i//4].repeat(2)
    frames=torch.stack([src[i]@torch.diag(torch.tensor([cfg[k][0],cfg[k][0],1.])) for k in (a,b)])
    windows=torch.stack([cfg[k][1][i] for k in (a,b)])
    pred=torch.stack([group(out[k])[i,q] for k in (a,b)])
    gt=group(g)[i,q]
    loc=project(src[i],local[0,q:q+1])
    np.savez('example_'+tag+'.npz',src=sample(data['img'],ident,0,frames),dst=sample(data['img'],ident,1,windows),
        pt=project(torch.linalg.inv(frames),loc)[:,0],xy=project(torch.linalg.inv(windows),torch.stack([gt,*pred])),
        err=(pred-gt).norm(dim=1),side=windows[:,0,0]*2,pair=data['keys'][int(ident[0])//300],cell=int(ident[0]%300),sub=i%4,q=q)
def auc(x,t):
    return (np.maximum(0,t-x).sum(-1)+.5*np.where(x<t,x,0).max(-1))*100/(x.shape[-1]*t)
boot=np.random.default_rng(1219).integers(240,size=(2000,240))
samples={}
result={}
for name in sorted(rows):
    arr=np.array([rows[name][i] for i in range(240)])
    x=arr[:,0]
    samples[name]=auc(x[boot],20)
    e,c,d=torch.cat(stats[name]).T
    assert len(e)==294415 and (e<1).sum()==arr[:,2].sum()
    result[name]=dict(auc=[auc(x,t) for t in (5,10,20)],ms=sum(tim[name])*1000/240,
      coverage=100*c.double().mean().item(),p1=100*(e<1).double().mean().item(),
      edge=100*(e[d==3]<1).double().mean().item(),inner=100*(e[d==5]<1).double().mean().item(),
      counts=[int((d==3).sum()),int((d==5).sum())],outside=int((c==0).sum()))
    print(name,*[round(z,2) for z in [auc(x,20),result[name]['coverage'],result[name]['p1'],result[name]['edge'],result[name]['inner']]])
for name in rows:
    ref='S0' if name.startswith('S') else 'T8'
    result[name]['vs_'+ref]=np.percentile(samples[name]-samples[ref],[2.5,97.5]).tolist()
Path('padding.json').write_text(json.dumps(result,indent=2))
