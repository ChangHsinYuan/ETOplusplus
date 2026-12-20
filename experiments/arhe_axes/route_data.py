"""E4 offline root routing. Each candidate uses the same original queries."""
from eval_axis import *
import multiprocessing as mp
from functools import partial
from pathlib import Path

ACTIONS = ('stop','loop','recurse','recurse_loop','deep')
COST = np.array([1,2,21,22,42])
SEEDS = (31,32,33)

def prepare(split,j,weights_seed):
    ids,a,m,g,b=raw(split,j)
    ii,mm,gg,f,k=torch.load(f'{split}{j}.pt',weights_only=True)
    assert torch.equal(ids,ii) and torch.equal(m,mm) and torch.equal(g,gg)
    model=trained('mix',weights_seed)
    images=b['img']
    first=m@next(loop(model,f,'once',1))
    x=encode(images,ids,a,first)
    second=first@next(loop(model,x,'once',1))
    return ids,a,m,g,b,f,first,x,second,model

def descend(h,ids,a,images,model,steps):
    for _ in range(2):
        ids=ids.repeat_interleave(4)
        a=(a[:,None]@children).flatten(0,1)
        h=(h[:,None]@children).flatten(0,1)
        for __ in range(steps):
            f=encode(images,ids,a,h)
            h=h@next(loop(model,f,'once',1))
    uv=q.clone()
    path=torch.zeros(16,dtype=torch.long)
    for _ in range(2):
        quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
        path=4*path+quad
        uv=2*uv-corners[quad]
    return project(h.view(-1,16,3,3)[:,path],uv[None,:,None,:]).squeeze(-2)

def input_features(m,first,f,confidence):
    d=torch.linalg.solve(m,first)
    d=(d/d[:,2:3,2:3]-torch.eye(3)).flatten(1)[:,:8]
    u=f.reshape(-1,64,3)
    return torch.cat([u.mean(1),u.std(1),u.amin(1),u.amax(1),d,confidence[:,None]],1)

@torch.no_grad()
def job(j,split):
    for seed in (31,) if split=='train' else SEEDS:
        ids,a,m,g,b,f,first,x,second,net=prepare(split,j,seed)
        stop=project(first,q)
        pred_loop=project(second,q)
        features=input_features(m,first,f,b['conf'].flatten()[ids])
        if split=='train':
            outputs=[descend(h,ids,a,b['img'],net,n) for h,n in [(first,1),(second,1),(second,2)]]
        else:
            ii,saved,gg=torch.load(f'e3/s{seed}_{j}.pt',weights_only=True)
            assert torch.equal(ids,ii) and torch.equal(g,gg)
            outputs=[saved[k] for k in ('111','211','222')]
        pred=torch.stack([stop,pred_loop,*outputs],1)
        valid=g[...,0]>=0
        errs=(pred-g[:,None]).norm(dim=-1).clamp_max(16)
        costs=(errs*valid[:,None]).sum(-1)/valid.sum(1).clamp_min(1)[:,None]
        assert torch.isfinite(pred).all() and torch.isfinite(features).all()
        p=Path(f'e4/{split}{seed}_{j}.pt')
        torch.save((ids,g,pred,features,costs,valid.sum(1),b['keys']),p.with_suffix('.tmp'))
        p.with_suffix('.tmp').replace(p)
        print(split,seed,j,len(ids))

if __name__=='__main__':
    split=sys.argv[2]
    with mp.get_context('fork').Pool(int(sys.argv[3])) as pool:
        list(pool.imap_unordered(partial(job,split=split),range(32 if split=='train' else 60)))
