"""Matched-budget continuation. Train cache only, frozen 211 priors."""
from eval_axis import *
import data as md
from functools import partial
import multiprocessing as mp

folder=Path('retrain')
q8=(grid(4)*2+1)/4-1
assert 'train128' in manifest

def split(a,h,ids):
    return ((a[:,None]@children).flatten(0,1),
            (h[:,None]@children).flatten(0,1),ids.repeat_interleave(4))

@torch.no_grad()
def cache(j):
    torch.set_num_threads(1)
    ds=md.MegaDepthStage1('train',128,seed=400006)
    dense_batch=torch.utils.data.default_collate([ds[k] for k in range(j*4,j*4+4)])
    ids,a,h,g,b=raw('train',j)
    assert list(dense_batch['pair_key'])==list(b['keys'])
    dense=md._diagnostic_labels(dense_batch,2,1)[...,:2]
    audit=dense[:,2::4,2::4].reshape(4,15,4,20,4,2).transpose(2,3).reshape(-1,16,2)[ids]
    assert torch.allclose(audit,g,atol=.001)
    _,_,_,x,_=torch.load(f'train{j}.pt',weights_only=True)
    net=trained('mix',31)
    data=[(h,g,x)]
    def update(m,z):return m@next(loop(net,z,'once',1))
    h=update(h,x)
    h=update(h,encode(b['img'],ids,a,h))
    a,h,ic=split(a,h,ids)
    z=encode(b['img'],ic,a,h)
    data.append((h,g[:,order].reshape(-1,4,2),z))
    a,h,ic=split(a,update(h,z),ic)
    z=encode(b['img'],ic,a,h)
    cx=(a[:,0,2].long()-4)//2
    cy=(a[:,1,2].long()-4)//2
    offset=grid(4).long()
    y=dense[ic[:,None]//300,cy[:,None]+offset[:,1],cx[:,None]+offset[:,0]]
    data.append((h,y,z))
    selected=[]
    for stage,(m,y,f) in enumerate(data):
        valid=y[...,0]>=0
        ok=valid.sum(1)>=(4 if stage==2 else 2)
        if stage==2:
            # Require a rank-8 projective design, excluding collinear configurations.
            p=F.pad(q8,(0,1),value=1).expand(len(y),-1,-1)
            zero=torch.zeros_like(p)
            # Normalize target coordinates relative to the center without moving each sample.
            center=project(m,torch.zeros(1,2))
            u,v=torch.where(valid[...,None],(y-center)/8,0).unbind(-1)
            matrix=torch.cat([torch.cat([p,zero,-u[...,None]*p[...,:2]],-1),
                              torch.cat([zero,p,-v[...,None]*p[...,:2]],-1)],1)
            ok &= torch.linalg.matrix_rank(matrix*valid.repeat(1,2)[...,None])==8
        selected.append((m[ok],y[ok],f[ok]))
    torch.save(selected,folder/f'train{j}.tmp')
    (folder/f'train{j}.tmp').replace(folder/f'train{j}.pt')
    print(j,*[len(v[0]) for v in selected],flush=True)

def fit(seed,policy):
    torch.set_num_threads(1)
    net=trained('mix',seed).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    parts=[[] for _ in range(3)]
    for j in range(32):
        for i,row in enumerate(torch.load(folder/f'train{j}.pt',weights_only=True)):
            parts[i].append(row)
    pools=[tuple(map(torch.cat,zip(*p))) for p in parts]
    gen=[torch.Generator().manual_seed(seed+333*i) for i in range(3)]
    for ep in range(12):
        logs=[]
        for _ in range(87):
            losses=[]
            for slot,stage in enumerate((0,1,1 if policy=='control' else 2)):
                m,g,x=pools[stage]
                ii=torch.randint(len(m),(64,),generator=gen[slot])
                v=g[ii,:,0]>=0
                pts=(q,local[0],q8)[stage]
                errors=(project(m[ii]@next(loop(net,x[ii],'once',1)),pts)-g[ii]).norm(dim=-1)
                losses.append(((errors.clamp_max(16)*v).sum(-1)/v.sum(1)).mean())
            loss=torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            logs.append([float(v.detach()) for v in losses])
        print(ep+1,*np.mean(logs,axis=0),flush=True)
        torch.save(net.state_dict(),folder/f'{policy}{seed}_e{ep+1}.pt')
if __name__=='__main__':
    if sys.argv[2]=='cache':
        with mp.get_context('fork').Pool(16) as p:list(p.imap_unordered(cache,range(32)))
    else:
        fit(int(sys.argv[3]),sys.argv[2])
