"""Matched pilot: vary observation geometry while keeping the update loss fixed."""
from retrain import *

def zerosafe_loss(pred,labels):
    ok=labels[...,0]>=0
    return ((pred-labels).norm(dim=-1).clamp_max(16)[ok]).mean() if ok.any() else pred.sum()*0

def training_batch(j):
    ds=md.MegaDepthStage1('train',128,seed=400006)
    d=torch.utils.data.default_collate([ds[k] for k in range(j*4,j*4+4)])
    ids,a,h,g,b=raw('train',j)
    assert list(d['pair_key'])==list(b['keys'])
    gt=md._diagnostic_labels(d,2,1)[...,:2]
    return ids,a,h,g,b,gt

def fit(mode):
    torch.manual_seed(864)
    torch.set_num_threads(1)
    net=trained('mix',31).train()
    ref=trained('mix',31)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    limits=[j for j in range(32)]
    for j in limits:
        ids,a,h,y,b,dense=training_batch(j)
        cand=((y[...,0]>=0).sum(1)>=8).nonzero().flatten()
        if not len(cand):continue
        ix=cand[torch.randperm(len(cand))[:8]]
        ids,a,h,y=ids[ix],a[ix],h[ix],y[ix]
        prior=h.detach()
        path=torch.zeros(16,dtype=torch.long)
        uv=q.clone()
        losses=[]
        coverage=[]
        for step in range(4):
            if step>=2:
                quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
                path=path*4+quad
                uv=2*uv-corners[quad]
                old_ids,old_a=ids,a
                a,h,ids=split(a,h,ids)
                _,prior,_=split(old_a,prior,old_ids)
            with torch.no_grad():
                obs=h.detach() if mode=='online' else prior
                x=encode(b['img'],ids,a,obs)
                if mode=='fixed':prior=prior@next(loop(ref,x,'once',1))
                if step==3:
                    center=(a[:,:2,2].long()-4)//2
                    offset=grid(4).long()
                    labels=dense[ids[:,None]//300,center[:,1,None]+offset[:,1],center[:,0,None]+offset[:,0]]
                    valid=labels[...,0]>=0
                    pts=F.pad(q8,(0,1),value=1).expand(len(labels),-1,-1)
                    u,v=((labels-project(obs,torch.zeros(1,2)))/8).masked_fill(~valid[...,None],0).unbind(-1)
                    zz=torch.zeros_like(pts)
                    mat=torch.cat([torch.cat([pts,zz,-u[...,None]*pts[...,:2]],-1),
                                  torch.cat([zz,pts,-v[...,None]*pts[...,:2]],-1)],1)
                    valid_root=(valid.sum(1)>=4)&(torch.linalg.matrix_rank(mat*valid.repeat(1,2)[...,None])==8)
                    coverage.append(int(valid_root.sum()))
            h=h@next(loop(net,x,'once',1))
            if step<3:
                p=project(h.view(len(y),-1,3,3)[:,path],uv[None,:,None,:]).squeeze(-2)
                losses.append(zerosafe_loss(p,y))
            else:
                losses.append(zerosafe_loss(project(h[valid_root],q8),labels[valid_root]))
        opt.zero_grad()
        torch.stack(losses).mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        print(j,len(y),*coverage,*[float(l.detach()) for l in losses],flush=True)
    torch.save(net.state_dict(),folder/f'unroll_{mode}31.pt')
if __name__=='__main__':fit(sys.argv[2])
