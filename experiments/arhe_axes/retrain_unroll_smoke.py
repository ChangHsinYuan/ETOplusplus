"""On-policy 211 smoke run. This checks gradients and moving crops, not efficacy."""
from retrain import *

def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(846)
    net=trained('mix',31).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    for j in (0,7,19,31):
        ids,a,h,g,b=raw('train',j)
        _,_,_,x,_=torch.load(f'train{j}.pt',weights_only=True)
        ii=((g[...,0]>=0).sum(1)>=8).nonzero().flatten()[:8]
        ids,a,h,g,x=ids[ii],a[ii],h[ii],g[ii],x[ii]
        if not len(ids):continue
        valid=g[...,0]>=0
        uv=q.clone()
        path=torch.zeros(16,dtype=torch.long)
        logs=[]
        for stage in range(4):
            if stage>=2:
                quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
                path=path*4+quad
                uv=2*uv-corners[quad]
                a,h,ids=split(a,h,ids)
            with torch.no_grad():
                if stage:x=encode(b['img'],ids,a,h.detach())
            h=h@next(loop(net,x,'once',1))
            pred=project(h.view(len(g),-1,3,3)[:,path],uv[None,:,None,:]).squeeze(-2)
            if stage<3:
                loss=(pred-g).norm(dim=-1).clamp_max(16)[valid].mean()
                logs.append(loss)
        opt.zero_grad()
        torch.stack(logs).mean().backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        assert float(norm)>0 and torch.isfinite(h).all()
        opt.step()
        print(j,len(g),*[round(float(v.detach()),4) for v in logs],float(norm))
if __name__=='__main__':smoke()
