from eval_axis import *
import multiprocessing as mp
@torch.no_grad()
def match(src,dst,x,y):
    offsets=grid(5)-2
    patch=grid(7)-3
    norm=torch.tensor([640,480])
    def crops(im,pts):
        return F.grid_sample(im[None,None].float(),((pts+.5)/norm*2-1)[None],
                             align_corners=False)[0,0]
    ref=crops(src,x[:,None]+patch)
    tar=crops(dst,(y[:,None,None]+offsets[None,:,None]+patch[None,None]).flatten(0,1)).view(-1,25,49)
    ref=F.normalize(ref-ref.mean(-1,keepdim=True),dim=-1)
    tar=F.normalize(tar-tar.mean(-1,keepdim=True),dim=-1)
    sim=(ref[:,None]*tar).sum(-1)
    val,k=sim.max(1)
    ix=torch.arange(len(k))
    k=torch.full_like(k,12)
    val=sim[:,12]
    loc=offsets[k].clone()
    for dim,stride in [(0,1),(1,5)]:
        prev=sim[ix,(k-stride).clamp(0,24)]
        after=sim[ix,(k+stride).clamp(0,24)]
        den=(2*val-prev-after).clamp_min(1e-6)
        loc[:,dim]+=torch.where(loc[:,dim].abs()<2,.5*(after-prev)/den,0).clamp(-.5,.5)
    keep=(val>.6)&(sim.max(1).values-val<.02)&(y[:,0]>5)&(y[:,0]<634)&(y[:,1]>5)&(y[:,1]<474)
    return y+loc*keep[:,None]
def job(j):
    torch.set_num_threads(1)
    ids,a,_,g,b=raw('val',j)
    src=project(a,q)
    metadata=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
    assert list(b['keys'])==list(metadata['pair_key'])
    with open(f'free/subpixel{j}.csv','w') as stream:
        for seed in [31,32,33]:
            ii,p,gg=torch.load(f'e3/s{seed}_{j}.pt',weights_only=True)
            assert torch.equal(ii,ids) and torch.equal(gg,g)
            out=p['222'].clone()
            t0=time.perf_counter()
            for k in range(4):
                m=ids//300==k
                frames=[torch.from_numpy(cv2.resize(x.numpy(),(640,480))) for x in b['img'][k]]
                out[m]=match(*frames,src[m].reshape(-1,2),out[m].reshape(-1,2)).view(-1,16,2)
            print(j,seed,time.perf_counter()-t0,flush=True)
            score(csv.writer(stream),j,metadata,ids,g,{f'base{seed}':p['222'],f'subpixel{seed}':out})
if __name__=='__main__':
    with mp.get_context('fork').Pool(20) as pool:list(pool.imap_unordered(job,range(60)))
