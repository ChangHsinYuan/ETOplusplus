"""E3. Numbers in a schedule are pass counts at 32, 16 and 8 pixels."""
from eval_axis import *
from collections import defaultdict
@torch.no_grad()
def job(j):
    ids,a,m,g,b=raw('val',j)
    ii,mm,gg,f,k=torch.load(f'val{j}.pt',weights_only=True)
    assert torch.equal(ids,ii) and torch.equal(m,mm) and torch.equal(g,gg)
    batch=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
    assert list(batch['pair_key'])==list(k)==list(b['keys'])
    # Four children per root, row-major, then four leaves per child.
    aa=[a];ix=[ids];uv=q.clone()
    path=torch.zeros(16,dtype=torch.long)
    for _ in range(2):
        quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
        path=4*path+quad
        uv=2*uv-corners[quad]
        aa.append((aa[-1][:,None]@children).flatten(0,1))
        ix.append(ix[-1].repeat_interleave(4))
    assert torch.equal(path.sort().values,torch.arange(16))
    for seed in [31,32,33]:
        net=trained('mix',seed)
        cache={}
        timing={}
        def run(key):
            if key in cache:return cache[key]
            level=len(key)-1
            if key[-1]=='1':
                h=m if not level else (run(key[:-1])[:,None]@children).flatten(0,1)
            else:
                h=run(key[:-1]+str(int(key[-1])-1))
            start=time.perf_counter()
            x=f if key=='1' else encode(b['img'],ix[level],aa[level],h)
            y=h@next(loop(net,x,'once',1))
            assert y.isfinite().all()
            timing[key]=[len(h),time.perf_counter()-start]
            cache[key]=y
            return y
        out={}
        for name in ['111','211','121','112','222','333']:
            h=run(name).view(-1,16,3,3)[:,path]
            out[name]=project(h,uv[None,:,None,:]).squeeze(-2)
        # Budget replay: allocate one extra pass per root or four per root.
        for rep in range(3):
            rng=torch.Generator().manual_seed(12200+rep*60+j)
            mid=torch.randint(4,(len(ids),1),generator=rng)
            leaf=torch.randint(16,(len(ids),1),generator=rng)
            four=torch.rand(len(ids),16,generator=rng).argsort(1)[:,:4]
            for n,mask,src in [('mid',path//4==mid,'121'),('leaf',path==leaf,'112'),
                               ('four',(path[None,:,None]==four[:,None]).any(-1),'112')]:
                out[n+str(rep)]=torch.where(mask[...,None],out[src],out['111'])
        file=Path(f'e3/s{seed}_{j}.csv')
        with file.with_suffix('.tmp').open('w') as stream:
            score(csv.writer(stream),j,batch,ids,g,out)
        torch.save((ids,out,g),file.with_suffix('.pt'))
        file.with_suffix('.json').write_text(json.dumps(timing))
        file.with_suffix('.tmp').replace(file)
        print(j,seed,flush=True)
if __name__=='__main__':
    import multiprocessing as mp
    with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
        list(pool.imap_unordered(job,range(60)))
