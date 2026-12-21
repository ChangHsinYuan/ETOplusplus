from retrain import *
import time
seed=int(sys.argv[2]) if len(sys.argv)>2 else 31
run_dir=Path('unroll_full')
half=len(sys.argv)>3 and sys.argv[3]=='half'
outdir=run_dir/(f'half{seed}' if half else str(seed))
outdir.mkdir(exist_ok=True)
@torch.no_grad()
def job(j):
    torch.set_num_threads(1)
    ids,a,h,g,b=raw('val',j)
    _,_,_,f,keys=torch.load(f'val{j}.pt',weights_only=True)
    metadata=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
    assert list(keys)==list(metadata['pair_key'])==list(b['keys'])
    if half:
        b['img']=[[torch.from_numpy(cv2.resize(image.numpy(),None,fx=.5,fy=.5,
                                                interpolation=cv2.INTER_AREA)) for image in pair]
                  for pair in b['img']]
        f=encode(b['img'],ids,a,h)
    path=torch.tensor([0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15])
    out={}
    for policy in (('fixed','online','old') if half else ('fixed','online')):
        net=make('once')
        checkpoint=Path(f'mix{seed}.pt') if policy=='old' else run_dir/f'{policy}{seed}_e12.pt'
        net.load_state_dict(torch.load(checkpoint,weights_only=True))
        m=h
        uv=q.clone()
        aa,ii=a,ids
        idx=torch.zeros(16,dtype=torch.long)
        for stage in (32,32,16,8):
            if stage!=32:
                quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
                uv=2*uv-corners[quad]
                idx=idx*4+quad
                aa,m,ii=split(aa,m,ii)
            x=f if stage==32 and policy+'first' not in out else encode(b['img'],ii,aa,m)
            m=m@next(loop(net,x,'once',1))
            if stage==32 and policy+'first' not in out:
                out[policy+'first']=project(m,q)
                continue
            prefix=policy+str(stage)
            out[prefix]=project(m.reshape(len(ids),-1,3,3)[:,idx],uv[None,:,None,:]).squeeze(-2)
        assert torch.equal(idx,path)
    if not half:
        ii,old,gg=torch.load(f'e3/s{seed}_{j}.pt',weights_only=True)
        assert torch.equal(ii,ids) and torch.equal(gg,g)
        out['old']=old['211']
    with (outdir/f'val{j}.tmp').open('w') as fcsv:score(csv.writer(fcsv),j,metadata,ids,g,out)
    (outdir/f'val{j}.tmp').replace(outdir/f'val{j}.csv')
    endpoints={k:out[k+'8'] for k in ('fixed','online','old') if k+'8' in out}
    torch.save((ids,endpoints,g),outdir/f'val{j}.pt')
    print(j,flush=True)
if __name__=='__main__':
    with mp.get_context('fork').Pool(8 if half else 12) as p:list(p.imap_unordered(job,range(60)))

