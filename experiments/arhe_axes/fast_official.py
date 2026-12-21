"""Frozen official ETO, optional actually executed root routing."""
from diagnose_holdout import *
from route_data import descend,input_features,COST
from route_policy import allocate
from local_gpu import LocalGPU

@torch.no_grad()
def run(rank,shards,limit,benchmark=False):
    import os
    n=int(os.environ.get('ARHE_BATCH','4'))
    torch.set_num_threads(2)
    if benchmark:
        import os
        os.environ.setdefault('CUDA_VISIBLE_DEVICES','1')
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ds=dataset()
    cv2.imread=capture
    fn=torchvision.models.resnet18
    with patch.object(torchvision.models,'resnet18',lambda pretrained=True:fn(weights=None)):
        fine=layer.SuperGlue_new()
    fine.load_state_dict({k[7:]:v for k,v in torch.load(FINE,map_location='cpu',weights_only=False).items()})
    fine.to(device).eval()
    local_gpu=LocalGPU(device,trained('mix',31)[0])
    saved=torch.load('e4/router.pt',weights_only=True)
    mean,scale=saved['mean'],saved['scale']
    router=nn.Sequential(nn.Linear(mean.numel(),48),nn.GELU(),nn.Linear(48,4))
    router.load_state_dict(saved['model'])
    router.eval()
    path=Path('fast')/f'{"bench" if benchmark else "official"}{rank}.csv'
    with path.open('w') as stream:
        for j in range(rank,limit,shards):
            b,img=coll([ds[i] for i in range(j*n,j*n+n)])
            rgb=torch.cat([b['image0'],b['image1']]).float()/255
            im=((rgb-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]).to(device)
            packed=local_gpu.pack(img)
            predictions={}
            init_records={}
            for method in (('direct','111','211','route')):
                state={}
                def hook(mod,args,out):
                    h=out[2][-1]['H_matrix'].detach()
                    c=out[2][-1]['confidence'].detach().flatten()
                    ids=(c>.4).nonzero().flatten()
                    state['ids']=ids
                    state['h']=h
                    state['cost']=0
                    if method=='direct':return
                    a=local_gpu.frames(torch.stack([ids%20,ids//20%15],1)*32+16,16)
                    m=h[:,:,:,4].reshape(-1,3,3)[ids]@a
                    f=local_gpu.encode(packed,ids,a,m)
                    first=local_gpu.apply(m,f)
                    if method=='route':
                        gain=F.pad(router((input_features(m.cpu(),first.cpu(),f.cpu(),c[ids].cpu())-mean)/scale),(1,0)).numpy()
                        action=np.zeros(len(ids),dtype=np.int64)
                        for i in range(n):
                            take=np.where(ids.cpu().numpy()//300==i)[0]
                            action[take]=allocate(gain[take],8)
                    else:action=np.full(len(ids),2 if method=='111' else 3)
                    coords=local_gpu.project(first,local_gpu.q)
                    for k in (1,2,3,4):
                        take=torch.from_numpy(np.flatnonzero(action==k)).to(device)
                        if not len(take):continue
                        h=first[take]
                        if k in (1,3,4):h=local_gpu.update(packed,ids[take],a[take],h)
                        coords[take]=local_gpu.project(h,local_gpu.q) if k==1 else local_gpu.descend(packed,ids[take],a[take],h,2 if k==4 else 1)
                    state['coords']=coords
                    state['cost']=int(COST[action].sum())
                orig=layer.project_function
                def custom(*args):
                    z,grid0=orig(*args)
                    if method!='direct':
                        idx=state['ids'].to(device)
                        coords=state['coords'].to(device)
                        for row in range(4):
                            for col in range(4):
                                z[idx//300,idx%300//20*16+row*4+2,idx%20*16+col*4+2,4,:2]=coords[:,row*4+col]
                    return z,grid0
                if benchmark and method=='direct':
                    torch.cuda.synchronize()
                    tick=time.perf_counter()
                    v=fine(im,True)
                    torch.cuda.synchronize()
                    print(json.dumps(dict(batch=j,method=method,device=str(device),
                                          sec=time.perf_counter()-tick,roots=0,windows=0)),flush=True)
                    continue
                hd=fine.gnn.register_forward_hook(hook)
                if device.type=='cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                tick=time.perf_counter()
                if device.type=='cpu':
                    with patch.object(torch.cuda,'synchronize'),patch.object(layer,'project_function',custom):v=fine(im,True)[0][-1]
                else:
                    with patch.object(layer,'project_function',custom):v=fine(im,True)[0][-1]
                    torch.cuda.synchronize()
                elapsed=time.perf_counter()-tick
                hd.remove()
                ids=state['ids'].cpu()
                x=v['mkpts0_f'].cpu()
                cell=(v['b_ids'].cpu()*300+x[:,1]//32*20+x[:,0]//32).long()
                sid=(x[:,1]%32//8*4+x[:,0]%32//8).long()
                order_query=(cell*16+sid).argsort()
                assert torch.equal(x[order_query].reshape(-1,16,2),project(transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16),q))
                if not init_records:init_records=state
                else:assert torch.equal(ids,init_records['ids'].cpu()) and torch.equal(state['h'],init_records['h'])
                predictions[method]=v['mkpts1_f'].cpu()[order_query].reshape(-1,16,2)
                print(json.dumps(dict(batch=j,method=method,device=str(device),sec=elapsed,roots=len(ids),windows=state['cost'],peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None)),flush=True)
            if benchmark:continue
            g=t.make_subpoint_labels(b)[...,:2].reshape(4,15,4,20,4,2).transpose(2,3).reshape(-1,16,2)[ids]
            score(csv.writer(stream),j,b,ids,g,predictions)
            stream.flush()
if __name__=='__main__':run(*map(int,sys.argv[2:5]),benchmark=len(sys.argv)>5)
