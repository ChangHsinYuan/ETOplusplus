"""Frozen 111/211 assessment on scenes absent from the local experiment manifest."""
from retrain import *
from prepare import DS,capture,coll
from loop_eval import t
import models.first_layer as layer
import torchvision
from unittest.mock import patch

CHECKPOINT=Path('/zssd/lrz/projects/matching/eto/training/runs/author_coarse_stage1_from130000_gpu45/formal/step_272000.pt')
FINE=Path('/zssd/lrz/models/ETO_open/weights/outdoor.pth')
BACKBONE=Path('/zssd/zxy/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')

def dataset():
    ds=DS('val',240,seed=85171)
    excluded={r[0] for name in ('train128','dev240','test1500') for r in manifest[name]}
    candidates=sorted(set(ds.buckets)-excluded)
    ds.scenes=tuple(sorted(np.random.default_rng(85171).choice(candidates,4,replace=False)))
    ds.validation_pairs=ds._validation_pairs()
    return ds

@torch.no_grad()
def run(rank,workers,seed,limit,benchmark=False):
    torch.set_num_threads(2)
    ds=dataset()
    cv2.imread=capture
    coarse=t.CoarseETO(str(BACKBONE)).eval()
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert state['step']==272000
    coarse.load_state_dict(state['model'])
    del state
    fn=torchvision.models.resnet18
    with patch.object(torchvision.models,'resnet18',lambda pretrained=True:fn(weights=None)):
        fine=layer.SuperGlue_new()
    fine.load_state_dict({k[7:]:v for k,v in torch.load(FINE,map_location='cpu',weights_only=False).items()})
    fine.eval()
    net=trained('mix',seed)
    manifest_path=Path('diag')/'holdout_manifest.json'
    if rank==0:manifest_path.write_text(json.dumps(dict(scenes=ds.scenes,pairs=ds.validation_pairs),indent=2))
    print(ds.scenes,flush=True)
    with (Path('diag')/f'{"bench" if benchmark else "holdout"}{seed}_{rank}.csv').open('w') as stream:
        for j in range(rank,limit,workers):
            b,img=coll([ds[i] for i in range(j*4,j*4+4)])
            start=time.perf_counter()
            result=coarse(b['image0'],b['image1'])
            H,conf=result['H_matrix'],result['confidence']
            ids=(conf.flatten()>.4).nonzero().flatten()
            g=t.make_subpoint_labels(b)[...,:2].reshape(4,15,4,20,4,2).transpose(2,3).reshape(-1,16,2)[ids]
            a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
            init=H[:,:,:,4].reshape(-1,3,3)[ids]@a
            def update(m,z):return m@next(loop(net,z,'once',1))
            t0=time.perf_counter()
            first=update(init,encode(img,ids,a,init))
            second=update(first,encode(img,ids,a,first))
            root_seconds=time.perf_counter()-t0
            coarse_seconds=t0-start
            named={'direct':None}
            geo={}
            for key,m in ([('211',second),('222',second)] if benchmark else [('111',first),('211',second)]):
                tick=time.perf_counter()
                aa,ii=a,ids
                uv=q.clone()
                idx=torch.zeros(16,dtype=torch.long)
                for _ in range(2):
                    quad=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
                    idx=idx*4+quad
                    uv=2*uv-corners[quad]
                    aa,m,ii=split(aa,m,ii)
                    for __ in range(2 if key=='222' else 1):m=update(m,encode(img,ii,aa,m))
                named[key]=project(m.view(-1,16,3,3)[:,idx],uv[None,:,None,:]).squeeze(-2)
                geo[key]=time.perf_counter()-tick+root_seconds
            rgb=torch.cat([b['image0'],b['image1']]).float()/255
            im=(rgb-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
            handle=fine.gnn.register_forward_hook(lambda mod,args,out:out[2][-1].update(H_matrix=H,confidence=conf))
            original=layer.project_function
            outputs={}
            duration={}
            for key,coords in named.items():
                if key=='222':continue
                def custom(*args):
                    z,grid0=original(*args)
                    if coords is not None:
                        for row in range(4):
                            for col in range(4):
                                z[ids//300,(ids%300//20)*16+row*4+2,(ids%20)*16+col*4+2,4,:2]=coords[:,row*4+col]
                    return z,grid0
                tick=time.perf_counter()
                with patch.object(layer,'project_function',custom),patch.object(torch.cuda,'synchronize'):
                    v=fine(im,True)[0][-1]
                duration[key]=time.perf_counter()-tick
                x=v['mkpts0_f']
                cell=(v['b_ids']*300+x[:,1]//32*20+x[:,0]//32).long()
                sid=(x[:,1]%32//8*4+x[:,0]%32//8).long()
                order_query=(cell*16+sid).argsort()
                assert torch.equal(x[order_query].reshape(-1,16,2),project(a,q))
                outputs[key]=v['mkpts1_f'][order_query].reshape(-1,16,2)
            handle.remove()
            score(csv.writer(stream),j,b,ids,g,outputs)
            stream.flush()
            if benchmark:print(json.dumps(dict(batch=j,roots=len(ids),coarse=coarse_seconds,geometry=geo,fine=duration)),flush=True)
            else:print(j,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[2:6]),benchmark=len(sys.argv)>6)
