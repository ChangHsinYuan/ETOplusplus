"""Time released ETO at batch 1 and 4 with resident GPU input."""
from diagnose_holdout import dataset,FINE,torch,torchvision,layer,patch
from pathlib import Path
import argparse,json,platform,time
import numpy as np

def create(device):
    fn=torchvision.models.resnet18
    with patch.object(torchvision.models,'resnet18',lambda pretrained=True:fn(weights=None)):
        model=layer.SuperGlue_new()
    state=torch.load(FINE,map_location='cpu',weights_only=False)
    model.load_state_dict({k[7:]:v for k,v in state.items()})
    return model.to(device).eval()

def inputs(device):
    ds=dataset()
    selected=[ds[i][0] for i in range(48)]
    img=torch.stack([torch.stack([d['image0'],d['image1']]) for d in selected]).to(device).float()/255
    mean=img.new_tensor([.485,.456,.406])[None,None,:,None,None]
    sd=img.new_tensor([.229,.224,.225])[None,None,:,None,None]
    return (img-mean)/sd,[d['pair_key'] for d in selected]

def batches(x,n):
    return [item.transpose(0,1).flatten(0,1).contiguous() for item in x.split(n)]

@torch.inference_mode()
def paired():
    import subprocess
    torch.set_num_threads(2)
    device=torch.device('cuda:0')
    model=create(device)
    x,keys=inputs(device)
    result=dict(gpu=torch.cuda.get_device_name(),resolution=list(x.shape[-2:]),
                keys=keys,rows={},environment={})
    copies=[]
    def control_hook(module,args,out):
        coarse=out[2][-1]
        copies[:] = [coarse['H_matrix'].detach().cpu(),coarse['confidence'].detach().cpu()]
    for n in (1,4):
        group=batches(x,n)
        for i in range(10):model(group[i%len(group)],True)
        torch.cuda.synchronize()
        wall={k:[] for k in ('clean','copy_hook')}
        for rep in range(2):
            for j,value in enumerate(group):
                order=('clean','copy_hook') if (rep+j)%2==0 else ('copy_hook','clean')
                for key in order:
                    hook=model.gnn.register_forward_hook(control_hook) if key=='copy_hook' else None
                    torch.cuda.synchronize()
                    t0=time.perf_counter()
                    model(value,True)
                    torch.cuda.synchronize()
                    wall[key].append((time.perf_counter()-t0)*1000)
                    if hook is not None:hook.remove()
        result['rows'][str(n)]={k:dict(median_ms=float(np.median(v)),mean_ms=float(np.mean(v)),
                                      p90_ms=float(np.percentile(v,90)),n=len(v),wall_ms=v)
                                for k,v in wall.items()}
        result['environment'][str(n)]=subprocess.check_output([
            'nvidia-smi','--query-gpu=index,name,clocks.current.sm,pstate,power.draw,utilization.gpu',
            '--format=csv,noheader']).decode().strip()
        print(n,{k:v['median_ms'] for k,v in result['rows'][str(n)].items()},flush=True)
    Path('free/eto_benchmark_paired.json').write_text(json.dumps(result,indent=2))

@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    device=torch.device('cuda:0')
    model=create(device)
    x,keys=inputs(device)
    if args.variant=='compiled':
        # The released source lists this exact GNN compile setting as a commented option.
        model.gnn.forward=torch.compile(model.gnn.forward,mode='reduce-overhead',fullgraph=True)
    result=dict(variant=args.variant,gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,cuda=torch.version.cuda,cpu=platform.processor(),
                resolution=list(x.shape[-2:]),keys=keys,rows={})
    for n in (1,4):
        copies=[]
        def control_hook(module,args,out):
            coarse=out[2][-1]
            copies.clear()
            copies.extend([coarse['H_matrix'].detach().cpu(),coarse['confidence'].detach().cpu()])
        hook=model.gnn.register_forward_hook(control_hook) if args.variant=='copy_hook' else None
        group=batches(x,n)
        for i in range(10):
            model(group[i%len(group)],True)
        torch.cuda.synchronize()
        wall=[]
        peak=[]
        count=[]
        for _ in range(3):
            for value in group:
                torch.cuda.reset_peak_memory_stats()
                t0=time.perf_counter()
                out=model(value,True)[0][-1]
                torch.cuda.synchronize()
                wall.append((time.perf_counter()-t0)*1000)
                peak.append(torch.cuda.max_memory_allocated()/2**20)
                count.append(len(out['mkpts0_f']))
        if hook is not None:hook.remove()
        result['rows'][str(n)]=dict(median_ms=float(np.median(wall)),
            mean_ms=float(np.mean(wall)),p90_ms=float(np.percentile(wall,90)),
            throughput_ms_per_pair=float(np.median(wall)/n),
            peak_mib=float(max(peak)),n=len(wall),mean_matches_per_pair=float(np.mean(count)/n),
            wall_ms=wall)
        print(n,{k:v for k,v in result['rows'][str(n)].items() if k!='wall_ms'},flush=True)
    Path(f'free/eto_benchmark_{args.variant}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root')
    a.add_argument('variant',choices=['eager','copy_hook','compiled','paired'])
    args=a.parse_args()
    if args.variant=='paired':paired()
    else:run(args)

