from pathlib import Path
import json,subprocess,time,os
import numpy as np
from eto_benchmark import *
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    device=torch.device('cuda:0')
    model=create(device)
    x,keys=inputs(device)
    data={'device':os.getenv('CUDA_VISIBLE_DEVICES'),'gpu':torch.cuda.get_device_name(),'rows':{}}
    def state():
        return subprocess.check_output(['nvidia-smi','-i',data['device'],'--query-gpu=clocks.current.sm,power.draw,pstate,temperature.gpu,utilization.gpu','--format=csv,noheader']).decode().strip()
    for n in (1,4):
        group=batches(x,n)[:12]
        for i in range(10):model(group[i%len(group)],True)
        for label,pause in [('continuous',0),('paced',.35),('continuous_repeat',0)]:
            wall=[]
            for value in group:
                if pause:time.sleep(pause)
                torch.cuda.synchronize()
                t0=time.perf_counter()
                model(value,True)
                torch.cuda.synchronize()
                wall.append(1000*(time.perf_counter()-t0))
            data['rows'][f'{n}_{label}']=dict(median=float(np.median(wall)),wall_ms=wall,gpu_state=state())
            print(n,label,np.round(np.median(wall),2),data['rows'][f'{n}_{label}']['gpu_state'],flush=True)
    Path('free/eto_pacing.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run()
