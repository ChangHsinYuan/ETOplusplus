"""Pointwise changes on the same GT-valid queries and measured CPU second-pass costs."""
from pathlib import Path
import json
import torch
import numpy as np
torch.set_num_threads(1)
rows = np.array([list(map(float,line.split())) for rank in range(4)
                 for line in Path(f'rec{rank}.log').read_text().splitlines()])
assert sorted(rows[:,0])==list(range(60))
stats = dict(second_level_crops=int(rows[:,1].sum()),
             mean_ms_per_pair=float(1000*rows[:,2].sum()/240),
             median_batch_ms=float(1000*np.median(rows[:,2])))
values = []
for j in range(60):
    ids,out,g = torch.load(f'cache/rec{j}.pt',weights_only=True)
    valid = g[...,0]>=0
    e = torch.stack([(out[k]-g).norm(dim=-1)[valid] for k in ('joint','loop16','recurse8')],1)
    values.append(e)
e = torch.cat(values)
for i,name in [(1,'loop16'),(2,'recurse8')]:
    delta = e[:,i]-e[:,0]
    stats[name] = dict(gain_over_1px=int((delta < -1).sum()),
                       harm_over_1px=int((delta > 1).sum()),
                       entered_subpixel=int(((e[:,i]<1)&(e[:,0]>=1)).sum()),
                       lost_subpixel=int(((e[:,i]>=1)&(e[:,0]<1)).sum()))
print(stats)
Path('changes.json').write_text(json.dumps(stats,indent=2))
