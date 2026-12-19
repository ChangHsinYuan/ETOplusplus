"""Mean disagreement of adjacent residual vectors, capped at 16 px."""
from pathlib import Path
import torch,json,sys
recursive = "--recursive" in sys.argv
torch.set_num_threads(1)
acc = {}
for j in range(60):
    ids,_,gt,_,_ = torch.load(f'cache/val{j}.pt',weights_only=True)
    saved,out = torch.load(f'cache/pred{j}.pt',weights_only=True)
    out['parent8'] = torch.load(f'cache/parent8_{j}.pt',weights_only=True)
    if recursive:
        other,extra,labels = torch.load(f'cache/rec{j}.pt',weights_only=True)
        assert torch.equal(ids,other) and torch.equal(gt,labels)
        out.update(extra)
    assert torch.equal(ids,saved)
    for name,p in out.items():
        a = acc.setdefault(name,torch.zeros(2,3,dtype=torch.float64))
        for axis in (1,2):
            e = (p-gt).reshape(-1,4,4,2).transpose(axis,2)
            valid = (gt[...,0]>=0).reshape(-1,4,4).transpose(axis,2)
            ok = valid[:,:,1:] & valid[:,:,:-1]
            value = e.diff(dim=2).norm(dim=-1).clamp_max(16)
            a[0] += (ok*value).sum((0,1))
            a[1] += ok.sum((0,1))
result = {k:dict(cross=float(x[0,1]/x[1,1]),within=float(x[0,::2].sum()/x[1,::2].sum())) for k,x in acc.items()}
Path('seams.json' if recursive else 'boundary.json').write_text(json.dumps(result,indent=2))
print(result)
