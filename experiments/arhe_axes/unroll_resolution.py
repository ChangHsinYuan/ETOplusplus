from pathlib import Path
import json
import numpy as np
from e4_stats import read,auc,compare
root=Path('unroll_full')
full=[read(list((root/str(seed)).glob('val*.csv'))) for seed in (31,32,33)]
half=[read(list((root/f'half{seed}').glob('val*.csv'))) for seed in (31,32,33)]
out={}
for a,b in [('old','old8'),('fixed8','fixed8'),('online8','online8')]:
    lhs=np.stack([z[a] for z in full])
    rhs=np.stack([z[b] for z in half])
    out[a]={'full':float(auc(lhs[...,0],20).mean()),
            'half':float(auc(rhs[...,0],20).mean()),
            'delta':compare(rhs,lhs)}
(root/'resolution.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
