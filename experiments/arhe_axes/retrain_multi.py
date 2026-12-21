from pathlib import Path
import json
import numpy as np
from e4_stats import read,auc,compare
base=Path('retrain')
result=json.loads((base/'summary.json').read_text())
result['three_seed']={}
for mode,glob,keys in [('geometry','val*.csv',('old','control8','mixed8')),('fine','fine*.csv',('controlFine','mixedFine'))]:
    rows=[read(list(p.glob(glob))) for p in (base,base/'32',base/'33')]
    assert all(len(r)>0 for r in rows)
    arrays={k:np.stack([r[k] for r in rows]) for k in keys}
    if mode=='fine':
        orig=read(list(Path('e4').glob('fine[0-9]*.csv'))+list(Path('e4').glob('finebase*.csv')),{'211Fine'})['211Fine']
        extra=read(list(Path('e4').glob('finerepeat*.csv')))
        arrays['old']=np.stack([orig,*[extra[f'211_{i}Fine'] for i in (32,33)]])
    vals={}
    for k,z in arrays.items():
        a=auc(z[...,0],20)
        vals[k]=dict(mean=float(a.mean()),seeds=a.tolist())
    result['three_seed'][mode]=dict(metrics=vals,paired_mixed_minus_control=compare(arrays[keys[-1]],arrays[keys[-2]]))
    print(mode,result['three_seed'][mode])
(base/'summary.json').write_text(json.dumps(result,indent=2))
