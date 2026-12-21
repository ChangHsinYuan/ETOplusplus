from pathlib import Path
import json
from e4_stats import read, auc, compare
import numpy as np

root=Path('unroll_full')
result={}
for mode,pattern,keys in [('geometry','val*.csv',['old','fixed8','online8']),
                          ('fine','fine*.csv',['fixedFine','onlineFine'])]:
    scores=[read(sorted((root/str(seed)).glob(pattern))) for seed in (31,32,33)]
    data={key:np.stack([score[key] for score in scores]) for key in keys}
    if mode=='fine':
        baseline=Path('e4')
        orig=read(list(baseline.glob('fine[0-9]*.csv'))+list(baseline.glob('finebase*.csv')),{'211Fine'})['211Fine']
        extra=read(list(baseline.glob('finerepeat*.csv')))
        data['old']=np.stack([orig,extra['211_32Fine'],extra['211_33Fine']])
    pairs={f'{a}-{b}':compare(data[a],data[b]) for a,b in [(keys[-1],keys[-2]),(keys[-1],'old'),(keys[-2],'old')]}
    result[mode]={'by_seed':{key:[float(v) for v in auc(z[...,0],20)] for key,z in data.items()},
                  'paired':pairs}
(root/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
