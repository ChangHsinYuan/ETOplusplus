from e4_stats import read,auc,compare
import numpy as np
from pathlib import Path
import json
p=Path('retrain')
result={}
for name,glob in [('geometry','val*.csv'),('fine','fine*.csv'),('holdout','holdout*.csv')]:
    paths=list(p.glob(glob))
    if not paths:continue
    try: z=read(paths)
    except AssertionError:
        print('incomplete',name)
        continue
    if not z:continue
    rows={}
    for n,data in z.items():
        a,c,h1,h3,e=data.T
        rows[n]=dict(auc=[float(auc(a,t)) for t in [5,10,20]],p1=float(100*h1.sum()/c.sum()),p3=float(100*h3.sum()/c.sum()))
    pairs={'geometry':[('mixed8','control8'),('mixed8','old'),('control8','old')],
           'fine':[('mixedFine','controlFine')],
           'holdout':[('211','direct'),('111','direct'),('211','111')]}
    result[name]=dict(metrics=rows,paired={a+'-'+b:compare(z[a],z[b]) for a,b in pairs[name]})
    print(name,json.dumps(result[name]))
(p/'summary.json').write_text(json.dumps(result,indent=2))
