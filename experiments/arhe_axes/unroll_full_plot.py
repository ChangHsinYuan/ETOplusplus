from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,numpy as np
root=Path('unroll_full')
fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
for m,c in [('fixed','#315fbd'),('online','#008777')]:
    for seed in (31,32,33):
        source=root/f'{m}{seed}.log'
        if not source.exists():continue
        rows=[list(map(float,l.split())) for l in source.read_text().splitlines() if len(l.split())==8 and l.split()[0].isdigit()]
        if not rows:continue
        data=np.array(rows)
        x,vals=[],[]
        for ep in sorted(set(data[:,0])):
            rows=data[data[:,0]==ep]
            if len(rows)==32:x.append(ep);vals.append(rows[:,4:].mean())
        axes[0].plot(x,vals,'o-',ms=3,color=c,alpha=.75,label=m if seed==31 else None)
axes[0].set(title='Mean loss over four passes',xlabel='Epoch',ylabel='Capped error (px)')
if axes[0].lines:axes[0].legend(frameon=False)
p=root/'summary.json'
for ax,mode in zip(axes[1:],('geometry','fine')):
    if not p.exists():
        ax.axis('off');continue
    data=json.loads(p.read_text())[mode]['by_seed']
    for i,k in enumerate((('old','fixed8','online8') if mode=='geometry' else ('old','fixedFine','onlineFine'))):
        v=data[k]
        ax.scatter(v,[i]*3,alpha=.45)
        ax.scatter(np.mean(v),i,marker='D',color='#152d47')
    ax.set(yticks=range(3),yticklabels=['Old 211','Frozen crops','Online crops'],xlabel='AUC@20',title='Geometry' if mode=='geometry' else 'Same Fine')
    ax.invert_yaxis()
fig.savefig(root/'training.png',dpi=140)
