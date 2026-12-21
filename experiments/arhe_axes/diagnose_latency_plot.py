from pathlib import Path
import json,numpy as np
import matplotlib.pyplot as plt
p=Path('diag')
m=json.loads((p/'latency.json').read_text())
labels=['ETO + Fine','211 + Fine','222 without Fine']
fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained')
keys=['direct','211','222']
left=np.zeros(3)
for key,label,color in [('coarse','Coarse forward','#7890ae'),('local','ARHE geometry','#008777'),('fine','Fine adapter','#315fbd')]:
    x=np.array([m[k][key] for k in keys])
    ax.barh(labels,x,left=left,label=label,color=color)
    left+=x
for i,k in enumerate(keys):
    total=m[k]['total']
    ax.text(left[i]+max(left)*.02,i,f'{total:.0f} ms',va='center')
ax.set(title='Single-process CPU forward timing, per image pair',xlabel='ms / pair',xlim=(0,max(left)*1.25))
ax.invert_yaxis();ax.legend(frameon=False,loc='lower right')
ax.grid(axis='x',color='#edf2f7');ax.set_axisbelow(True);ax.spines[:].set_visible(False)
fig.savefig(p/'latency.png',dpi=150)
