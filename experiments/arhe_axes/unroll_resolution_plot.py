from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('unroll_full')
data=json.loads((p/'resolution.json').read_text())
fig,ax=plt.subplots(figsize=(7.1,4),layout='constrained')
for k,label,c in [('old','Old 211','#66788b'),('fixed8','Frozen-window training','#315fbd'),('online8','Online-window training','#008777')]:
    y=data[k]
    ax.plot([0,1],[y['full'],y['half']],'o-',label=f"{label} ({y['delta'][0]:+.2f})",color=c,lw=2)
ax.set(xticks=[0,1],xticklabels=['Native pixels','Half width and height'],ylabel='Geometry AUC@20',
       title='Same source coordinates and coarse H, three seeds')
ax.grid(axis='y',color='#edf2f7');ax.set_axisbelow(True)
ax.spines[:].set_visible(False);ax.legend(frameon=False)
fig.savefig(p/'resolution.png',dpi=150)
