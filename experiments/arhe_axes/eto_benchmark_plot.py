import json,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('free')
d=json.loads((p/'eto_timing.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
xs=np.arange(2)
for i,(k,label,color) in enumerate([('clean','Released ETO','#315fbd'),('copy_hook','With diagnostic copy','#8498aa'),('compiled','Compiled GNN','#008777')]):
 if k not in d['paired']['1']:continue
 bars=a.bar(xs+(i-.5)*.22,[d['paired'][n][k]['median_ms'] for n in ('1','4')],width=.21,color=color,label=label)
 a.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
a.set(xticks=xs,xticklabels=['Batch 1','Batch 4'],title='Clean ETO and evaluation overhead',ylabel='Median wall ms / batch')
a.legend(frameon=False,fontsize=8)
for i,n in enumerate(('1','4')):
 bars=b.bar(xs[0]+np.arange(3)+(i-.5)*.28,[d['pipeline'][n][k]['per_pair'] for k in ('direct','211','route')],width=.27,label=f'Batch {n}',color=['#315fbd','#008777'][i])
 b.bar_label(bars,fmt='%.0f',padding=2,fontsize=8)
b.set(xticks=range(3),xticklabels=['Direct','211','Routed'],title='Same-machine pipeline comparison',ylabel='Median batch time / batch size (ms)')
b.legend(frameon=False,fontsize=8)
for ax in (a,b):
 ax.set_ylim(0,ax.get_ylim()[1]*1.18)
 ax.spines[:].set_visible(False);ax.grid(axis='y',color='#edf2f7');ax.set_axisbelow(True)
fig.savefig(p/'eto_timing.png',dpi=150)
