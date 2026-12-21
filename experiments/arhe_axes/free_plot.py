from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('free')
r=json.loads((p/'summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(12.6,3.5),layout='constrained')
a,b,c=axes
for i,(name,label) in enumerate([('111','111 + Fine'),('211','211 + Fine'),('route','Routed + Fine')]):
    v,lo,hi=r['official'][name]['vs_direct']
    a.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#008777',capsize=3)
a.set(yticks=range(3),yticklabels=['111','211','Routed'],xlabel='AUC@20 points vs. official ETO',title='Four-scene accuracy')
a.axvline(0,ls='--',color='#8394a6')
for i,(label,key) in enumerate([('NCC ±2 px','ncc'),('Subpixel only','subpixel')]):
    v,lo,hi=r[key]['paired']
    b.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#315fbd',capsize=3)
b.set(yticks=[0,1],yticklabels=['NCC +/-2 px','Subpixel only'],xlabel='AUC@20 points vs. 222',title='No-Fine diagnostic')
b.axvline(0,ls='--',color='#8394a6')
if 'latency' in r:
    bars=c.barh(['Official ETO','211','Routed'],[r['latency'][k]['ms'] for k in ['direct','211','route']],color=['#8498ac','#315fbd','#008777'])
    c.bar_label(bars,fmt='%.0f',padding=3)
    c.set(xlabel='ms / image pair',title='GPU ETO + CPU local updates')
    c.set_xlim(0,max(x.get_width() for x in bars)*1.22)
else:c.axis('off')
for ax in axes:
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#ebf0f5');ax.set_axisbelow(True)
fig.savefig(p/'overview.png',dpi=145)
