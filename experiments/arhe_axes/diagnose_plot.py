from pathlib import Path
import json
import matplotlib.pyplot as plt
d=Path('diag')
s=json.loads((d/'summary.json').read_text())
labels=['<1','1–3','3–8','8–16','≥16']
recovered=[x[3] for x in s['error_bins']]
fig,ax=plt.subplots(figsize=(7.6,3.8),layout='constrained')
b=ax.bar(labels,recovered,color=['#8ba1b5','#008777','#315fbd','#9c7282','#778895'])
ax.bar_label(b,fmt='%d',padding=3)
ax.set(title='Fine mostly recovers near misses',xlabel='Projection error before Fine (px)',
       ylabel='Newly below 1 px after Fine',ylim=(0,max(recovered)*1.17))
ax.grid(axis='y',color='#edf2f7');ax.set_axisbelow(True);ax.spines[:].set_visible(False)
fig.savefig(d/'recovery_bins.png',dpi=150)
