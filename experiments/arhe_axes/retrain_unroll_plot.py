from pathlib import Path
import json
import matplotlib.pyplot as plt
s=json.loads(Path('retrain/unroll_summary.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.5),layout='constrained')
for k,c,label in [('fixed','#315fbd','Frozen crops'),('online','#008777','On-policy crops')]:
 a.plot(range(4),[s['geometry']['auc'][k+u][2] for u in ('first','32','16','8')],'o-',color=c,label=label)
a.set(xticks=range(4),xticklabels=['32 (1)','32 (2)','16','8'],ylabel='AUC@20',title='Geometry before Fine')
a.legend(frameon=False)
for i,k in enumerate(('geometry','fine')):
 d,l,h=s[k]['paired']
 b.errorbar(d,i,xerr=[[d-l],[h-d]],fmt='o',color='#008777',capsize=4)
 b.text(d,i+.15,f'{d:+.2f} [{l:.2f}, {h:.2f}]',ha='center',size=9)
b.axvline(0,color='#718096',ls='--')
b.set(yticks=[0,1],yticklabels=['No Fine','Same Fine'],ylim=(-.4,1.5),xlabel='AUC@20 points',title='On-policy minus frozen crops')
fig.suptitle('211 unfolding pilot  /  240 development pairs  /  seed 31')
fig.savefig('RETRAIN_unroll.png',dpi=150)
