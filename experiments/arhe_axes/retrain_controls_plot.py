from pathlib import Path
import json
import matplotlib.pyplot as plt
p=Path('retrain')
s=json.loads((p/'summary.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
for a,k,title in zip(axs,['geometry','fine','holdout'],['Development, without Fine','Development, same Fine','Four new scenes, same Fine']):
    keys=['old','control8','mixed8'] if k=='geometry' else ['old','controlFine','mixedFine'] if k=='fine' else ['direct','111','211']
    labels=['Old 211','32/16','32/16/8'] if k!='holdout' else ['Direct','111','211']
    all_v=[]
    for j,(key,c) in enumerate(zip(keys,['#657588','#315fbd','#008777'])):
        row=s['three_seed'][k]['metrics'][key] if k!='holdout' else s[k]['metrics'][key]
        v=row.get('mean',row.get('auc',[0,0,0])[2])
        seeds=row.get('seeds',[])
        all_v+=seeds+[v]
        a.scatter(seeds,[j]*len(seeds),c=c,alpha=.36)
        a.scatter(v,j,c=c,marker='D')
        a.annotate(f'{v:.2f}',(v,j),xytext=(6,0),textcoords='offset points',va='center')
    a.set(title=title,yticks=range(3),yticklabels=labels,xlabel='Pose AUC@20',xlim=(min(all_v)-.8,max(all_v)+1.5))
    a.invert_yaxis();a.spines[:].set_visible(False);a.grid(axis='x',color='#edf2f7');a.set_axisbelow(True)
fig.suptitle('Continuation controls  /  dots: training seeds, diamonds: means or frozen holdout',weight='bold')
fig.savefig('RETRAIN_controls.png',dpi=150)
