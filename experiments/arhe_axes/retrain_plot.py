from pathlib import Path
import json
import matplotlib.pyplot as plt
p=Path('retrain')
r=json.loads((p/'summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
for k,c,label in [('control','#315fbd','32 / 16'),('mixed','#008777','32 / 16 / 8')]:
    log=[list(map(float,x.split())) for x in (p/(k+'.log')).read_text().splitlines() if len(x.split())==4]
    axes[0].plot([x[0] for x in log],[x[3] for x in log],color=c,label=label)
    keys=[k+n for n in ['first','32','16','8']]
    axes[1].plot(range(4),[r['geometry']['metrics'][n]['auc'][2] for n in keys],'-o',color=c,label=label)
axes[0].set(title='Third slot training loss',xlabel='Epoch',ylabel='Capped error (px)')
axes[0].legend(frameon=False,fontsize=8)
axes[1].set(title='Geometry measured after each pass',ylabel='Pose AUC@20')
axes[1].set_xticks(range(4),['32 (1)','32 (2)','16','8'])
axes[1].axhline(r['geometry']['metrics']['old']['auc'][2],ls='--',color='#657588',label='Old 211, final')
axes[1].legend(frameon=False,fontsize=8)
if 'holdout' in r:
    labels=['direct','111','211'];values=[r['holdout']['metrics'][n]['auc'][2] for n in labels]
    axes[2].scatter(values,range(3),c=['#657588','#315fbd','#008777'])
    for i,v in enumerate(values):axes[2].annotate(f'{v:.2f}',(v,i),xytext=(5,0),textcoords='offset points')
    axes[2].set(title='Local holdout, same Fine',xlabel='Pose AUC@20',yticks=range(3),yticklabels=labels,xlim=(min(values)-3,max(values)+5))
else:
    axes[2].axis('off')
    axes[2].text(.1,.5,'Holdout evaluation in progress',transform=axes[2].transAxes)
for a in axes:
    a.spines[:].set_visible(False)
    a.grid(axis='y',color='#edf2f7')
    a.set_axisbelow(True)
fig.suptitle('ARHE continuation  /  seed 31 preliminary',weight='bold')
fig.savefig('RETRAIN.png',dpi=150)
