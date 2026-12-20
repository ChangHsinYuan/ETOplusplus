from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

folder=Path('e4')
fine=json.loads((folder/'fine.json').read_text())
route=json.loads((folder/'route.json').read_text())
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink,blue,teal='#152d47','#355dbc','#007565'
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.8))
fig.subplots_adjust(left=.17,bottom=.19,right=.96,top=.78,wspace=.28)
fig.text(.06,.92,'同协议 ETO 对照与自适应路由',fontproperties=bold,fontsize=22,color=ink)
fig.text(.06,.85,'240 对开发图像 · 共享自训粗权重 · AUC@20 · 右图在同一候选集合内选择',fontproperties=font,fontsize=12,color=ink)
keys=['DirectCoarse','211','222','DirectFine','211Fine','222Fine','learned8Fine','learned22Fine']
keys=[k for k in keys if k in fine['metrics']]
labels=['自训 ETO，无 Fine','211，无 Fine','222，无 Fine','自训 ETO + Fine','211 + Fine','222 + Fine','8 窗路由 + Fine','22 窗路由 + Fine'][:len(keys)]
for i,k in enumerate(keys):
    m=fine['metrics'][k]
    c=teal if 'Fine' in k and k!='DirectFine' else blue if k not in ('DirectFine','DirectCoarse') else ink
    y=len(keys)-1-i
    vals=m['by_seed']
    if isinstance(vals,list):
        a.scatter(vals,[y]*len(vals),color=c,alpha=.32,s=35)
    a.scatter(m['auc'][2],y,color=c,marker='D',s=50)
    a.text(1.02,y,f"{m['auc'][2]:.2f}",transform=a.get_yaxis_transform(),va='center',color=c)
a.axvline(fine['metrics']['DirectFine']['auc'][2],ls='--',color='#8292a8')
a.set_yticks(range(len(keys)-1,-1,-1),labels,fontproperties=font)
a.set_ylim(-.6,len(keys)-.4)
a.set_xlabel('AUC@20')
a.set_title('同源权重与查询点',fontproperties=bold,color=ink)
for name,lab,c in [('oracle','GT Oracle',teal),('learned','Learned',blue),('random','Matched random','#8593a9')]:
    vals=[route['metrics'][name+str(B)] for B in (8,22)]
    b.plot([v['calls'] for v in vals],[v['auc'][2] for v in vals],'o-',label=lab,color=c,lw=2)
for k in ['loop','recurse','recurse_loop','deep']:
    v=route['metrics'][k]
    b.scatter(v['calls'],v['auc'][2],marker='D',color=ink,s=25)
    b.annotate({'loop':'2','recurse':'111','recurse_loop':'211','deep':'222'}[k],(v['calls'],v['auc'][2]),xytext=(5,4),textcoords='offset points',color=ink)
b.set(xlabel='Mean windows per root',ylabel='AUC@20')
b.set_title('离线预算回放 · 无 Fine',fontproperties=bold,color=ink)
b.legend(frameon=False,loc='lower right')
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#e9eff5')
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
fig.text(.06,.065,'右图随机策略逐图像对匹配学习策略的动作数与窗口数。Oracle 使用 GT 挑选局部投影误差较小的候选。',fontproperties=font,fontsize=10.5,color=ink)
fig.savefig('E4.png',dpi=145)

