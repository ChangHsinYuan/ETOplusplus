from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
p=Path('e3')
d=json.loads((p/'results.json').read_text())
r=d['paths']
ci=d['paired']
text=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink,blue,teal,red='#152d47','#355dbc','#007565','#b85427'
keys=['111','211','121','112','222','333']
fig,axes=plt.subplots(1,2,figsize=(13,6.3))
fig.subplots_adjust(left=.1,bottom=.2,right=.96,top=.76,wspace=.53)
def label(x,y,s,font=12,c=ink):
    fig.text(x,y,s,fontproperties=bold,fontsize=font,color=c)
label(.042,.906,'E3   /   在哪个尺度多看一次？',21)
label(.043,.837,'三个模型种子 · 240 对开发图像 · 每次按当前 H 重新采样 · 不接 Fine',11)
a,b=axes
for i,k in enumerate(keys):
    row=r[k]
    x=row['auc'][2]
    c=teal if k!='111' else ink
    a.plot(row['by_seed'],[i]*3,'o',color=c,alpha=.35)
    a.plot(x,i,'D',color=c)
    a.text(1.01,i,f'{x:.2f}',transform=a.get_yaxis_transform(),va='center',color=c,weight='bold')
a.set_yticks(range(6),[k+'   / '+str(r[k]['calls']) for k in keys])
a.set_ylim(5.55,-.55)
a.set_xlabel('AUC@20')
a.set_title('路径 / 每根块窗口数     ◇ 三种子均值',fontproperties=bold,color=ink,pad=12)
for i,(k,t) in enumerate([('211-mid','32 vs 16'),('211-leaf','32 vs 8'),('mid-leaf','16 vs 8'),('121-four','16 vs 8')]):
    v,l,h=ci[k]
    color=teal if l>0 else red if h<0 else blue
    b.plot([l,h],[i,i],lw=3,color=color)
    b.plot(v,i,'o',ms=8,color=color)
    b.text(.5,i-.32,f'{v:+.2f}  [{l:.2f}, {h:.2f}]',transform=b.get_yaxis_transform(),ha='center',color=color)
b.set_yticks(range(4),['22    32 vs 16','22    32 vs 8','22    16 vs 8','25    16 vs 8'])
b.set_ylim(3.45,-.7)
b.axvline(0,ls='--',color='#8094a8',zorder=-1)
b.set_title('等预算  /  额外计算放在前者的收益',fontproperties=bold,color=ink,pad=12)
b.set_xlabel('AUC@20  差值及 95% 配对区间',fontproperties=text)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',c='#e8eef3')
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
label(.045,.052,'三个数字分别为 32、16、8 层更新次数。右侧 22 和 25 是窗口总数，采用随机子树回放，仅比较精度。',11)
fig.savefig('E3.png',dpi=135)
lines=['## 实测结果','','![路径与配对差值](E3.png)','','|路径|窗口数|AUC@5|@10|@20|P@1|P@3|各种子 @20|局部 ms/对|','|---|---:|---:|---:|---:|---:|---:|---|---:|']
for k,v in r.items():
    ms=v.get('ms_without_first_features')
    lines.append('|'+k+'|'+str(v['calls'])+'|'+'|'.join(f'{x:.2f}' for x in v['auc']+[v['p1'],v['p3']])+'|'+' / '.join(f'{x:.2f}' for x in v['by_seed'])+'|'+(f'{ms:.0f}' if ms else '回放')+'|')
lines+=['','|配对|差值|95% 区间|','|---|---:|---|']
for k,(v,l,h) in ci.items():lines.append(f'|{k}|{v:+.2f}|[{l:.2f}, {h:.2f}]|')
doc=Path('E3.md')
doc.write_text(doc.read_text(encoding='utf-8-sig').split('## 实测结果')[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
