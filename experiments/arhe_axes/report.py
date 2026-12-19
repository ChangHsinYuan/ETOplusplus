import json,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
d=json.loads(Path('metrics.json').read_text())
def series(pattern):
    return np.array([d[pattern.replace('#',str(s))][:5] for s in (31,32,33)])
names=['warp#_1','geom#_3','state#_3','skip#_3','stack#_3','warp#_3','tree#_16','tree#_8','mix#_32','mix#_16','mix#_8']
labels=['E0 单次','原特征 + H','再加隐藏状态','再加隐藏残差','三套独立参数','固定源块重采样','递归至 16','递归至 8','混训 32','混训至 16','混训至 8']
lines=['# E0–E2 首批结果','', '同一自训粗模型，240 对开发集。主表不接 Fine，按三个训练种子等权平均。','', '![Results](axes.png)','', '|路径|AUC@5|@10|@20|P@1|P@3|三个种子 @20|','|---|---:|---:|---:|---:|---:|---|']
for n,l in zip(names,labels):
    vals=series(n)
    lines.append('|'+l+'|'+'|'.join('%.2f'%x for x in vals.mean(0))+'|'+' / '.join('%.2f'%x for x in vals[:,2])+'|')
print('\n'.join(lines))
lines.extend(['','## 单种子 31 补充','', '|路径|AUC@20|P@1|','|---|---:|---:|'])
for k in ['raw','H1Fine','tree31_4','tree31_2','tree31_1','point2','point1']:
    lines.append(f'|{k}|{d[k][2]:.2f}|{d[k][3]:.2f}|')
lines+=['','## 轮数消融，种子 31，AUC@20','','|模式|1|2|3|5|','|---|---:|---:|---:|---:|']
for n in ['warp','geom','state','skip']:
    lines.append('|'+n+'|'+'|'.join('%.2f'%d[f'{n}31_{i}'][2] for i in [1,2,3,5])+'|')
lines+=['','## 解读边界','','重裁只更新几何，不直接传隐藏状态。显式反馈固定原始输入，三步训练，五步外推。递归到 8 时累计约 21 个窗口/根块，三轮固定源块只需 3 个，不能据此作等预算优劣判断。4 以下只访问含查询点的分支。1 像素时查询落在边界，按右下半区归属。单种子末层结果需复验。','', '完整数值与配对区间见 [metrics.json](metrics.json)。训练与评估协议见 [README](README.md)。']
Path('RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
fig,(a,b)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for i,(n,l) in enumerate(zip(names,['Single','Input + H','+ hidden','+ hidden skip','Untied','Rewarp','Recursive 16','Recursive 8','Mixed 32','Mixed 16','Mixed 8'])):
    v=series(n)[:,2]
    c=['#485772','#2862ae','#008377','#aa5924'][0 if not i else 1 if i<6 else 2 if i<8 else 3]
    a.scatter(v,[i]*3,c=c,s=20,alpha=.45)
    a.scatter(v.mean(),i,c=c,marker='D',s=34)
    a.text(70,i,f'{v.mean():.2f}',va='center',color=c,weight='bold')
    a.text(50,i,l,ha='right',va='center',color=c)
a.set(xlim=(40,74),ylim=(10.7,-.7),xticks=[50,55,60,65,70],yticks=[],xlabel='Pose AUC@20',title='Three seeds  /  diamond = mean')
for n,l,c in [('warp','Rewarp','#008377'),('geom','Input + H','#2862ae'),('state','+ hidden','#aa5924'),('skip','+ hidden skip','#8655ad')]:
    b.plot([1,2,3,5],[d[f'{n}31_{i}'][2] for i in [1,2,3,5]],'o-',label=l,color=c)
b.set(xticks=[1,2,3,5],xlabel='Passes',ylabel='Pose AUC@20',title='Fixed 32 px support  /  seed 31')
b.legend(frameon=False,ncol=2,loc='lower left',fontsize=9)
b.set_ylim(48,59)
for ax in [a,b]:
    ax.set_axisbelow(True);ax.grid(color='#edf1f5');ax.spines[:].set_visible(False)
fig.suptitle('ARHE   /   240 development pairs, no Fine, unequal compute',weight='bold')
fig.savefig('axes.png',dpi=135)
