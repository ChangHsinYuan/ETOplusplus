from pathlib import Path
import numpy as np,json,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
from matplotlib.font_manager import FontProperties
from matplotlib import patheffects as pe
zh=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#122943'; grey='#526980';teal='#00796f'; blue='#285bb3'; rust='#b84925'; pale='#edf3f8'
def base(height,title,sub):
    global fig
    fig=plt.figure(figsize=(12,height),dpi=125,facecolor='white')
    txt(.04,1-.39/height,title,20,ink,True)
    txt(.04,1-.83/height,sub,11)
def txt(x,y,t,size=12,c=grey,b=False,ha='left'):
    fig.text(x,y,t,fontproperties=bold if b else zh,fontsize=size,color=c,va='center',ha=ha)
def box(x,y,w,h,c):
    fig.add_artist(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,boxstyle='round,pad=0.006,rounding_size=0.012',fc=c,ec='none',zorder=-1))
def save(name):
    fig.savefig(name+'.png')
    plt.close(fig)
D=json.loads(Path('controls.json').read_text())
S=D['stats']
A=lambda n:S[n]['auc'][2]
F=json.loads(Path('fine.json').read_text())['dev240']
base(6,'05    同样处理四个窗口，缩小视野有用吗？','P5  /  共享同一组子 H、中心与查询点。两组都取 4 个窗口，每个窗口都重采样到 64 × 64。')
for i,(key,label,c) in enumerate([('wide','宽窗 32 × 32',blue),('narrow','窄窗 16 × 16',teal)]):
    x=.042+.47*i
    box(x,.238,.432,.52,'#f0f5fa' if i==0 else '#e9f6f3')
    txt(x+.019,.699,label,14,c,True)
    ax=fig.add_axes([x+.014,.285,.20,.36])
    ax.set(xlim=(-9,41),ylim=(-9,41),aspect='equal');ax.axis('off')
    ax.add_patch(Rectangle((0,0),32,32,fc='white',ec=ink,ls='--'))
    r=16 if i==0 else 8
    for u,v in [(8,8),(24,8),(8,24),(24,24)]:
        ax.add_patch(Rectangle((u-r,v-r),2*r,2*r,fc=matplotlib.colors.to_rgba(c,.09),ec=c,lw=1.6))
        ax.plot(u,v,'o',color=c,ms=7)
    txt(x+.231,.594,'AUC@20',11)
    txt(x+.227,.504,f'{A(key):.2f}',29,c,True)
    txt(x+.23,.392,'1 px 内    %.2f%%'%S[key]['p1'],11,ink)
    txt(x+.23,.314,'局部 CPU    %.0f ms'%S[key]['ms'],10)
txt(.044,.152,'+3.51 点',19,teal,True)
txt(.20,.151,'95% 配对区间 [0.94, 6.33]。四个点代表固定中心，阴影表示源窗口覆盖范围。',11,ink)
txt(.044,.065,'两组分别处理 128,268 对局部输入。目标窗口也随投影缩放。耗时为第二轮每图像对均值，不含全局初始化与位姿求解。',10)
save('window')
base(6,'06    第一轮领先的模型，第二轮还领先吗？','P6  /  两套模型均在第二轮复用本套参数。独立子头直接估计局部残差，联合头先修正父 H 再估计子残差。')
ax=fig.add_axes([.09,.19,.48,.55])
for a,b,c,label in [('child8','independent',blue,'独立子头'),('joint','recurse8',teal,'父子联合')]:
    ax.plot([0,1],[A(a),A(b)],lw=3,c=c,marker='o',ms=10)
    ax.text(-.04,A(a),f'{A(a):.2f}',ha='right',va='center',color=c,weight='bold',size=12)
    ax.text(1.04,A(b),f'{A(b):.2f}',va='center',color=c,weight='bold',size=12)
ax.set(xlim=(-.28,1.28),ylim=(68,76),yticks=[68,70,72,74,76])
ax.set_xticks([0,1],['第一轮  32 → 16','第二轮  16 → 8'],fontproperties=zh)
ax.set_ylabel('AUC@20');ax.grid(axis='y',color=pale);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
for i,(a,b,c,label) in enumerate([('joint','recurse8',teal,'父子联合'),('child8','independent',blue,'独立子头')]):
    y=.643-.18*i
    txt(.635,y,label,13,c,True)
    txt(.786,y,f'+{A(b)-A(a):.2f}',18,c,True)
    txt(.636,y-.068,'第一轮到第二轮的增益',10)
txt(.635,.263,'第二轮联合头领先 2.42 点',13,ink,True)
txt(.635,.201,'95% 配对区间 [0.18, 4.66]',11)
txt(.046,.058,'两种模型还改变了残差范围和监督方式，结果支持保留联合方案，不能单独证明门控有效。',10.5)
save('heads')
base(6,'07    只让一半区域继续，怎样挑选？','P4  /  逐图像对选择一半根块，离线重放第二轮结果。所有路径都不接 Fine。')
for i,(name,v,pc) in enumerate([('第一轮后停止',A('joint'),0),('优先低相关',F['weak']['auc'][2],.5),('优先高相关',F['strong']['auc'][2],.5),('随机抽取',F['random']['auc'][2],.5),('全部递归',A('recurse8'),1)]):
    y=.696-i*.112
    c=teal if i==4 else blue if i==3 else grey
    txt(.05,y,name,12,c,True)
    txt(.235,y,f'{pc:.0%}',11,c)
    for j in range(10):box(.32+.023*j,y-.014,.008,.028,c if j<10*pc else pale)
    box(.62,y-.015,(v-68)*.032,.03,c)
    txt(.64+(v-68)*.032,y,f'{v:.2f}',13,c,True)
txt(.234,.784,'继续比例',10);txt(.62,.784,'AUC@20（从 68 起）',10)
txt(.05,.125,'两种相关性排序都没有超过本次随机抽取。后续应直接预测再算一轮能减少多少误差。',12,ink,True)
txt(.05,.055,'半预算实际覆盖 15,969 / 32,067 个根块。随机对照只有一个种子，调用数减半不等于端到端耗时减半。',10)
save('budget_view')
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
for ax,keys,title in [(a,[('wide','narrow')],'Matched window count'),(b,[('child8','independent'),('joint','recurse8')],'Shared weights across scales')]:
    for i,(l,r) in enumerate(keys):
        col=teal if len(keys)==1 or i else blue
        ax.plot([0,1],[A(l),A(r)],'o-',color=col,lw=2.4,label=['Child only','Parent + child'][i])
        for j,k in enumerate([l,r]):ax.text(j,A(k)+.45,f'{A(k):.2f}',ha='center',weight='bold',color=col)
    ax.set(xlim=(-.25,1.25),ylim=(68,77),ylabel='Pose AUC@20',title=title)
    ax.set_xticks([0,1],['32 px','16 px'] if ax==a else ['Pass 1','Pass 2'])
    ax.spines[:].set_visible(False);ax.grid(axis='y',color=pale)
b.legend(frameon=False,loc='upper left',fontsize=9)
fig.savefig('paired.png',dpi=240)
