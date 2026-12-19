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
base(6.25,'01    同一套权重，第二轮换一对局部图像','跟踪一个 32 × 32 源块。左侧尺寸是原图像素，输入网络前两侧都重采样为 64 × 64。')
for x,label in zip([.045,.259,.528,.79],['源区域 A','目标搜索窗 B','同一个 Joint 网络','输出']):
    txt(x,.785,label,12,ink,True)
for r in (0,1):
    y=.61-r*.295
    for j in [0,1]:
        ax=fig.add_axes([.039+.218*j,y-.099,.105,.202])
        ax.set(xlim=(0,1),ylim=(0,1));ax.set_aspect('equal');ax.axis('off')
        ax.add_patch(Rectangle((.01,.01),.98,.98,fc=pale,ec=ink,lw=1.6))
        if j==0:
            ax.plot([.5,.5],[0,1],c=grey);ax.plot([0,1],[.5,.5],c=grey)
            ax.add_patch(Rectangle((.5,.5),.49,.49,fc=teal))
        else:
            ax.fill([.16,.72,.84,.31],[.66,.83,.28,.18],fc='#b4dfd9',ec=teal,lw=1.8)
            ax.fill([.44,.72,.78,.51],[.745,.83,.555,.49],fc=teal)
    txt(.154,y+.027,['32 × 32','16 × 16'][r],12,ink,True)
    txt(.154,y-.031,['1 个根块','4 个子块'][r],10)
    txt(.372,y+.027,'投影外框',11,ink,True)
    txt(.372,y-.031,'加搜索余量',10)
    txt(.481,y,'→',20,blue,True)
    box(.525,y-.092,.207,.184,'#e9f1ff')
    txt(.628,y+.039,'共享编码器与父子头',12,blue,True,'center')
    txt(.628,y-.034,['[1, 4, 16, 54]','[4, 4, 16, 54]'][r],13,ink,True,'center')
    txt(.746,y,'→',20,blue,True)
    txt(.794,y+.038,['4 个 H（16 × 16）','16 个 H（8 × 8）'][r],13,teal,True)
    txt(.794,y-.031,['训练时有投影监督','仅推理，每块 1 点'][r],10)
txt(.04,.461,'↓  取出子块，用它的 H 在原图 B 上重新裁剪目标窗',11,teal,True)
box(.042,.035,.91,.106,'#eaf6f3')
txt(.057,.088,'只加载一次 joint.pt。两轮变化的是图像内容和批量大小，后面三维始终是 4 个象限 × 16 个位置 × 54 维特征。',11,teal,True)
save('scale')
base(7,'02    重新裁剪后，哪些点变准了？','同一对开发图像中的两个刻意选取的例子。青框标出下一轮源块及其预测投影，右侧数值为原图投影误差。')
for i,t in enumerate(['第一轮源块 32','第一轮目标窗','第二轮源块 16','第二轮目标窗','误差 / px']):
    txt([.04,.221,.43,.61,.803][i],.815,t,11,ink,True)
for r,name in enumerate(['gain','loss']):
    d=np.load(name+'.npz')
    y=.518-.32*r
    for i in range(4):
        j=i//2
        ax=fig.add_axes([[.04,.221,.43,.61][i],y,.16,.16*12/7])
        ax.imshow(d['src' if i%2==0 else 'dst'][j],cmap='gray',vmin=0,vmax=255,extent=(-1,1,-1,1))
        ax.set_ylim(1,-1);ax.axis('off')
        if i==0:
            u,v=np.sign(d['query'][0,0])
            ax.add_patch(Rectangle((min(0,u),min(0,v)),1,1,fc='none',ec='#21f8eb',lw=2.8))
        if i==1:
            xy=d['poly'][0,[0,1,3,2,0]]
            ax.plot(*xy.T,color='#21f8eb',lw=1.8)
        def mark(pt,kind,col):
            ax.plot(*pt,marker=kind,mfc='none',mec=col,ms=13,mew=2,path_effects=[pe.Stroke(linewidth=4,foreground='black'),pe.Normal()])
        if i%2: 
            mark(d['p'][j,2*j],'o','#ffbd38')
            mark(d['p'][j,3],'+','#72ff80')
        else: mark(d['query'][j,0],'+','white')
    c=[teal,rust][r]
    txt(.804,y+.225,['改善','退化'][r],14,c,True)
    txt(.804,y+.155,'%.2f → %.2f'%tuple(d['err'][[0,2]]),15,ink,True)
    txt(.804,y+.086,'根块 %d  /  点 %d'%(d['idx'],d['q']),10)
    txt(.804,y+.035,'目标边长 %.0f → %.0f'%tuple(d['side']),9)
txt(.04,.126,'白色十字  源查询点      橙色圆圈  当前预测      绿色十字  真值      青色框  下一轮区域',11,ink,True)
txt(.04,.06,'开发对 0147_0.5_0.7:577   /   两次都从原图采样。第二轮目标窗在投影外接框周围保留余量，显示尺寸已统一。',10)
save('cases')
data=json.loads(Path('fine.json').read_text())
base(6.3,'03    第二轮的收益主要来自哪里？','240 对开发图像  /  位姿 AUC@20，越高越好  /  误差线为 2,000 次图像对重采样得到的 95% 区间')
names=['joint','loop16','recurse8','Fine','recurse8Fine','H3Fine']
auc=lambda n:data['dev240'][n]['auc'][2]
txt(.04,.785,'各路径的位姿精度',13,ink,True)
txt(.553,.785,'配对差值与不确定性',13,ink,True)
ax=fig.add_axes([.22,.194,.247,.523]);ax.set(xlim=(65,82),ylim=(-.6,5.6),yticks=[],xticks=[65,70,75,80])
for i,(n,l) in enumerate(zip(names,['第一轮 32 → 16','再裁剪，保持 16','再裁剪，细分到 8','自训粗模型 + Fine','递归 + Fine','固定 H3 + Fine'])):
    col=[grey,blue,teal,grey,teal,ink][i]
    ax.plot(auc(n),5-i,'o',c=col,ms=9)
    ax.text(auc(n)+.6,5-i,f'{auc(n):.2f}',va='center',color=col,fontweight='bold')
    txt(.04,.194+.523*(5.6-i)/6.2,l,10.5,col,True)
ax.axhline(2.5,color='#b8cada',lw=1)
a=fig.add_axes([.557,.194,.39,.523]);a.set(xlim=(-4,10),ylim=(0,4),yticks=[],xticks=[-4,-2,0,2,4,6,8,10]);a.axvline(0,c=grey,ls='--')
for i,(u,v,l) in enumerate([('loop16','joint','重裁后再更新 16'),('recurse8','loop16','进一步细分到 8'),('recurse8Fine','recurse8','递归后接 Fine'),('recurse8Fine','H3Fine','递归与 H3 均接 Fine')]):
    lo,hi=data['paired_auc20_ci'][u+' minus '+v]
    diff=auc(u)-auc(v);y=3.27-i
    col=teal if lo>0 else grey
    a.plot([lo,hi],[y,y],lw=3,c=col);a.plot(diff,y,'o',c=col,ms=9)
    txt(.557,.194+.523*(y+.41)/4,l,10,ink,True)
    txt(.955,.194+.523*(y+.41)/4,f'{diff:+.2f}  [{lo:.2f}, {hi:.2f}]',10,col,True,'right')
for t in [a,ax]:
    t.spines[:].set_visible(False);t.tick_params(length=0,colors=grey);t.grid(axis='x',c=pale);t.set_axisbelow(True)
txt(.04,.063,'重裁与再次推理的合计收益较明确。细分到 8 的额外收益区间跨零，尚需同预算、多种子验证。',11,teal,True)
save('effects')
log=np.array([list(map(float,re.findall(r'\d+\.\d+',l))) for l in Path('epochs.txt').read_text().splitlines()])
base(5.5,'04    训练了哪一层？','仅在 32 → 16 上监督。每条曲线为对应分支的批次平均投影误差，截断上限 16 px。')
ax=fig.add_axes([.078,.22,.55,.535])
for v,c,l in zip(log.T,[blue,teal],['父 H','子 H']):
    ax.plot(np.arange(1,23),v,c=c,lw=2.5,marker='o',ms=4)
    ax.text(22.5,v[-1],f'{l}   {v[-1]:.4f}',color=c,fontproperties=bold,va='center')
ax.set(xlim=(.5,27.5),xticks=[1,4,7,10,13,16,19,22],ylim=(4.03,4.38))
ax.set_ylabel('px',color=grey);ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=grey);ax.grid(axis='y',c=pale)
box(.664,.21,.286,.55,'#edf3fa')
for i,t in enumerate(['同种子重训核验','128 对训练图像','16,588 个有效根块','22 轮，1,914 次更新','14 个权重张量逐值一致','960 行评估记录完全一致']):
    txt(.686,.7-i*.087,t,12,ink if i<4 else teal,i==0 or i>=4)
txt(.05,.088,'横轴为训练轮次。优化目标 = 子误差 + 0.25 × 父误差。复跑沿用相同缓存和种子，尚未检验多种子稳定性。',10.5)
save('training')
