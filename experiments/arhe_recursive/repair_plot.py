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
D=json.loads(Path('repair.json').read_text())
base(6.4,'续训能提高整体精度，能否找回窗口外的点？','240 对开发图像   /   固定第一轮，第二轮读出 16 像素父块   /   不接 Fine')
for i,(x,t) in enumerate(zip([.04,.27,.52,.765],['第二轮方案','原图 AUC@20','半分辨率 AUC@20','困难点命中数  < 1 px'])):
    txt(x,.777,t,11,ink,True)
for i,(n,t) in enumerate(zip(['base','same','transfer','resolution','blend','context','combo'],['原始模型','仅 32 续训','仅 16 续训','原图与半分辨率混合','32 与 16 混合','双尺度上下文','32/16 混合 + 上下文'])):
    y=.702-i*.078
    if i%2==0:box(.04,y-.028,.92,.056,pale)
    c=teal if i in (4,6) else ink
    txt(.05,y,t,11,c,True)
    keys=[n+s for s in (['','1221','1222'] if n in ['blend','combo'] else [''])]
    for j,x in enumerate([.27,.52]):
        v=[D[k+('_half' if j else '')]['auc'][2] for k in keys if k+('_half' if j else '') in D]
        if not v:txt(x,y,'未测',10);continue
        m=np.mean(v)
        box(x,y-.006,(m-70)*.021,.012,c if i in (4,6) else blue)
        txt(x+.157,y,f'{m:.2f}',11,c,True)
    txt(.79,y,' / '.join(str(D[k]['h1']) for k in keys),11,c,True)
txt(.04,.131,'混合尺度两行显示三个续训种子的 AUC 均值，命中数分列。其他行只跑一个种子。条形从 70 起。',10)
txt(.04,.062,'困难集为默认扩窗新增覆盖的 37,921 个有效点。半分辨率只改变第二轮原始图像，第一轮几何预测保持不变。',10)
save('repair_results')
