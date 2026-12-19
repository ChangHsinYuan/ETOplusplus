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
D=json.loads(Path('padding.json').read_text())
base(7.3,'ARHE    留多少上下文，才能同时看得见、配得准？','240 对开发图像   /   294,415 个有效查询点   /   第二轮读出 16 块的父 H，不接 Fine')
for i,names in enumerate([['S0','S2','S4','S6','S8'],['tight','T0','T4','T8','T16']]):
    x=.076+i*.49
    txt(x-.02,.806,['A   固定目标宽窗，改变源图范围','B   固定源块 16，改变目标搜索窗'][i],14,ink,True)
    labels=[['16','20','24','28','32'],['1.0L','1.5L','+4','+8','+16']][i]
    for r in range(2):
        ax=fig.add_axes([x,.526-r*.34,.381,.218])
        ax.set_xlim(-.3,4.3)
        series=[([D[n]['auc'][2] for n in names],teal)] if r==0 else [([D[n]['coverage'] for n in names],blue)] if i else [([D[n][k] for n in names],c) for k,c in [('edge',rust),('inner',blue)]]
        allv=np.array([v for v,c in series])
        gap=max(1.4,np.ptp(allv))
        ax.set_ylim(allv.min()-.33*gap,allv.max()+.34*gap)
        for z,(v,c) in enumerate(series):
            ax.plot(v,'o-',color=c,ms=7,lw=2.3)
            for j,val in enumerate(v):
                dy=-15 if len(series)==2 and val<series[1-z][0][j] else 8
                ax.annotate(f'{val:.2f}',(j,val),xytext=(0,dy),textcoords='offset points',ha='center',color=c,fontsize=10,weight='bold')
        ax.set_xticks(range(5),labels)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=grey)
        ax.grid(axis='x',c=pale);ax.set_axisbelow(True)
        if r==0:txt(x-.01,.755,'AUC@20',10,teal,True)
        elif i:txt(x-.01,.42,'真值落入目标方窗的比例（%）',11,blue,True)
        else:
            txt(x-.01,.42,'1 px 内（%）',10,ink,True)
            txt(x+.115,.42,'距边 3 px',10,rust,True)
            txt(x+.23,.42,'距边 5 px',10,blue,True)
txt(.05,.102,'左图横轴为源窗口边长。右图 L 为投影外接框长边，+4、+8、+16 表示从 1.5L 开始，每边再追加的像素。',10)
txt(.05,.046,'两列分别控制变量，不共用基准窗口。覆盖率只衡量真值是否在裁剪框内，不能保证局部相关性搜索命中。',10)
save('padding_view')
for tag in ['recover','hurt','context']:
    if not Path('example_'+tag+'.npz').exists(): continue
    d=np.load('example_'+tag+'.npz')
    titles={'recover':'目标窗扩展后，原本在窗外的点能否找回？','hurt':'源图多看一圈后，预测反而偏离真值','context':'源图多看一圈后，预测更接近真值'}
    base(6,titles[tag],f"开发对 {d['pair']}    /    根块 {d['cell']}    /    子块 {d['sub']}    /    查询 {d['q']}    /    按误差变化选取的单点示例")
    for row in range(2):
        x=.045+row*.48
        title=(['紧贴投影外接框','1.5 L，另加每边 8 px'] if tag=='recover' else ['源窗口 16 × 16','源窗口 32 × 32'])[row]
        txt(x,.765,title,14,ink,True)
        for side,key in enumerate(['src','dst']):
            ax=fig.add_axes([x+side*.217,.307,.207,.414])
            ax.imshow(d[key][row],cmap='gray',vmin=0,vmax=255,extent=(-1,1,-1,1))
            ax.set_ylim(1,-1);ax.axis('off')
            def marker(pt,m,c):
                ax.plot(*pt,marker=m,ms=14,mfc='none',mec=c,mew=2.2,path_effects=[pe.Stroke(linewidth=4,foreground='black'),pe.Normal()])
            if side==0:
                marker(d['pt'][row],'+','white')
                if tag!='recover' and row:
                    ax.add_patch(Rectangle((-.5,-.5),1,1,ec='#00eee0',fc='none',lw=2))
            else:
                gt=d['xy'][row,0]
                marker(d['xy'][row,row+1],'o','#ffbf36')
                if max(abs(gt))>1:
                    ax.annotate('GT',xy=gt/max(abs(gt))*.995,xytext=gt/max(abs(gt))*.48,arrowprops=dict(arrowstyle='->',color='#92ff74',lw=2),color='#92ff74',weight='bold',bbox=dict(fc=ink,ec='none'))
                else:marker(gt,'+','#92ff74')
        txt(x,.251,'源图查询点',10)
        txt(x+.217,.251,'目标窗边长 %.1f px'%d['side'][row],10)
        txt(x,.156,'投影误差   %.2f px'%d['err'][row],17,teal if d['err'][row]==min(d['err']) else rust,True)
    txt(.045,.058,'白十字为源点，橙圈为预测，绿十字为真值。'+('绿色箭头指向窗外真值。扩大窗口与采样分辨率同时变化。' if tag=='recover' else '青框为原 16 块。目标方窗固定，网络按当前源窗口重新对齐。'),10)
    save('pad_'+tag)
