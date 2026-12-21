from eval_axis import *
from e4_stats import auc,read,compare
from pathlib import Path
p=Path('diag')
def errors():
    table=torch.zeros(5,5,dtype=torch.long)
    # rows: error before; cols: total, improved, worsened, entered <1px, entered <3px.
    for j in range(60):
        ids,g,a,b,k=torch.load(p/f'pairs{j}.pt',weights_only=True)
        valid=g[...,0]>=0
        err=(a-g).norm(dim=-1)
        after=(b-g).norm(dim=-1)
        _,_,_,_,raw_data=raw('val',j)
        assert list(k)==list(raw_data['keys'])
        low=0
        for i,high in enumerate((1,3,8,16,float('inf'))):
            z=valid&(err>=low)&(err<high)
            table[i]+=torch.stack([z.sum(),(z&(after<err)).sum(),(z&(after>err)).sum(),
                                    (z&(err>=1)&(after<1)).sum(),(z&(err>=3)&(after<3)).sum()])
            low=high
    return table.tolist()
def images():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    cases=[]
    for j in [0,3,8,15,19,27,30,42,48,56]:
        ids,g,a,b,k=torch.load(p/f'pairs{j}.pt',weights_only=True)
        src=project(transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16),q)
        _,_,_,_,raw_data=raw('val',j)
        before=(a-g).norm(dim=-1)
        after=(b-g).norm(dim=-1)
        for low,high,color,label in [(1,3,'#ed9628','Near correction'),(3,16,'#1d9e80','Larger correction')]:
            if sum(x[-1]==label for x in cases)>=3:continue
            ok=(g[...,0]>=0)&(before>=low)&(before<high)&(after<1)
            if not ok.any():continue
            row,col=(before-after).masked_fill(~ok,-100).argmax().item()//16,(before-after).masked_fill(~ok,-100).argmax().item()%16
            image=raw_data['img'][int(ids[row]//300)][1].numpy()
            cases.append((image,g[row,col],a[row,col],b[row,col],color,label))
    for ax,line in zip(axs.flat,cases):
        im,tgt,before,after,color,label=line
        h,w=im.shape
        ax.imshow(im,cmap='gray',extent=(0,640,480,0))
        for point,marker,c,name in [(tgt,'+','white','GT'),(before,'o','#ec6b31','222'),(after,'x','#43eacc','222 + Fine')]:
            ax.scatter(*point,marker=marker,c=c,label=name,s=45,linewidths=1.5)
        cx,cy=tgt
        ax.set(xlim=(cx-14,cx+14),ylim=(cy+14,cy-14),title=f'{label}  {(before-tgt).norm():.1f} → {(after-tgt).norm():.1f} px')
        ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
    axs.flat[0].legend(loc='lower left',fontsize=7)
    fig.savefig(p/'cases.png',dpi=150)
def summary():
    t=errors()
    assert sum(r[0] for r in t)==294415
    z=read(sorted(p.glob('fine*.csv')))
    orig=read(sorted(Path('e3').glob('s31_*.csv')))['222']
    assert set(z)=={'222Fine'}
    seeds=[read(sorted(Path('retrain').glob('holdout*.csv')))]
    seeds += [read(sorted(p.glob(f'holdout{s}_*.csv'))) for s in (32,33)]
    direct=seeds[0]['direct']
    assert all(np.array_equal(v['direct'],direct) for v in seeds)
    hold={k:np.stack([s[k] for s in seeds]) for k in ('111','211')}
    out={'error_bins':t,'fine_vs_geometry':compare(z['222Fine'],orig),
         'holdout':{k:{'auc':auc(v[...,0],20).tolist(),'paired':compare(v,direct)} for k,v in hold.items()},
         'direct_holdout':float(auc(direct[:,0],20))}
    (p/'summary.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':
    summary()
    images()
