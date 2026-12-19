from p1 import *
torch.set_num_threads(1)
def group(x):return x[:,order].reshape(-1,4,2)
a=[]
for j in range(60):
    ids,g,out,cfg,src,dst=torch.load(f'cache/pad{j}.pt',weights_only=True)
    y=group(g)
    valid=y[...,0]>=0
    loc=project(torch.linalg.inv(dst),y)
    q=local[0]
    cols=[(loc.abs().amax(-1)<=1),((loc-q).abs().amax(-1)<=.375)]
    for key in ['tight','T8','T16']:
        cols.append(project(torch.linalg.inv(cfg[key][1]),y).abs().amax(-1)<=1)
    for key in ['tight','T8','T16','S0','S8']:
        cols.append((group(out[key])-y).norm(dim=-1))
    a.append(torch.stack([c[valid] for c in cols]))
poly,radius,tight,t8,t16,e0,e8,e16,s0,s8=torch.cat(a,1)
res={}
for key,x in [('outside_projected_quad',poly==0),('rescued_window',(tight==0)&(t8==1)),('extra16',(t8==0)&(t16==1)),('always_inside',tight==1)]:
    res[key]=dict(count=int(x.sum()),within_candidate_centers=int(radius[x].sum()),hits=[int((e[x]<1).sum()) for e in (e0,e8,e16)],p3=[int((e[x]<3).sum()) for e in (e0,e8,e16)])
res['source_changes']=dict(better=int((s0-s8>1).sum()),worse=int((s8-s0>1).sum()))
print(res)
Path('pad_groups.json').write_text(json.dumps(res,indent=2))
