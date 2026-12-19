from fit import *
def recurse(ids,a,m,f,b,j,part):
    from eval_axis import trained
    seed=int(part[-2:])
    net=trained('mix' if part.startswith('mix') else 'once',seed)
    h=m@next(loop(net,f,'once',1))
    out={part+'_32':project(h,q)}
    # For each of the 16 original queries keep its own normalized coordinates.
    uv=q.clone()
    paths=torch.arange(len(ids))[:,None].expand(-1,16)
    for size in ([16,8,4,2,1] if part=="tree31" else [16,8]):
        start=time.perf_counter()
        quadrant=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
        code=paths*4+quadrant
        nodes,paths=torch.unique(code,return_inverse=True)
        paths=paths.reshape_as(code)
        uv=2*uv-corners[quadrant]
        c=children[nodes%4]
        idx=nodes//4
        a=a[idx]@c
        h=h[idx]@c
        ids=ids[idx]
        x=encode(b['img'],ids,a,h)
        d=next(loop(net,x,'once',1))
        pts=uv.expand(len(paths),-1,-1)
        old=project(h[paths],pts.unsqueeze(-2)).squeeze(-2)
        if size==16:assert (old-project(m@next(loop(net,f,'once',1)),q)).abs().max()<.002
        else:assert (old-last).abs().max()<.02
        h=h@d
        last=project(h[paths],pts.unsqueeze(-2)).squeeze(-2)
        out[f'{part}_{size}']=last
        print('cost',j,size,len(h),time.perf_counter()-start)
    return out
