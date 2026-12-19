from joint import Joint
from p1 import *
net=Joint()
net.load_state_dict(torch.load('joint.pt',weights_only=True))
net.eval()
with torch.no_grad():
    ids,m,g,k,f=cached('val',0)
    img=torch.load(root/'val000.pt',weights_only=True)['img']
    ii,out,gt=torch.load('cache/rec0.pt',weights_only=True)
    assert torch.equal(ii,ids) and torch.equal(g,gt)
    base,h,_=net.maps(m,f[8])
    assert torch.allclose(net(m,f[8])[1],out['joint'])
    a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
    def win(z):
        poly=project(z,corners)
        lo,hi=poly.amin(1),poly.amax(1)
        return transforms((lo+hi)/2,(hi-lo).amax(1)*.75+8)
    def uv(z,p):
        return project(torch.linalg.inv(z),p)
    e=torch.stack([(out[key]-gt).norm(dim=-1) for key in ['joint','loop16','recurse8']])
    for tag,mask in [('gain',(e[0]>1.5)&(e[2]<.7)),('loss',(e[0]<.85)&(e[2]>1.35))]:
        mask &= (gt[...,0]>=0) & (e.amax(0)<6)
        r,q=mask.nonzero().T
        c=order.flatten().argsort()[q]//4
        aa=(a[r]@children[c])
        bb=win(h[r,c])
        src=sample(img,ids[r],0,aa)
        dst=sample(img,ids[r],1,bb)
        quality=src.std((1,2))*dst.std((1,2))
        for l in quality.argsort(descending=True):
            j,t,u=r[l],q[l],c[l]
            z=torch.stack([a[j],aa[l]])
            b=torch.stack([win(m[j:j+1])[0],bb[l]])
            pp=torch.stack([out[key][j,t] for key in ['joint','loop16','recurse8']]+[gt[j,t]])
            p=uv(b,pp)
            if p.abs().max()>.88:continue
            s=project(a[j],(grid(4)*.5-11/16))[t]
            print(tag,k[ids[j]//300],ids[j],t,e[:,j,t])
            np.savez(tag+'.npz',src=sample(img,ids[j].repeat(2),0,z),dst=sample(img,ids[j].repeat(2),1,b),query=uv(z,s[None]),p=p,poly=uv(b,project(h[j,u],corners)),err=e[:,j,t],pair=k[ids[j]//300],idx=int(ids[j]%300),q=int(t),side=b[:,0,0]*2)
            break
