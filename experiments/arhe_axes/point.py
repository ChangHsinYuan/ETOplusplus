from eval_axis import *
@torch.no_grad()
def check(rank):
    net=trained('once',31)
    with open(f'point_{rank}.csv','w') as file:
        for j in range(rank,60,16):
            ids,a,m,g,b=raw('val',j)
            batch=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
            assert list(b['keys'])==list(batch['pair_key'])
            f=torch.load(f'val{j}.pt',weights_only=True)[3]
            h=m@next(loop(net,f,'once',1))
            ix=ids
            uv=q.clone()
            paths=torch.arange(len(ids))[:,None].expand(-1,16)
            out={}
            for size in [16,8,4,2,1]:
                quadrant=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
                nodes,paths=torch.unique(paths*4+quadrant,return_inverse=True)
                paths=paths.reshape(-1,16)
                uv=2*uv-corners[quadrant]
                c=children[nodes%4]
                idx=nodes//4
                a,h,ix=a[idx]@c,h[idx]@c,ix[idx]
                scale=max(1,4/size)
                z=torch.diag(torch.tensor([scale,scale,1.]))
                x=encode(b['img'],ix,a@z,h@z)
                d=next(loop(net,x,'once',1))
                if size<4:
                    step=torch.eye(3).repeat(len(d),1,1)
                    step[:,:2,2]=d[:,:2,2]*scale
                    h=h@step
                    out[f'point{size}']=project(h[paths],uv[None,:,None,:]).squeeze(-2)
                else:h=h@d
            score(csv.writer(file),j,batch,ids,g,out)
            file.flush()
            print(j)
check(int(sys.argv[2]))
