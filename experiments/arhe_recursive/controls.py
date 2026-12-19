from recursive import *
from p1 import Head,grid
from loop_eval import score

@torch.no_grad()
def test(rank):
    torch.set_num_threads(1)
    net,sub = Joint(),Head()
    for model,path in [(net,'joint.pt'),(sub,'child8.pt')]:
        model.load_state_dict(torch.load(path,weights_only=True))
        model.eval()
    with open(f'ctrl{rank}.csv','w') as file:
        for j in range(rank,60,6):
            ids,m,g,k,f=cached('val',j)
            data=torch.load(root/f'val{j:03}.pt',weights_only=True)
            b=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
            assert list(k)==list(data['keys'])==list(b['pair_key'])
            a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
            parent,h,_=net.maps(m,f[8])
            wide=torch.diag(torch.tensor([2.,2.,1.]))
            out={}
            for name in ['fixed','wide','narrow','independent']:
                src=a[:,None]@children
                dst=h
                ix=ids.repeat_interleave(4)
                if name=='fixed':
                    src=a
                    dst=parent[:,0]@torch.linalg.inv(children[0])
                    ix=ids
                elif name=='wide':
                    src,dst=src@wide,dst@wide
                elif name=='independent':
                    dst=sub(m,f[8],True)
                    assert torch.allclose(restore(project(dst,local)),sub(m,f[8]))
                src,dst=src.reshape(-1,3,3),dst.reshape(-1,3,3)
                start=time.perf_counter()
                values=[]
                for i in torch.arange(len(ix)).split(96):
                    x=features(data['img'],ix[i],dst[i],8,src[i])
                    if name=='independent':
                        z=sub(dst[i],x,True)
                        y=project(z,torch.full((1,2),.25))
                    else:
                        p,z,_=net.maps(dst[i],x)
                        if name=='fixed':
                            y=project(z,local)
                        else:
                            base=p[:,0]@torch.linalg.inv(children[0])
                            q=local[0]/(2 if name=='wide' else 1)
                            y=project(base,q)
                    values.append(y)
                out[name]=restore(torch.cat(values))
                print(j,name,len(ix),time.perf_counter()-start)
            _,old,_=torch.load(f'cache/rec{j}.pt',weights_only=True)
            assert (old['loop16']-out['narrow']).abs().max()<.002
            out['narrow']=old['loop16']
            score(csv.writer(file),j,b,ids,g,out)
            file.flush()

test(int(sys.argv[3]))
