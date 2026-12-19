from recursive import *
from loop_eval import score
from p1 import np

@torch.no_grad()
def runpad(rank):
    torch.set_num_threads(1)
    net=Joint()
    net.load_state_dict(torch.load('joint.pt',weights_only=True))
    net.eval()
    with open(f'pad{rank}.csv','w') as file:
        for j in range(rank,60,12):
            ids,m,g,k,f=cached('val',j)
            data=torch.load(root/f'val{j:03}.pt',weights_only=True)
            b=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
            assert list(k)==list(data['keys'])==list(b['pair_key'])
            a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
            _,h,_=net.maps(m,f[8])
            src=(a[:,None]@children).flatten(0,1)
            dst=h.flatten(0,1)
            ix=ids.repeat_interleave(4)
            def window(scale,mult,pad):
                poly=project(dst,corners*scale)
                lo,hi=poly.amin(1),poly.amax(1)
                return transforms((lo+hi)/2,(hi-lo).amax(1)*mult/2+pad)
            wide=window(2,1.5,8)
            cfg={f'S{p}':(1+p/8,wide) for p in (0,2,4,6,8)}
            cfg.update({f'T{p}':(1,window(1,1.5,p)) for p in (0,4,8,16)})
            cfg['tight']=(1,window(1,1,0))
            out={}
            for name in np.random.default_rng(311+j).permutation(list(cfg)).tolist():
                scale,w=cfg[name]
                z=torch.diag(torch.tensor([scale,scale,1.]))
                start=time.perf_counter()
                values=[]
                for i in torch.arange(len(ix)).split(96):
                    x=features(data['img'],ix[i],dst[i]@z,8,src[i]@z,w[i])
                    p,_,_=net.maps(dst[i]@z,x)
                    base=p[:,0]@torch.linalg.inv(children[0])
                    values.append(project(base,local[0]/scale))
                out[name]=restore(torch.cat(values))
                print(j,name,len(ix),time.perf_counter()-start)
            _,old,_=torch.load(f'cache/rec{j}.pt',weights_only=True)
            assert (old['loop16']-out['T8']).abs().max()<.002
            out['T8']=old['loop16']
            torch.save((ids,g,out,cfg,src,dst),f'cache/pad{j}.pt')
            score(csv.writer(file),j,b,ids,g,out)
            file.flush()
runpad(int(sys.argv[3]))
