from fit import *
from loop_eval import score
torch.set_num_threads(1)
def trained(mode,seed):
    net=make(mode)
    net.load_state_dict(torch.load(f'{mode}{seed}.pt',weights_only=True))
    return net.eval()
@torch.no_grad()
def run(rank,part):
    with open(f'{part}_{rank}.csv','w') as file:
        for j in range(rank,60,20):
            ids,a,m,g,b=raw('val',j)
            ii,mm,gg,f,k=torch.load(f'val{j}.pt',weights_only=True)
            assert torch.equal(ids,ii) and torch.equal(m,mm) and torch.equal(g,gg)
            batch=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
            assert list(batch['pair_key'])==list(k)==list(b['keys'])
            out={}
            if part=='explicit':
                for seed in [31,32,33]:
                    for mode in ['geom','state','skip','stack']:
                        net=trained(mode,seed)
                        for r,d in enumerate(loop(net,f,mode,3 if seed!=31 or mode=='stack' else 5),1):
                            if r==3 or seed==31 and r in (1,2,5) and mode!='stack':
                                out[f'{mode}{seed}_{r}']=project(m@d,q)
            elif part=='basic':
                out['raw']=project(m,q)
                for seed in [31,32,33]:
                    net=trained('once',seed)
                    h=m
                    for r in range(1,6 if seed==31 else 2):
                        x=f if r==1 else encode(b['img'],ids,a,h)
                        h=h@next(loop(net,x,'once',1))
                        if r!=4:out[f'warp{seed}_{r}']=project(h,q)
                torch.save((ids,{'H1':out['warp31_1']}),f'e0_{j}.pt')
            else:
                from tree_axis import recurse
                if part=='more':
                    for path in ['tree32','tree33','mix31','mix32','mix33']:
                        out.update(recurse(ids,a,m,f,b,j,path))
                else:
                    out=recurse(ids,a,m,f,b,j,part)
            score(csv.writer(file),j,batch,ids,g,out)
            file.flush()
            print(j)
if __name__=='__main__':run(int(sys.argv[2]),sys.argv[3])
