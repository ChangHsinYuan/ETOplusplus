from repair import *
import time
from loop_eval import score
torch.set_num_threads(1)
@torch.no_grad()
def run(r):
    models={}
    for n in ['blend1221','blend1222','combo','combo1221','combo1222']:
        model=loadnet(n)
        if n!='base':
            path=Path(f'recovery/{n}.pt')
            for _ in range(120):
                if path.exists():break
                time.sleep(2)
            model.load_state_dict(torch.load(path,weights_only=True))
        models[n]=model.eval()
    with open(f'recovery/check{r}.csv','w') as file:
        for j in range(r,60,16):
            ids,m,g,k,f,h,z=read('val',j)
            d=torch.load(f'recovery/dval{j}.pt',weights_only=True)
            b=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
            assert list(k)==list(b['pair_key'])
            out={}
            for n,net in models.items():
                x=z[2] if n.startswith('combo') else d if n in ('search','all') else None
                v=z[3] if x is not None or n=='window' else z[0]
                out[n]=restore(net.predict(h,v,x,local[0]))
                if n.startswith('blend'):
                    out[n+'_half']=restore(net.predict(h,z[1],None,local[0]))



            torch.save(out,f'recovery/checkpred{j}.pt')
            score(csv.writer(file),j,b,ids,g,out)
            file.flush()
            print(j)
run(int(sys.argv[3]))
