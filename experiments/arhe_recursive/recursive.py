"""Evaluate at fixed query points. Shared zero-shot second level, no Fine."""
from joint import Joint
from p1 import torch,sys,root,order,project,local,cached,features,transforms,children,corners,csv
import time


def restore(x):
    return x.reshape(-1,16,2)[:,order.flatten().argsort()]


@torch.no_grad()
def run(rank):
    from loop_eval import score
    torch.set_num_threads(1)
    net = Joint()
    net.load_state_dict(torch.load('joint.pt',weights_only=True))
    net.eval()
    # Each 8px leaf has one query 5px from its top left corner.
    leaf = torch.full((1,2),.25)
    with open(f'rec{rank}.csv','w') as file:
        for j in range(rank,60,4):
            ids,m,g,k,f = cached('val',j)
            data = torch.load(root/f'val{j:03}.pt',weights_only=True,map_location='cpu')
            b = torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False,map_location='cpu')['batch']
            assert list(b['pair_key'])==list(k)==list(data['keys'])
            parent,h,gate = net.maps(m,f[8])
            out = {'joint_base':restore(project(parent,local)), 'joint':restore(project(h,local))}
            a = transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
            source = (a[:,None]@children).flatten(0,1)
            target = h.flatten(0,1)
            ix = ids.repeat_interleave(4)
            zero = restore(project(target[:,None]@children,leaf))
            assert (zero-out['joint']).abs().max()<.01
            preds = []
            t = time.perf_counter()
            for i in torch.arange(len(ix)).split(96):
                x = features(data['img'],ix[i],target[i],8,source[i])
                maps = net.maps(target[i],x)
                preds.append(torch.stack([project(z,leaf) for z in maps[:2]]))
            for name,p in zip(['loop16','recurse8'],torch.cat(preds,1)):
                out[name] = restore(p)
            print(j,len(ix),time.perf_counter()-t,float(gate.mean()))
            torch.save((ids,out,g),f'cache/rec{j}.pt')
            score(csv.writer(file),j,b,ids,g,out)
            file.flush()

if __name__=='__main__':
    run(int(sys.argv[3]))
