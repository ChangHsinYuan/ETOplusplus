"""P4 offline allocation. Replay cached calls only, no latency claim."""
from p1 import torch,root,sys,csv,cached
from loop_eval import score
torch.set_num_threads(1)
rank = int(sys.argv[3])
with open(f'budget{rank}.csv','w') as file:
    for j in range(rank,60,4):
        ids,m,g,k,f = cached('val',j)
        other,out,labels = torch.load(f'cache/rec{j}.pt',weights_only=True)
        b = torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False,map_location='cpu')['batch']
        assert torch.equal(ids,other) and list(b['pair_key'])==list(k) and torch.equal(g,labels)
        # Use only first-pass evidence. Group whole 32px roots for batching.
        reliability = f[8][...,51].mean((1,2))
        rng = torch.Generator().manual_seed(1219+j)
        pred = {}
        for name,value in [('strong',reliability),('weak',-reliability),
                           ('random',torch.rand(len(ids),generator=rng))]:
            take = torch.zeros_like(ids,dtype=torch.bool)
            for i in range(4):
                idx = torch.where(ids//300==i)[0]
                take[idx[value[idx].topk(len(idx)//2).indices]] = True
            pred[name] = torch.where(take[:,None,None],out['recurse8'],out['joint'])
        score(csv.writer(file),j,b,ids,g,pred)
        file.flush()
        print(j,len(ids),take.sum().item())
