"""Train a small gain predictor and score fixed, random, learned and oracle paths."""
from route_data import *
from loop_eval import score
from collections import defaultdict
torch.set_num_threads(1)

def load(split,seed,j):
    return torch.load(f'e4/{split}{seed}_{j}.pt',weights_only=True)

def fit_router():
    torch.manual_seed(44)
    samples=[load('train',31,j) for j in range(32)]
    x,y,n=(torch.cat([row[i] for row in samples]) for i in (3,4,5))
    mask=n>=2
    x,y=x[mask],y[mask]
    y=y[:,:1]-y
    mean=x.mean(0)
    scale=x.std(0).clamp_min(.0001)
    x=(x-mean)/scale
    model=nn.Sequential(nn.Linear(x.shape[1],48),nn.GELU(),nn.Linear(48,4))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for ep in range(20):
        losses=[]
        for idx in torch.randperm(len(x)).split(192):
            loss=F.smooth_l1_loss(model(x[idx]),y[idx,1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(ep+1,float(np.mean(losses)),flush=True)
    return model.eval(),mean,scale

def allocate(gain,budget):
    """Approximate the per-pair multiple-choice knapsack by pricing each window."""
    n=len(gain)
    target=budget*n
    if not n:return np.zeros(0,dtype=np.int64)
    gain=gain-np.minimum(gain.min(axis=1,keepdims=True),0)
    lo,hi=0.,16.
    indices=np.arange(n)
    for _ in range(28):
        mid=(lo+hi)/2
        choice=(gain-mid*COST).argmax(1)
        if COST[choice].sum()>target:lo=mid
        else:hi=mid
    choice=(gain-hi*COST).argmax(1)
    remaining=target-COST[choice].sum()
    for _ in range(remaining):
        dc=COST[None]-COST[choice,None]
        dg=gain-gain[indices,choice,None]
        mask=(dc>0)&(dc<=remaining)&(dg>0)
        if not mask.any():break
        rank=np.where(mask,dg/np.maximum(dc,1),-np.inf)
        i,k=np.unravel_index(rank.argmax(),rank.shape)
        remaining-=dc[i,k]
        choice[i]=k
    assert COST[choice].sum()<=target
    return choice

@torch.no_grad()
def evaluate():
    saved=torch.load('e4/router.pt',weights_only=True)
    mean,scale=saved['mean'],saved['scale']
    model=nn.Sequential(nn.Linear(mean.numel(),48),nn.GELU(),nn.Linear(48,4))
    model.load_state_dict(saved['model'])
    model.eval()
    rank=int(sys.argv[2])
    for seed in SEEDS:
        with open(f'e4/route{seed}_{rank}.csv','w') as result,open(f'e4/cost{seed}_{rank}.csv','w') as cost:
            cost_writer=csv.writer(cost)
            for j in range(rank,60,24):
                ids,g,p,x,err,count,keys=load('val',seed,j)
                b=torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False)['batch']
                assert list(keys)==list(b['pair_key'])
                gain=F.pad(model((x-mean)/scale),(1,0)).numpy()
                truth=(err[:,:1]-err).numpy()
                out={name:p[:,i] for i,name in enumerate(ACTIONS)}
                indices=torch.arange(len(ids))
                for budget in (8,22):
                    policies=defaultdict(lambda:torch.zeros(len(ids),dtype=torch.long))
                    for i in range(4):
                        idx=torch.where(ids//300==i)[0]
                        if not len(idx):continue
                        for mode,values in [('oracle',truth),('learned',gain)]:
                            action=allocate(values[idx.numpy()],budget)
                            policies[mode+str(budget)][idx]=torch.from_numpy(action)
                            for rep in range(3):
                                rng=np.random.default_rng(4000+j*50+i*5+rep)
                                if mode=='learned':
                                    policies[f'random{budget}_{rep}'][idx]=torch.from_numpy(rng.permutation(action))
                    for name,action in policies.items():
                        out[name]=p[indices,action]
                        for i in range(4):
                            sub=action[ids//300==i]
                            cost_writer.writerow([j*4+i,name,len(sub),*torch.bincount(sub,minlength=len(COST)).tolist()])
                score(csv.writer(result),j,b,ids,g,out)
                result.flush()
                cost.flush()
if __name__=='__main__':
    if sys.argv[2]=='fit':
        model,mean,scale=fit_router()
        torch.save(dict(model=model.state_dict(),mean=mean,scale=scale),'e4/router.pt')
    else:
        evaluate()


