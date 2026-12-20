from route_policy import *
@torch.no_grad()
def run():
    saved=torch.load('e4/router.pt',weights_only=True)
    mean,scale=saved['mean'],saved['scale']
    model=nn.Sequential(nn.Linear(mean.numel(),48),nn.GELU(),nn.Linear(48,4))
    model.load_state_dict(saved['model'])
    model.eval()
    for j in range(60):
        out={}
        for seed in SEEDS:
            ids,g,p,x,err,count,keys=load('val',seed,j)
            gain=F.pad(model((x-mean)/scale),(1,0)).numpy()
            for budget in (8,22):
                action=torch.zeros(len(ids),dtype=torch.long)
                for i in range(4):
                    idx=torch.where(ids//300==i)[0]
                    action[idx]=torch.from_numpy(allocate(gain[idx.numpy()],budget))
                out[f'learned{budget}_{seed}']=p[torch.arange(len(ids)),action]
        torch.save((ids,out),f'e4/fine_inputs{j}.pt')
if __name__=='__main__':run()
