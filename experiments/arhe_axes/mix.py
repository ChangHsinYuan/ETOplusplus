from fit import *
def mixed(seed):
    torch.manual_seed(seed)
    net=make('once')
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    blocks=[[],[]]
    for j in range(32):
        _,m,g,f,_=torch.load(f'train{j}.pt',weights_only=True)
        ok=(g[...,0]>=0).sum(1)>=2
        blocks[0].append((m[ok],g[ok],f[ok]))
        blocks[1].append(torch.load(f'small{j}.pt',weights_only=True))
    data=[tuple(map(torch.cat,zip(*v))) for v in blocks]
    for ep in range(22):
        logs=[]
        for i in range(87):
            losses=[]
            for (m,g,x),pts in zip(data,[q,local[0]]):
                k=torch.randint(len(m),(96,))
                v=g[k,:,0]>=0
                pred=project(m[k]@next(loop(net,x[k],'once',1)),pts)
                e=(pred-g[k]).norm(dim=-1).clamp_max(16)
                losses.append(((e*v).sum(1)/v.sum(1)).mean())
            loss=sum(losses)*.5
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            logs.append(loss.item())
        print(ep+1,np.mean(logs))
    torch.save(net.state_dict(),f'mix{seed}.pt')
if __name__=='__main__':mixed(int(sys.argv[2]))
