from inputs import *
class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(192+8+32,96),nn.GELU(),nn.Linear(96,32),nn.GELU())
        self.head=nn.Linear(32,8)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,x,d,h,mode):
        t=(d/d[:,2:3,2:3]-torch.eye(3)).flatten(1)[:,:8]
        if mode=='once': t=torch.zeros_like(t)
        if mode in ('once','geom'):h=torch.zeros_like(h)
        y=self.mlp(torch.cat([x,t,h],1))
        if mode in ('skip','stack'):y=y+h
        z=self.head(y).tanh()*x.new_tensor([.12,.12,.42,.12,.12,.42,.05,.05])
        return d@(torch.eye(3)+F.pad(z,(0,1)).reshape(-1,3,3)),y
def init(x):
    return torch.eye(3).expand(len(x),3,3),x.new_zeros(len(x),32)
def make(mode):
    first=Step()
    return nn.ModuleList([first]+([copy.deepcopy(first) for _ in range(2)] if mode=='stack' else []))
def loop(net,x,mode,n):
    d,h=init(x)
    for r in range(n):
        d,h=net[r%len(net)](x,d,h,mode)
        yield d
def train(mode,seed):
    torch.manual_seed(seed)
    net=make(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    data=[]
    for j in range(32):
        ids,m,g,f,k=torch.load(f'train{j}.pt',weights_only=True)
        assert list(k)==[r[1] for r in manifest['train128'][4*j:4*j+4]]
        ok=(g[...,0]>=0).sum(1)>=2
        data.append((m[ok],g[ok],f[ok]))
    m,g,f=map(torch.cat,zip(*data))
    print(mode,seed,len(m),sum(p.numel() for p in net.parameters()))
    for ep in range(22):
        losses=[]
        for ix in torch.randperm(len(m)).split(192):
            v=g[ix,:,0]>=0
            outputs=torch.stack([project(m[ix]@d,q) for d in loop(net,f[ix],mode,1 if mode=='once' else 3)])
            e=(outputs-g[ix]).norm(dim=-1).clamp_max(16)
            loss=((e*v).sum(-1)/v.sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        print(ep+1,np.mean(losses))
    torch.save(net.state_dict(),f'{mode}{seed}.pt')
if __name__=='__main__':train(sys.argv[2],int(sys.argv[3]))
