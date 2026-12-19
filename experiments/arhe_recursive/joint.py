"""P1.5: shared encoder, global residual and gated local corrections."""
from p1 import Head,torch,nn,F,pos,corners,children,local,project,order,cached,sys,np

class Joint(Head):
    def __init__(self):
        super().__init__()
        self.sub = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,9))
        nn.init.zeros_(self.sub[-1].weight)
        nn.init.zeros_(self.sub[-1].bias)

    def maps(self,m,f):
        x = self.encode(f)
        flat = x.flatten(1,2)
        att = self.att(x)
        w = att.flatten(1,2).softmax(1)
        mom = F.pad(pos.flatten(0,1),(1,0),value=1).T@(flat*w)
        ctx = flat.mean(1)
        z = self.read(torch.cat([mom.flatten(1),ctx],1)).tanh()
        scale = z.new_tensor([.12,.12,.28,.12,.12,.28,.05,.05])
        base = m@(torch.eye(3)+F.pad(z*scale,(0,1)).reshape(-1,3,3))
        basis = F.pad((pos-corners[:,None]*.5)*2,(1,0),value=1)
        moments = (basis.mT@(x*att.softmax(2))).flatten(2)
        sub = self.sub(torch.cat([moments,ctx[:,None].expand(-1,4,-1)],-1))
        gate = sub[...,8:].sigmoid()
        step = sub[...,:8].tanh()*scale*gate
        d = torch.eye(3)+F.pad(step,(0,1)).reshape(-1,4,3,3)
        parent = base[:,None]@children
        return parent,parent@d,gate

    def forward(self,m,f):
        return [project(h,local).flatten(1,2)[:,order.flatten().argsort()]
                for h in self.maps(m,f)[:2]]

def train():
    torch.manual_seed(1219)
    net = Joint()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    data = []
    for j in range(32):
        _,m,g,_,f = cached('train',j)
        ok = (g[...,0]>=0).sum(1)>=2
        data.append((m[ok],g[ok],f[8][ok]))
    m,g,f = map(torch.cat,zip(*data))
    for ep in range(22):
        logs = []
        for i in torch.randperm(len(m)).split(192):
            v = g[i,:,0]>=0
            err = (torch.stack(net(m[i],f[i]))-g[i]).norm(dim=-1).clamp_max(16)
            loss = ((err*v).sum(-1)/v.sum(-1)).mean(1)
            opt.zero_grad()
            (loss[1]+.25*loss[0]).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            logs.append(loss.detach())
        print(ep+1,torch.stack(logs).mean(0))
    torch.save(net.state_dict(),'joint.pt')

if __name__=='__main__':
    train()
