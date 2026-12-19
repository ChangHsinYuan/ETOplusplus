from recovery_cache import *
from recursive import restore
torch.set_num_threads(1)
names=['base','same','transfer','window','blend','resolution','context','search','range','split','all','scratch']
class Repair(Joint):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.extra=nn.Linear(54,54,bias=False)
        nn.init.zeros_(self.extra.weight)
        self.shift=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))
        self.shift.load_state_dict({k:(v[[2,5]] if k.startswith('2') else v) for k,v in self.read.state_dict().items()})

    def predict(self,h,f,extra,q,coarse=False):
        if extra is not None:
            f=f+self.extra(extra)
        x=self.encode(f).flatten(1,2)
        w=self.att(x).softmax(1)
        mom=F.pad(pos.flatten(0,1),(1,0),value=1).T@(x*w)
        feat=torch.cat([mom.flatten(1),x.mean(1)],1)
        z=self.read(feat)
        if self.kind in ('split','all'):
            z=z.clone()
            z[:,[2,5]]=self.shift(feat)
        limit=.84 if self.kind in ('range','all') and not coarse else .28
        d=z.tanh()*z.new_tensor([.12,.12,limit,.12,.12,limit,.05,.05])
        return project(h@(torch.eye(3)+F.pad(d,(0,1)).view(-1,3,3)),q)

def loadnet(kind):
    torch.manual_seed(1220)
    net=Repair(kind)
    if kind!='scratch':
        net.load_state_dict(torch.load('joint.pt',weights_only=True),strict=False)
        net.shift.load_state_dict({k:(v[[2,5]] if k.startswith('2') else v) for k,v in net.read.state_dict().items()})
    return net

def read(split,j):
    ids,m,g,k,f=cached(split,j)
    h,z,keys=torch.load(f'recovery/{split}{j}.pt',weights_only=True)
    assert list(k)==list(keys)
    return ids,m,g,k,f[8],h,z

def fit(kind,seed=1220):
    net=loadnet(kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.001 if kind=='scratch' else .0003)
    batches=[]
    roots=[]
    for j in range(32):
        _,m,g,_,f,h,z=read('train',j)
        roots.append((m,g,f,None,None))
        if kind=='same':
            batches.append((m,g,f,None,None))
        else:
            x=z[2] if kind in ('context','combo') else torch.load(f'recovery/dtrain{j}.pt',weights_only=True) if kind in ('search','all') else None
            batches.append((h,g[:,order].reshape(-1,4,2),z[3] if x is not None or kind=='window' else z[0],x,z[1] if kind in ('resolution','all') else None))
    torch.manual_seed(seed)
    for ep in range(6):
        logs=[]
        for j in torch.randperm(32):
            h,g,f,x,low=roots[j] if kind in ('blend','combo') and int(j)%2==ep%2 else batches[j]
            ix=((g[...,0]>=0).sum(1)>=2).nonzero().flatten()
            for step in range(4):
                idx=ix[torch.randint(len(ix),(192,))]
                inp=f[idx]
                if low is not None and step%2:
                    inp=low[idx]
                q=grid(4)*.5-11/16 if g.size(1)==16 else local[0]
                p=net.predict(h[idx],inp,None if x is None else x[idx],q,g.size(1)==16)
                valid=g[idx,:,0]>=0
                e=(p-g[idx]).norm(dim=-1)
                loss=((e.clamp_max(16)*valid).sum(1)/valid.sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                logs.append(float(loss))
        print(ep,np.mean(logs))
    torch.save(net.state_dict(),f'recovery/{kind}{seed if seed!=1220 else str()}.pt')
if __name__=='__main__':
    fit(sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 1220)
