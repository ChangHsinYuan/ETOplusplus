"""CPU P1: square ROI, shared local correlation, four residual H per parent."""
from pathlib import Path
import json, sys, csv
import torch
import numpy as np
import cv2
from torch import nn
import torch.nn.functional as F

root = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
torch.set_num_threads(2)
cv2.setNumThreads(1)
manifest = json.loads((root/'split_ids.json').read_text())
seen = set()
for name,count in [('train128',128),('dev240',240),('test1500',1500)]:
    rows = manifest[name]
    tokens = {x for r in rows for x in (r[0],r[2],r[3])}
    if len(rows)!=count or seen & tokens:
        raise ValueError('split mismatch')
    seen |= tokens


def grid(n):
    return torch.tensor([(x,y) for y in range(n) for x in range(n)]).float()


def project(m,x):
    v = F.pad(x,(0,1),value=1) @ m.mT
    return v[...,:2]/v[...,2:]


def transforms(center,scale):
    a = torch.eye(3).repeat(len(center),1,1)
    a[:,0,0] = a[:,1,1] = scale
    a[:,:2,2] = center
    return a


corners = grid(2)*2-1
children = transforms(corners*.5,.5)
order = torch.arange(16).view(2,2,2,2).transpose(1,2).reshape(4,4)
queries = ((grid(4)*8-11)/16)[order]
local = (queries-corners[:,None]*.5)*2
sites = torch.arange(64).view(2,4,2,4).transpose(1,2).reshape(4,16)
pos = (grid(8)*.25-.875)[sites]
offset = grid(7)-3


def sample(images,ids,side,mat):
    out = np.empty((len(ids),64,64),np.uint8)
    base = np.array([[1/32,0,-31.5/32],[0,1/32,-31.5/32],[0,0,1.]])
    for i,k in enumerate(ids.tolist()):
        im = images[k//300][side].numpy()
        h,w = im.shape
        a = np.array([[w/640,0,-.5],[0,h/480,-.5],[0,0,1]]) @ mat[i].numpy() @ base
        cv2.warpPerspective(im,a,(64,64),dst=out[i],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return torch.from_numpy(out).float()


def features(images,ids,m,pad,source=None,window=None):
    a = transforms(torch.stack([ids%20, ids//20%15],1)*32+16,16)
    if source is not None:
        a = source
    poly = project(m,corners)
    lo,hi = poly.amin(1),poly.amax(1)
    b = transforms((lo+hi)/2,(hi-lo).amax(1)*.75+pad)
    if window is not None:
        b = window
    # Sample the native square, then use the prior to look up local descriptors.
    src = sample(images,ids,0,a)
    dst = sample(images,ids,1,b)
    uv = project(torch.linalg.solve(b,m),(grid(88)-43.5)/32)
    aligned = F.grid_sample(dst[:,None],uv.view(-1,88,88,2),align_corners=False)
    def patches(im):
        p = F.unfold(im,8,stride=4).mT
        return F.normalize(p-p.mean(-1,keepdim=True),dim=-1)
    u,v = patches(src[:,None]),patches(aligned)
    ix = (grid(8)*2).long()
    srcix = ix[:,0]+15*ix[:,1]
    dest = ix[:,None]+3+offset.long()
    dstix = dest[...,0]+21*dest[...,1]
    q = (u[:,srcix]@v.mT).gather(2,dstix.expand(len(ids),-1,-1))
    prob = (14*q).softmax(-1)
    f = torch.cat([q,prob@offset/2,q.amax(-1,keepdim=True)],-1)
    return torch.cat([f[:,sites],pos.expand(len(ids),-1,-1,-1)],-1)


def batch(split,j):
    ids,m,_,_,_,gt,k = torch.load(root/f'learned/{split}{j}.pt',weights_only=True,map_location='cpu')
    sample_data = torch.load(root/f'{split}{j:03}.pt',weights_only=True,map_location='cpu')
    expected = manifest['train128' if split=='train' else 'dev240']
    if list(k)!=[r[1] for r in expected[4*j:4*j+4]] or list(k)!=list(sample_data['keys']):
        raise ValueError('incorrect keys')
    return ids,m,gt,k,sample_data['img']


def cache(rank):
    for split,n in [('train',32),('val',60)]:
        for j in range(rank,n,4):
            ids,m,g,k,img = batch(split,j)
            f = {p:torch.cat([features(img,ids[i],m[i],p) for i in torch.arange(len(ids)).split(96)]) for p in (0,8)}
            assert all(x.isfinite().all() for x in f.values())
            torch.save((ids,m,g,k,f),f'cache/{split}{j}.pt')
            print(split,j,flush=True)


if __name__=='__main__' and sys.argv[2]=='cache':
    cache(int(sys.argv[3]))

class Head(nn.Module):
    def __init__(self,parent=False):
        self.parent = parent
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(54,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        self.att = nn.Linear(32,1)
        self.read = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,8))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,m,f,maps=False):
        x = self.encode(f)
        if self.parent:
            flat = x.flatten(1,2)
            w = self.att(flat).softmax(1)
            mom = F.pad(pos.flatten(0,1),(1,0),value=1).T@(flat*w)
            z = self.read(torch.cat([mom.flatten(1),flat.mean(1)],1)).tanh()
            d = torch.eye(3)+F.pad(z*z.new_tensor([.12,.12,.28,.12,.12,.28,.05,.05]),(0,1)).view(-1,3,3)
            return project(m@d,grid(4)*.5-11/16)
        weights = self.att(x).softmax(2)
        basis = F.pad((pos-corners[:,None]*.5)*2,(1,0),value=1)
        moments = (basis.mT@(x*weights)).flatten(2)
        context = x.mean((1,2))[:,None].expand(-1,4,-1)
        z = self.read(torch.cat([moments,context],-1)).tanh()
        d = torch.eye(3)+F.pad(z*z.new_tensor([.12,.12,.56,.12,.12,.56,.05,.05]),(0,1)).view(-1,4,3,3)
        if maps:
            return m[:,None]@children@d
        return project(m[:,None]@children@d,local).flatten(1,2)[:,order.flatten().argsort()]


def cached(split,j):
    ids,m,g,k,f = torch.load(f'cache/{split}{j}.pt',weights_only=True)
    rows = manifest['train128' if split=='train' else 'dev240']
    if list(k)!=[r[1] for r in rows[j*4:j*4+4]]:
        raise ValueError('split mismatch')
    return ids,m,g,k,f


def fit(pad):
    torch.manual_seed(1219)
    net = Head(pad<0)
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    batches = []
    for j in range(32):
        ids,m,g,k,f = cached('train',j)
        ok = (g[...,0]>=0).sum(1)>=2
        batches.append((m[ok],g[ok],f[8 if pad==-8 else max(pad,0)][ok]))
    m,g,f = [torch.cat(a) for a in zip(*batches)]
    diff = (net(m[:128],f[:128])-project(m[:128],grid(4)*.5-11/16)).abs().max()
    assert diff < .001
    print('train',len(m),'identity',diff.item())
    for ep in range(22):
        logs = []
        for ix in torch.randperm(len(m)).split(192):
            valid = g[ix,:,0]>=0
            err = (net(m[ix],f[ix])-g[ix]).norm(dim=-1).clamp_max(16)
            loss = ((err*valid).sum(1)/valid.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            logs.append(loss.item())
        print(ep+1,np.mean(logs))
    torch.save(net.state_dict(),f'child{pad}.pt')


if __name__=='__main__' and sys.argv[2]=='fit':
    fit(int(sys.argv[3]))

@torch.no_grad()
def evaluate(rank,n,extra=False):
    from loop_eval import score, points
    torch.set_num_threads(1)
    models = {}
    for p in ([-8] if extra else [0,8,-1]):
        model = Head(p<0)
        model.load_state_dict(torch.load(f'child{p}.pt',weights_only=True))
        models[p] = model.eval()
    with open(('extra' if extra else 'dev')+f'{rank}.csv','w') as out:
        for j in range(rank,60,n):
            ids,m,g,k,f = cached('val',j)
            b = torch.load(root.parent/'apl_1218'/f'val{j:03}.pt',weights_only=False,map_location='cpu')['batch']
            if list(k)!=list(b['pair_key']):
                raise ValueError('wrong pose metadata')
            pred = {} if extra else {'init':project(m,points)}
            for p,net in models.items():
                pred['parent8' if extra else 'parent' if p<0 else f'child{p}'] = net(m,f[8 if extra else max(p,0)])
            if extra:
                assert models[-8].parent
                torch.save(pred['parent8'],f'cache/parent8_{j}.pt')
            else:
                torch.save((ids,pred),f'cache/pred{j}.pt')
            score(csv.writer(out),j,b,ids,g,pred)
            out.flush()
            print(j)


if __name__=='__main__' and sys.argv[2] in ('eval','extra'):
    evaluate(int(sys.argv[3]),4,sys.argv[2]=='extra')

