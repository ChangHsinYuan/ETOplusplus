"""GPU implementation of the frozen local estimator, with OpenCV-style sampling."""
import os
import torch
from local_kernels import warp_u8,candidate_ncc
from torch.nn import functional as F


class LocalGPU:
    def __init__(self, device, model):
        self.device=device
        self.model=model.to(device)
        self.eye=torch.eye(3,device=device)
        def grid(n):
            v=torch.arange(n,device=device)
            y,x=torch.meshgrid(v,v,indexing='ij')
            return torch.stack((x,y),-1).reshape(-1,2)
        self.corners=grid(2).float()*2-1
        self.quad=self.frames(self.corners*.5,.5)
        self.q=grid(4).float()*.5-11/16
        self.xy64=(grid(64).float()-31.5)/32
        self.xy88=(grid(88).float()-43.5)/32
        ix=grid(8)*2
        self.source_ix=ix[:,0]+15*ix[:,1]
        self.offset=grid(7)-3
        dst=ix[:,None]+3+self.offset
        self.dest_ix=dst[...,0]+21*dst[...,1]
        self.sites=torch.arange(64,device=device).view(2,4,2,4).transpose(1,2).reshape(-1)
        self.offset=self.offset.float()/2
        self.limit=torch.tensor([.12,.12,.42,.12,.12,.42,.05,.05],device=device)
        self.zeros=torch.zeros(40,device=device)
        uv=self.q
        path=torch.zeros(16,device=device,dtype=torch.long)
        for _ in range(2):
            quadrant=(uv[:,0]>=0).long()+2*(uv[:,1]>=0).long()
            path=path*4+quadrant
            uv=2*uv-self.corners[quadrant]
        self.leaf_path,self.leaf_q=path,uv

    @staticmethod
    def project(m,x):
        p=F.pad(x,(0,1),value=1)@m.mT
        return p[...,:2]/p[...,2:]

    def frames(self,center,scale):
        a=self.eye.expand(len(center),-1,-1).clone()
        a[:,0,0]=scale
        a[:,1,1]=scale
        a[:,:2,2]=center
        return a

    def pack(self,images):
        # Keep each native pixel grid. Padding lives outside the sampled image.
        result=[]
        for side in (0,1):
            group=[p[side] for p in images]
            hm=max(x.shape[0] for x in group)
            wm=max(x.shape[1] for x in group)
            packed=torch.zeros(len(group),hm,wm,dtype=torch.uint8)
            for i,im in enumerate(group):
                h,w=im.shape
                packed[i,:h,:w]=im
            sizes=torch.tensor([(x.shape[1],x.shape[0]) for x in group],device=self.device)
            result.append((packed.to(self.device),sizes))
        return result

    def sample(self,image,ids,mat):
        packed,sizes=image
        out=mat.new_empty((len(ids),1,64,64))
        warp_u8[(len(ids),16)](packed,sizes,ids,mat.contiguous(),out,
                              packed.shape[1],packed.shape[2],256,enable_fp_fusion=False)
        return out

    def encode(self,images,ids,a,m):
        chunks=[]
        for ids,a,m in zip(ids.split(384),a.split(384),m.split(384)):
            poly=self.project(m,self.corners)
            lo,hi=poly.amin(1),poly.amax(1)
            half=(hi-lo).amax(1)*.75+8
            win=self.frames((hi+lo)/2,half)
            src=self.sample(images[0],ids,a)
            dst=self.sample(images[1],ids,win)
            # Invert the affine square crop without a per-window linear solve.
            aligned_xy=(self.project(m,self.xy88)-win[:,None,:2,2])/half[:,None,None]
            aligned=F.grid_sample(dst,aligned_xy.view(-1,88,88,2),align_corners=False)
            u,v=[F.unfold(x,8,stride=4).mT for x in (src,aligned)]
            u=u[:,self.source_ix]
            u=F.normalize(u-u.mean(-1,keepdim=True),dim=-1)
            v=F.normalize(v-v.mean(-1,keepdim=True),dim=-1)
            if os.environ.get('ARHE_NCC')=='sparse':
                corr=u.new_empty((len(u),64,49))
                candidate_ncc[(len(u),64,1)](u.contiguous(),v.contiguous(),self.dest_ix,corr,64)
            else:
                corr=(u@v.mT).gather(2,self.dest_ix.expand(len(u),-1,-1))
            triplet=torch.cat([(corr*14).softmax(-1)@self.offset,corr.amax(-1,keepdim=True)],-1)
            chunks.append(triplet[:,self.sites].reshape(len(u),192))
        return torch.cat(chunks) if chunks else m.new_empty((0,192))

    def apply(self,m,f):
        z=self.model.head(self.model.mlp(torch.cat((f,self.zeros.expand(len(f),-1)),1)))
        d=self.eye+F.pad(z.tanh()*self.limit,(0,1)).reshape(-1,3,3)
        return m@d

    def update(self,images,ids,a,m):
        return self.apply(m,self.encode(images,ids,a,m))

    def descend(self,images,ids,a,m,depth=1):
        for _ in range(2):
            ids=ids.repeat_interleave(4)
            a=(a[:,None]@self.quad).flatten(0,1)
            m=(m[:,None]@self.quad).flatten(0,1)
            for __ in range(depth):m=self.update(images,ids,a,m)
        return self.project(m.view(-1,16,3,3)[:,self.leaf_path],self.leaf_q[None,:,None,:]).squeeze(-2)
