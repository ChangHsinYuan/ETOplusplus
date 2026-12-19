import sys,time,copy
from pathlib import Path
sys.path.insert(0,str(Path('../arhe_recursive_p0').resolve()))
from p1 import *
torch.set_num_threads(1)
q=grid(4)*.5-11/16
def raw(split,j):
    b=torch.load(root/f'{split}{j:03}.pt',weights_only=True,map_location='cpu')
    assert list(b['keys'])==[r[1] for r in manifest['train128' if split=='train' else 'dev240'][4*j:4*j+4]]
    ids=torch.where(b['conf'].flatten()>.4)[0]
    a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
    m=b['H'].reshape(-1,3,3)[ids]@a
    return ids,a,m,b['gt'].reshape(-1,16,2)[ids],b
def encode(img,ids,a,m):
    out=[]
    for i in torch.arange(len(ids)).split(96):
        f=features(img,ids[i],m[i],8,a[i])
        out.append(f[:,:,:,49:52].reshape(len(i),192))
    return torch.cat(out)
def cache(rank):
    for split,n in [('train',32),('val',60)]:
        for j in range(rank,n,10):
            ids,a,m,g,b=raw(split,j)
            f=encode(b['img'],ids,a,m)
            assert f.isfinite().all()
            torch.save((ids,m,g,f,b['keys']),f'{split}{j}.pt')
            print(split,j,len(ids))
if __name__=='__main__':cache(int(sys.argv[2]))
