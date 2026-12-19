from p1 import *
from joint import Joint
torch.set_num_threads(1)

def win(h,mult,pad):
    p=project(h,corners)
    lo,hi=p.amin(1),p.amax(1)
    return transforms((hi+lo)/2,(hi-lo).amax(1)*mult/2+pad)

@torch.no_grad()
def prepare(rank):
    model=Joint()
    model.load_state_dict(torch.load('joint.pt',weights_only=True))
    double=torch.diag(torch.tensor([2.,2.,1.]))
    for split,count in [('train',32),('val',60)]:
        for j in range(rank,count,12):
            ids,m,g,k,f=cached(split,j)
            data=torch.load(root/f'{split}{j:03}.pt',weights_only=True)
            assert list(k)==list(data['keys'])
            img=data['img']
            half=[[torch.from_numpy(cv2.resize(a.numpy(),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)) for a in pair] for pair in img]
            a=transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)
            src=(a[:,None]@children).flatten(0,1)
            h=model.maps(m,f[8])[1].flatten(0,1)
            ix=ids.repeat_interleave(4)
            feats=[]
            for t in torch.arange(len(ix)).split(96):
                s,z=src[t],h[t]
                w=win(z,1.5,16)
                feats.append(torch.stack([
                    features(img,ix[t],z,8,s),
                    features(half,ix[t],z,8,s),
                    features(img,ix[t],z@double,16,s@double,w),
                    features(img,ix[t],z,16,s,w)]))
            torch.save((h,torch.cat(feats,1),k),f'recovery/{split}{j}.pt')
            print(split,j,len(ix))

if __name__=='__main__':
    prepare(int(sys.argv[3]))

