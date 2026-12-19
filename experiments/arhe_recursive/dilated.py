from recovery_cache import *
def dilated(images,ids,m,pad,source=None,window=None):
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
    uv = project(torch.linalg.solve(b,m),(grid(112)-55.5)/32)
    aligned = F.grid_sample(dst[:,None],uv.view(-1,112,112,2),align_corners=False)
    def patches(im):
        p = F.unfold(im,8,stride=4).mT
        return F.normalize(p-p.mean(-1,keepdim=True),dim=-1)
    u,v = patches(src[:,None]),patches(aligned)
    ix = (grid(8)*2).long()
    srcix = ix[:,0]+15*ix[:,1]
    dest = ix[:,None]+6+2*offset.long()
    dstix = dest[...,0]+27*dest[...,1]
    q = (u[:,srcix]@v.mT).gather(2,dstix.expand(len(ids),-1,-1))
    prob = (14*q).softmax(-1)
    f = torch.cat([q,prob@offset/2,q.amax(-1,keepdim=True)],-1)
    return torch.cat([f[:,sites],pos.expand(len(ids),-1,-1,-1)],-1)


if __name__=='__main__':
    rank=int(sys.argv[3])
    import time
    for split,count in [('train',32),('val',60)]:
        for j in range(rank,count,6):
            path=Path(f'recovery/{split}{j}.pt')
            for trial in range(300):
                if path.exists():break
                time.sleep(2)
            time.sleep(.3)
            h,_,k=torch.load(path,weights_only=True)
            ids,_,_,keys,img=batch(split,j)
            assert list(keys)==list(k)
            src=(transforms(torch.stack([ids%20,ids//20%15],1)*32+16,16)[:,None]@children).flatten(0,1)
            ix=ids.repeat_interleave(4)
            z=torch.cat([dilated(img,ix[i],h[i],16,src[i]) for i in torch.arange(len(ix)).split(64)])
            torch.save(z,f'recovery/d{split}{j}.pt')
            print(split,j)
