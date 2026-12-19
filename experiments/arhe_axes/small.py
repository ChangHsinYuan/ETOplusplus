from fit import *
@torch.no_grad()
def build(r):
    model=make('once')
    model.load_state_dict(torch.load('once31.pt',weights_only=True))
    for j in range(r,32,8):
        ids,a,m,g,b=raw('train',j)
        x=torch.load(f'train{j}.pt',weights_only=True)[3]
        h=m@next(loop(model,x,'once',1))
        target=(h[:,None]@children).flatten(0,1)
        src=(a[:,None]@children).flatten(0,1)
        y=g[:,order].reshape(-1,4,2)
        valid=(y[...,0]>=0).sum(1)>=2
        f=encode(b['img'],ids.repeat_interleave(4)[valid],src[valid],target[valid])
        torch.save((target[valid],y[valid],f),f'small{j}.pt')
        print(j)
if __name__=='__main__':build(int(sys.argv[2]))
