from eval_axis import *
from local_gpu import LocalGPU
from route_data import descend
@torch.no_grad()
def run():
    torch.set_num_threads(2)
    net=trained('mix',31)
    gpu_net=trained('mix',31)[0]
    accel=LocalGPU(torch.device('cuda:0'),gpu_net)
    for j in (0,8,31,51):
        ids,a,m,g,b=raw('val',j)
        ids,a,m=ids[:48],a[:48],m[:48]
        img=b['img']
        pack=accel.pack(img)
        old=encode(img,ids,a,m)
        new=accel.encode(pack,ids.cuda(),a.cuda(),m.cuda()).cpu()
        first=m@next(loop(net,old,'once',1))
        old=first@next(loop(net,encode(img,ids,a,first),'once',1))
        ref=descend(old,ids,a,img,net,1)
        cc=accel.update(pack,ids.cuda(),a.cuda(),m.cuda())
        vectors=accel.descend(pack,ids.cuda(),a.cuda(),accel.update(pack,ids.cuda(),a.cuda(),cc)).cpu()
        delta=(vectors-ref).norm(dim=-1)
        print(j,len(ids),'descriptor_mae',float((new-encode(img,ids,a,m)).abs().mean()),
              'endpoint_p50_p95_max',torch.quantile(delta.flatten(),torch.tensor([.5,.95,1.])).tolist())
if __name__=='__main__':run()
