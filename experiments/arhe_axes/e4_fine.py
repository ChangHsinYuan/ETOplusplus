from loop_eval import *
from models.first_layer import SuperGlue_new
import models.first_layer as layer
import torchvision
from unittest.mock import patch
@torch.no_grad()
def run(rank,n,mode):
 assert Path('checked').exists()
 torch.set_num_threads(3)
 fn=torchvision.models.resnet18
 with patch.object(torchvision.models,'resnet18',lambda pretrained=True:fn(weights=None)):m=SuperGlue_new()
 m.load_state_dict({k[7:]:v for k,v in torch.load('/zssd/lrz/eto/ETO_open/weights/outdoor.pth',map_location='cpu',weights_only=False).items()})
 m.eval()
 ds=t.MegaDepthStage1('val',240,seed=400006)
 with open(f'../arhe_axes/e4/fine{mode}{rank}.csv','w') as file:
  for j in range(rank,60,n):
   idx,outs,_=torch.load(f'../arhe_axes/e3/s31_{j}.pt',weights_only=True)
   outs={'Direct':None,'211':outs['211'],'222':outs['222']}
   for seed in (32,33):
    other,extra,_=torch.load(f'../arhe_axes/e3/s{seed}_{j}.pt',weights_only=True)
    assert torch.equal(other,idx)
    for name in ('211','222'):outs[f'{name}_{seed}']=extra[name]
   outs={k:v for k,v in outs.items() if ('_' in k)==(mode=='repeat')}
   batch=torch.utils.data.default_collate([ds[k] for k in range(j*4,j*4+4)])
   rgb=torch.cat([batch['image0'],batch['image1']])
   im=(rgb.float()/255-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
   p=torch.load(f'../apl_1218/val{j:03}.pt',weights_only=False)
   ids,M,_,_,_,g,keys=dat('val',j)
   assert torch.equal(ids,idx) and p['batch']['pair_key']==batch['pair_key']==keys
   def hook(mod,args,out):out[2][-1].update(H_matrix=p['H'],confidence=p['conf'])
   hd=m.gnn.register_forward_hook(hook)
   orig=layer.project_function
   pred={}
   for key,coords in [(name+'Fine',x) for name,x in outs.items()]:
    def custom(*args):
     z,grid0=orig(*args)
     if coords is not None:
      for row in range(4):
       for col in range(4):
        z[idx//300,(idx%300//20)*16+row*4+2,(idx%20)*16+col*4+2,4,:2]=coords[:,row*4+col]
     return z,grid0
    with patch.object(layer,'project_function',custom):v=m(im,True)[0][-1]
    x=v['mkpts0_f'];cell=(v['b_ids']*300+(x[:,1]//32)*20+x[:,0]//32).long()
    sid=((x[:,1]%32)//8*4+(x[:,0]%32)//8).long()
    order=(cell*16+sid).argsort()
    assert torch.equal(x[order].reshape(-1,16,2),proj(frame(idx),points))
    if coords is not None:assert torch.equal(v['mkpts1_c'][order].reshape(-1,16,2),(coords.clamp_min(0).minimum(torch.tensor([639.,479.]))//2)*2+1)
    pred[key]=v['mkpts1_f'][order].reshape(-1,16,2)
   hd.remove()
   score(csv.writer(file),j,batch,idx,g,pred);file.flush();print(j)
if __name__=='__main__':
 # This adapter runs on CPU. The released op synchronizes only for timing.
 with patch.object(torch.cuda,'synchronize'):
  run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

