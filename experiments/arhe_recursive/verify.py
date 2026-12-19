"""Run in the original P1.5 directory after a separate replay in verify107/."""
from pathlib import Path
import csv, hashlib, json
from p1 import torch, cached, batch, features, transforms, children
from joint import Joint

replay = Path('verify107')
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare():
    orig = torch.load('joint.pt', weights_only=True)
    copy = torch.load(replay/'joint.pt', weights_only=True)
    assert orig.keys() == copy.keys()
    assert all(torch.equal(orig[k], copy[k]) for k in orig)
    assert Path('joint.log').read_text() == (replay/'joint.log').read_text()
    torch.manual_seed(1219)
    model = Joint()
    initial = model.state_dict()
    moved = sum(int((orig[k]!=initial[k]).sum()) for k in orig)
    assert moved > 0
    model.load_state_dict(orig)
    model.eval()
    pairs, blocks = set(), 0
    for j in range(32):
        ids,m,g,keys,f = cached('train',j)
        pairs.update(keys)
        blocks += int(((g[...,0]>=0).sum(1)>=2).sum())
    assert len(pairs)==128
    ids,m,g,k,f = cached('train',0)
    _,_,_,_,img = batch('train',0)
    check = features(img,ids[:96],m[:96],8)
    assert torch.equal(check,f[8][:96])
    shapes = []
    def observe(module,args):
        shapes.append(list(args[0].shape))
    hook = model.encode.register_forward_pre_hook(observe)
    _,h,_ = model.maps(m[:1],check[:1])
    a = transforms(torch.stack([ids[:1]%20,ids[:1]//20%15],1)*32+16,16)
    src = (a[:,None]@children).flatten(0,1)
    x = features(img,ids[:1].repeat(4),h[0],8,src)
    _,leaf,_ = model.maps(h[0],x)
    hook.remove()
    assert shapes == [[1,4,16,54],[4,4,16,54]]
    result = dict(sha256=sha('joint.pt'), replay_sha256=sha(replay/'joint.pt'),
                  state_tensors=len(orig), changed_scalars=moved,
                  total_scalars=sum(x.numel() for x in orig.values()),
                  train_pairs=len(pairs), roots=blocks, train_feature_check=96,
                  encoder_inputs=shapes, leaf_maps=list(leaf.shape),
                  log_equal=True, tensors_equal=True)
    for j in range(60):
        path = Path(f'cache/rec{j}.pt')
        i,p,g = torch.load(path,weights_only=True)
        ir,pr,gr = torch.load(replay/path,weights_only=True)
        assert torch.equal(i,ir) and torch.equal(g,gr) and p.keys()==pr.keys()
        assert all(torch.equal(p[k],pr[k]) for k in p)
    for r in range(4):
        file = Path(f'rec{r}.csv')
        assert file.read_bytes()==(replay/file).read_bytes()
    rows = [row for r in range(4) for row in csv.reader(open(f'rec{r}.csv'))]
    assert len(rows)==len({tuple(row[:2]) for row in rows})==960
    result.update(prediction_batches_equal=60, csv_rows_equal=len(rows))
    return result


if __name__=='__main__':
    with torch.no_grad():
        print(json.dumps(compare(),indent=2))
