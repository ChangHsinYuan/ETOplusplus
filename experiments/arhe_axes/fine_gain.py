"""Fit a router to post-Fine correspondence gains on the training split."""
import argparse
import csv
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

from diagnose_holdout import DS, FINE, capture, coll, dataset, layer, manifest, t
from eval_axis import trained
from local_gpu import LocalGPU
from route_data import COST, input_features
from route_policy import allocate
from oracle import pose


def router():
    return nn.Sequential(nn.Linear(21, 48), nn.GELU(), nn.Linear(48, 4))


def put_coordinates(z, ids, coords, offsets):
    row, col = offsets
    z[ids[:, None] // 300, ids[:, None] % 300 // 20 * 16 + row,
      ids[:, None] % 20 * 16 + col, 4, :2] = coords


class Pipeline:
    def __init__(self):
        resnet = torchvision.models.resnet18
        with patch.object(torchvision.models, 'resnet18', lambda pretrained=True: resnet(weights=None)):
            self.eto = layer.SuperGlue_new()
        weights = torch.load(FINE, map_location='cpu', weights_only=False)
        self.eto.load_state_dict({k[7:]: v for k, v in weights.items()})
        self.eto.cuda().eval()
        self.local = LocalGPU(torch.device('cuda'), trained('mix', 31)[0])
        r = torch.arange(4, device='cuda') * 4 + 2
        self.offsets = tuple(v.flatten() for v in torch.meshgrid(r, r, indexing='ij'))
        self.mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def prepare(self, batch, images):
        rgb = torch.cat([batch['image0'], batch['image1']]).cuda().float() / 255
        return (rgb - self.mean) / self.std, self.local.pack(images)

    def forward(self, im, packed, selector):
        state = {}
        if selector is None:
            return self.eto(im, True)[0][-1], state

        def hook(_, args, out):
            c = out[2][-1]['confidence'].flatten()
            ids = (c > .4).nonzero().flatten()
            h = out[2][-1]['H_matrix'][:, :, :, 4].reshape(-1, 3, 3)[ids]
            state['ids'] = ids
            if len(ids) == 0:
                state.update(coords=h.new_empty((0, 16, 2)), cost=0, f=h.new_empty((0, 21)).cpu())
                return
            a = self.local.frames(torch.stack([ids % 20, ids // 20 % 15], 1) * 32 + 16, 16)
            m = h @ a
            f = self.local.encode(packed, ids, a, m)
            first = self.local.apply(m, f)
            # Constant schedules need no device transfer or route features.
            if isinstance(selector, int):
                action = np.full(len(ids), selector)
            else:
                features = input_features(m.cpu(), first.cpu(), f.cpu(), c[ids].cpu())
                state['f'] = features
                action = selector(features, ids.cpu().numpy())
            coords = self.local.project(first, self.local.q)
            for kind in (1, 2, 3, 4):
                indices = np.flatnonzero(action == kind)
                if not len(indices):
                    continue
                k = torch.from_numpy(indices).cuda()
                h = first[k]
                if kind in (1, 3, 4):
                    h = self.local.update(packed, ids[k], a[k], h)
                coords[k] = (self.local.project(h, self.local.q) if kind == 1 else
                             self.local.descend(packed, ids[k], a[k], h, 2 if kind == 4 else 1))
            state.update(coords=coords, cost=int(COST[action].sum()))

        project = layer.project_function

        def project_override(*args):
            z, grid = project(*args)
            put_coordinates(z, state['ids'], state['coords'], self.offsets)
            return z, grid

        with self.eto.gnn.register_forward_hook(hook), patch.object(layer, 'project_function', project_override):
            return self.eto(im, True)[0][-1], state


def verify_batch(batch, split, start, size):
    name = 'train128' if split == 'train' else 'dev240'
    assert list(batch['pair_key']) == [row[1] for row in manifest[name][start:start+size]]


def patch_errors(result, ids, labels):
    src = result['mkpts0_f'].cpu()
    cell = (300 * result['b_ids'].cpu() + src[:, 1]//32 * 20 + src[:, 0]//32).long()
    slot = (src[:, 1]%32//8 * 4 + src[:, 0]%32//8).long()
    key = 16*cell + slot
    order = key.argsort()
    assert torch.equal(key[order].view(-1, 16), ids[:, None]*16 + torch.arange(16))
    dst = result['mkpts1_f'].cpu()[order].view(-1, 16, 2)
    valid = labels[..., 0] >= 0
    error = (dst-labels).norm(dim=-1).clamp_max(16)
    return (error*valid).sum(1)/valid.sum(1).clamp_min(1), valid.sum(1)


@torch.no_grad()
def collect(folder, limit):
    ds = DS('train', 128, seed=400006)
    pipe = Pipeline()
    for j in range(limit):
        output = folder / f'train{j:02}.pt'
        if output.exists():
            continue
        batch, images = coll([ds[k] for k in range(j*4, j*4+4)])
        verify_batch(batch, 'train', j*4, 4)
        im, packed = pipe.prepare(batch, images)
        labels = t.make_subpoint_labels(batch)[...,:2].reshape(4,15,4,20,4,2).transpose(2,3).reshape(-1,16,2)
        errors, pre_errors = [], []
        ids = features = counts = None
        for kind in range(5):
            if kind == 0:
                selector = lambda f, ids: np.zeros(len(ids), dtype=np.int64)
            else:
                selector = kind
            result, state = pipe.forward(im, packed, selector)
            key = state['ids'].cpu()
            if kind == 0:
                ids, features = key, state['f']
            assert torch.equal(key, ids)
            error, counts = patch_errors(result, ids, labels[ids])
            errors.append(error)
            valid = labels[ids, :, 0] >= 0
            pre = (state['coords'].cpu() - labels[ids]).norm(dim=-1).clamp_max(16)
            pre_errors.append((pre*valid).sum(1)/counts.clamp_min(1))
        temp = output.with_suffix('.tmp')
        torch.save((features, torch.stack(errors, 1), torch.stack(pre_errors, 1), counts, batch['pair_key']), temp)
        temp.replace(output)
        print(j, len(ids), flush=True)


def fit(folder):
    batches = [torch.load(folder/f'train{j:02}.pt', weights_only=True) for j in range(32)]
    assert [key for row in batches for key in row[4]] == [row[1] for row in manifest['train128']]
    x, post, pre, counts = (torch.cat([row[i] for row in batches]) for i in range(4))
    keep = counts >= 2
    x = x[keep]
    mean, scale = x.mean(0), x.std(0).clamp_min(.0001)
    x = (x-mean)/scale
    for name, error in [('fine', post), ('pre', pre)]:
        error = error[keep]
        y = error[:, :1]-error[:, 1:]
        torch.manual_seed(44)
        model = router()
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        for epoch in range(20):
            for ids in torch.randperm(len(x)).split(192):
                opt.zero_grad()
                F.smooth_l1_loss(model(x[ids]), y[ids]).backward()
                opt.step()
        torch.save(dict(model=model.state_dict(), mean=mean, scale=scale), folder/f'router_{name}.pt')
    print('fit roots', len(x), 'training pairs', 128)

def policy(path, budget):
    state = torch.load(path, weights_only=True)
    net = router().eval()
    net.load_state_dict(state['model'])

    def route(features, ids):
        gain = F.pad(net((features-state['mean'])/state['scale']), (1, 0)).numpy()
        return allocate(gain, budget)

    return route


@torch.no_grad()
def evaluate(folder, limit, improved=False, start=0, pace=0., confirm=False):
    ds = dataset() if confirm else DS('val', 240, seed=400006)
    pipe = Pipeline()
    old = Path('e4/router.pt')
    methods = {'direct': None, 'stop': 0, 'old4': policy(old, 4), 'old8': policy(old, 8)}
    if improved:
        for target in ('pre', 'fine'):
            methods.update({f'{target}{budget}': policy(folder/f'router_{target}.pt', budget) for budget in (4, 8)})
    if confirm:
        methods.pop('stop')
        methods['pre4'] = policy(folder/'router_pre.pt', 4)
    names = tuple(methods)
    stem = 'confirmation' if confirm else ('fine_dev' if improved else 'efficiency_dev')
    name = f'{stem}_{start}.csv' if start else f'{stem}.csv'
    with (folder/name).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index','pair','method','error','seconds','roots','windows','matches'])
        for i in range(start, limit):
            batch, images = coll([ds[i]])
            if not confirm:
                verify_batch(batch, 'val', i, 1)
            im, packed = pipe.prepare(batch, images)
            for k in range(len(names)):
                method = names[(k+i)%len(names)]
                if pace:
                    time.sleep(pace)
                torch.cuda.synchronize()
                start = time.perf_counter()
                result, state = pipe.forward(im, packed, methods[method])
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                mask = result['if_matching2']
                src, dst = (result[key][mask].cpu() for key in ('mkpts0_f', 'mkpts1_f'))
                error = pose(src, dst, batch, 0)
                writer.writerow([i,batch['pair_key'][0],method,error,seconds,
                                 len(state.get('ids', ())),state.get('cost', 0),len(src)])
            stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('adapter', type=Path)
    parser.add_argument('stage', choices=('collect','fit','efficiency','evaluate','confirm'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--pace', type=float, default=0.)
    parser.add_argument('--out', type=Path, default=Path('optimization'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.imread = capture
    if args.stage == 'collect':
        collect(args.out, args.limit or 32)
    elif args.stage == 'fit':
        fit(args.out)
    else:
        evaluate(args.out, args.limit or (120 if args.stage == 'evaluate' else 240),
                 improved=args.stage == 'evaluate', start=args.start, pace=args.pace,
                 confirm=args.stage == 'confirm')
