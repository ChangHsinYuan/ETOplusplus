"""Frozen ARHE evaluation on the standard MegaDepth-1500 indices."""
import argparse
import csv
import hashlib
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from unittest.mock import patch

from diagnose_holdout import layer, manifest, t
from local_gpu import LocalGPU
from route_data import COST, input_features
from route_policy import allocate


def pairs(data):
    base = data / 'indices/megadepth_indices/scene_info_val_1500'
    train = {row[0] for key in ('train128', 'dev240') for row in manifest[key]}
    result = []
    for path in sorted(base.glob('*.npz')):
        scene = path.stem.split('_')[0]
        assert scene not in train, scene
        scene_data = np.load(path, allow_pickle=True)
        for i, (ids, _, _) in enumerate(scene_data['pair_infos']):
            views = [(data / 'test' / scene_data['image_paths'][k],
                      scene_data['intrinsics'][k], scene_data['poses'][k]) for k in ids]
            assert all(v[0].is_file() for v in views), views
            result.append((f'{path.stem}:{i}', views))
    assert len(result) == 1500
    return result


def load_view(view):
    path, intrinsics, pose = view
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(path)
    h, w = bgr.shape[:2]
    scale = max(640 / w, 480 / h)
    dx, dy = max(0., (w - 640 / scale) / 2), max(0., (h - 480 / scale) / 2)
    x, y = int(dx), int(dy)
    crop = bgr[y:h-y, x:w-x]
    gray = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    rgb = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_LINEAR)
    rgb = torch.from_numpy(rgb[:, :, ::-1].transpose(2, 0, 1).copy())
    transform = np.array([[scale, 0, -dx * scale], [0, scale, -dy * scale], [0, 0, 1]])
    return rgb, gray, transform @ intrinsics.reshape(3, 3), pose


def fixed_actions(action):
    """Spread the matched action histogram evenly across raster positions."""
    ranks = np.empty(len(action))
    for kind in range(len(COST)):
        members = np.flatnonzero(action == kind)
        if len(members):
            ranks[members] = (np.arange(len(members)) + .5) / len(members)
    return action[np.argsort(ranks, kind='stable')]

def select_action(method, gain, key):
    if method in {'stop', 'loop', '111', '211'}:
        return np.full(len(gain), {'stop': 0, 'loop': 1, '111': 2, '211': 3}[method])
    budget = int(method[5:]) if method.startswith('route') else 8
    action = allocate(gain, budget)
    if method.startswith('random'):
        seed = zlib.crc32(f'{key}/{method}'.encode())
        return np.random.default_rng(seed).permutation(action)
    if method == 'fixed8':
        return fixed_actions(action)
    return action


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    records = pairs(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    models = args.snapshot / 'weights'
    for line in (args.snapshot / 'weights.sha256').read_text().splitlines():
        check, name = line.split()
        file = args.snapshot / name
        with file.open('rb') as stream:
            assert hashlib.sha256(stream.read()).hexdigest() == check, name
    with patch.object(torchvision.models, 'resnet18', lambda pretrained=True: resnet(weights=None)):
        model = layer.SuperGlue_new()
    ckpt = torch.load(models / 'outdoor.pth', map_location='cpu', weights_only=False)
    model.load_state_dict({key[7:]: value for key, value in ckpt.items()})
    model.cuda().eval()
    from eval_axis import make
    head = make('mix').eval()
    head.load_state_dict(torch.load(models / 'mix31.pt', weights_only=True))
    geom = LocalGPU(torch.device('cuda'), head[0])
    router_state = torch.load(models / 'router.pt', weights_only=True)
    mean, scale = router_state['mean'], router_state['scale']
    router = nn.Sequential(nn.Linear(mean.numel(), 48), nn.GELU(), nn.Linear(48, 4))
    router.load_state_dict(router_state['model'])
    router.eval()
    norm_mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    norm_std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    methods = args.methods.split(',')
    loftr = None
    if 'loftr' in methods:
        sys.path.insert(0, str(args.loftr / 'src'))
        sys.path.append(str(args.loftr_dependencies))
        from loftr import LoFTR, default_cfg

        loftr = LoFTR(config=default_cfg)
        checkpoint = torch.load(args.loftr / 'weights/outdoor_ds.ckpt',
                                map_location='cpu', weights_only=False)
        loftr.load_state_dict(checkpoint['state_dict'])
        loftr.cuda().eval()
    output = args.output / f'{args.stage}-{args.rank:02}.csv'
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'pair', 'method', 'error', 'seconds', 'roots', 'windows', 'matches'])
        for i in range(args.rank, args.limit, args.shards):
            key, views = records[i]
            rgb, gray, K, T = zip(*(load_view(view) for view in views))
            im = (torch.stack(rgb).cuda().float() / 255 - norm_mean) / norm_std
            packed = geom.pack([gray])
            if loftr is not None:
                gray_resized = [cv2.cvtColor(x.permute(1, 2, 0).contiguous().numpy(), cv2.COLOR_RGB2GRAY)
                                for x in rgb]
                loftr_inputs = {f'image{j}': torch.from_numpy(image).cuda()[None, None].float() / 255
                                for j, image in enumerate(gray_resized)}
            for k in range(len(methods)):
                method = methods[(k+i) % len(methods)]
                state = {}
                def hook(_, inputs, out):
                    h = out[2][-1]['H_matrix'].detach()
                    c = out[2][-1]['confidence'].detach().flatten()
                    ids = (c > .4).nonzero().flatten()
                    state.update(ids=ids, cost=0)
                    if not len(ids):
                        state['coords'] = h.new_empty((0, 16, 2))
                        return
                    a = geom.frames(torch.stack([ids % 20, ids // 20], 1) * 32 + 16, 16)
                    m = h[:, :, :, 4].reshape(-1, 3, 3)[ids] @ a
                    f = geom.encode(packed, ids, a, m)
                    first = geom.apply(m, f)
                    if method in {'stop', 'loop', '111', '211'}:
                        gain = np.empty((len(ids), 0))
                    else:
                        features = input_features(m.cpu(), first.cpu(), f.cpu(), c[ids].cpu())
                        gain = F.pad(router((features - mean) / scale), (1, 0)).numpy()
                    action = select_action(method, gain, key)
                    coords = geom.project(first, geom.q)
                    for branch in (1, 2, 3, 4):
                        take = torch.from_numpy(np.flatnonzero(action == branch)).cuda()
                        if not len(take):
                            continue
                        h = first[take]
                        if branch in (1, 3, 4):
                            h = geom.update(packed, ids[take], a[take], h)
                        if branch == 1:
                            coords[take] = geom.project(h, geom.q)
                        else:
                            coords[take] = geom.descend(packed, ids[take], a[take], h, 2 if branch == 4 else 1)
                    state.update(coords=coords, cost=int(COST[action].sum()))
                orig = layer.project_function
                def project_override(*params):
                    z, grid = orig(*params)
                    idx = state['ids']
                    for row in range(4):
                        for col in range(4):
                            z[idx//300, idx%300//20*16+row*4+2, idx%20*16+col*4+2, 4, :2] = state['coords'][:, row*4+col]
                    return z, grid
                torch.cuda.synchronize()
                tick = time.perf_counter()
                if method == 'loftr':
                    loftr(loftr_inputs)
                elif method == 'direct':
                    out = model(im, True)[0][-1]
                else:
                    with model.gnn.register_forward_hook(hook), patch.object(layer, 'project_function', project_override):
                        out = model(im, True)[0][-1]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                if method == 'loftr':
                    x, y = (loftr_inputs[name].cpu().numpy() + .5 for name in ('mkpts0_f', 'mkpts1_f'))
                else:
                    mask = out['if_matching2']
                    x, y = (out[name][mask].cpu().numpy() for name in ('mkpts0_f', 'mkpts1_f'))
                cv2.setRNGSeed(zlib.crc32(key.encode()) & 0x7fffffff)
                try:
                    er, et, *_ = t.compute_pose_error(x, y, K[0].copy(), K[1].copy(), T[0], T[1], threshold=.25)
                    error = max(er, et)
                    if not np.isfinite(error):
                        error = float('inf')
                except (cv2.error, AssertionError, ValueError, AttributeError, UnboundLocalError, np.linalg.LinAlgError):
                    error = float('inf')
                writer.writerow([i, key, method, error, elapsed, len(state.get('ids', ())), state.get('cost', 0), len(x)])
            stream.flush()


resnet = torchvision.models.resnet18
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('adapter', type=Path)
    p.add_argument('--data', type=Path, default=Path('/zhdd/dataset/megadepth'))
    p.add_argument('--snapshot', type=Path, default=Path('../snapshots/arhe-gpu-route-83p25-108ms'))
    p.add_argument('--output', type=Path, default=Path('standard'))
    p.add_argument('--stage', default='main')
    p.add_argument('--methods', default='direct,211,route8')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--limit', type=int, default=1500)
    p.add_argument('--loftr', type=Path, default=Path('/zhdd/dataset/zxy/loftr_project/loftr_official'))
    p.add_argument('--loftr-dependencies', type=Path,
                   default=Path('/ssd/zxy/miniforge3/envs/loftr/lib/python3.8/site-packages'))
    evaluate(p.parse_args())
