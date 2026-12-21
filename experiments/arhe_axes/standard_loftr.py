"""LoFTR outdoor reference with the same MegaDepth pairs and pose estimator."""
import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from standard_eval import load_view, pairs, t


@torch.no_grad()
def run(args):
    sys.path.insert(0, str(args.loftr.resolve() / 'src'))
    if args.dependencies:
        sys.path.append(str(args.dependencies))
    from loftr import LoFTR, default_cfg

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = LoFTR(config=default_cfg)
    checkpoint = torch.load(args.loftr / 'weights/outdoor_ds.ckpt',
                            map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.cuda().eval()
    records = pairs(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'loftr-00.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'pair', 'method', 'error', 'seconds', 'roots', 'windows', 'matches'])
        for i, (key, views) in enumerate(records[:args.limit]):
            rgb, _, K, T = zip(*(load_view(view) for view in views))
            gray = [cv2.cvtColor(x.permute(1, 2, 0).contiguous().numpy(), cv2.COLOR_RGB2GRAY)
                    for x in rgb]
            batch = {f'image{k}': torch.from_numpy(x).cuda()[None, None].float() / 255
                     for k, x in enumerate(gray)}
            torch.cuda.synchronize()
            tick = time.perf_counter()
            model(batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            x, y = (batch[name].cpu().numpy() + .5 for name in ('mkpts0_f', 'mkpts1_f'))
            cv2.setRNGSeed(zlib.crc32(key.encode()) & 0x7fffffff)
            try:
                er, et, *_ = t.compute_pose_error(x, y, K[0].copy(), K[1].copy(), T[0], T[1], threshold=.25)
                error = max(er, et)
                if not np.isfinite(error):
                    error = float('inf')
            except (cv2.error, AssertionError, ValueError, AttributeError, UnboundLocalError, np.linalg.LinAlgError):
                error = float('inf')
            writer.writerow([i, key, 'loftr', error, elapsed, 0, 0, len(x)])
            stream.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('adapter', type=Path)
    p.add_argument('--data', type=Path, default=Path('/zhdd/dataset/megadepth'))
    p.add_argument('--loftr', type=Path, default=Path('/zhdd/dataset/zxy/loftr_project/loftr_official'))
    p.add_argument('--dependencies', type=Path, default=Path('/ssd/zxy/miniforge3/envs/loftr/lib/python3.8/site-packages'))
    p.add_argument('--output', type=Path, default=Path('standard'))
    p.add_argument('--limit', type=int, default=1500)
    run(p.parse_args())
