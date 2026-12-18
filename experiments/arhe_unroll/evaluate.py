"""Evaluate local correction heads. The host project supplies the pose/Fine adapter."""

import argparse
import importlib
import json
from pathlib import Path
import numpy as np
from arhe import torch, make_heads, forward_all
from train import check, cv2_threads


def auc(angles, threshold):
    x = np.asarray(angles, dtype=float)
    if not len(x) or np.isnan(x).any() or (x < 0).any():
        raise ValueError("Invalid pose angles")
    e = np.sort(x[x < threshold])
    return float(
        np.sum(np.diff(np.r_[0, e, threshold]) * np.r_[np.arange(len(e)) + 0.5, len(e)])
        * 100
        / (len(x) * threshold)
    )


@torch.no_grad()
def evaluate(root, checkpoint, mode, adapter):
    torch.set_num_threads(2)
    cv2_threads()
    manifest = json.loads((root / "split_ids.json").read_text())
    expected = set(check(manifest))
    dev = manifest["dev240"]
    state, keys = torch.load(root / "H.pt", weights_only=True, map_location="cpu")
    if set(keys) != expected or len(dev) != 240:
        raise ValueError("Check warm start and split manifest")
    heads = make_heads(state, mode != "stack")
    if mode != "initial":
        heads.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
    heads.eval()
    angles = [[], [], []]
    hits = [0, 0, 0]
    valid_count = 0
    for j in range(60):
        sample = torch.load(
            root / f"val{j:03}.pt", map_location="cpu", weights_only=True
        )
        ids, M, f, _, _, gt, k = torch.load(
            root / f"learned/val{j}.pt", map_location="cpu", weights_only=True
        )
        if list(k) != [row[1] for row in dev[j * 4 : j * 4 + 4]] or list(k) != list(
            sample["keys"]
        ):
            raise ValueError("Wrong development cache")
        valid = gt[..., 0] >= 0
        valid_count += int(valid.sum())
        for r, p in enumerate(forward_all(heads, sample["img"], ids, M, f)):
            hits[r] += int((((p - gt).norm(dim=-1) < 1) & valid).sum())
            if adapter:
                errors = list(adapter(j, ids, p, k))
                if len(errors) != 4:
                    raise ValueError("Expected four pose errors in degrees")
                angles[r].extend(errors)
    return [
        {
            "round": i + 1,
            "under_1px": 100 * hits[i] / valid_count,
            "auc": [auc(angles[i], t) for t in (5, 10, 20)] if adapter else None,
        }
        for i in range(3)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("mode", choices=["initial", "shared", "stack"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--adapter", help="Local Python module exporting pose_errors")
    a = p.parse_args()
    if a.mode != "initial" and not a.checkpoint:
        p.error("A trained mode needs --checkpoint")
    adapter = importlib.import_module(a.adapter).pose_errors if a.adapter else None
    print(json.dumps(evaluate(a.cache, a.checkpoint, a.mode, adapter), indent=2))
