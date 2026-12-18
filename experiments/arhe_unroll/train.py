"""Train on precomputed patches. Refuse to use held-out scenes or image hashes."""

from pathlib import Path
import argparse, json
from arhe import torch, nn, make_heads, forward_all, err


def check(manifest):
    rows = manifest["train128"]
    tensor_ids = set()
    used_scenes = set()
    for split in ("train128", "dev240", "test1500"):
        subset = manifest[split]
        if not subset:
            raise ValueError("Empty split")
        scenes = {r[0] for r in subset}
        images = {v for r in subset for v in r[2:4]}
        if scenes & used_scenes or images & tensor_ids:
            raise ValueError("Cross-split scene or image collision")
        tensor_ids.update(images)
        used_scenes.update(scenes)
    return [r[1] for r in rows]


def fit(root, shared, output):
    torch.manual_seed(1218)
    torch.set_num_threads(2)
    cv2_threads()
    ids_expected = check(json.loads((root / "split_ids.json").read_text()))
    state, keys = torch.load(root / "H.pt", map_location="cpu", weights_only=True)
    if len(ids_expected) != 128 or set(keys) != set(ids_expected):
        raise ValueError("Wrong training keys for initial weights")
    modules = make_heads(state, shared)
    opt = torch.optim.AdamW(modules.parameters(), lr=0.0004)
    batches = []
    for j in range(32):
        sample = torch.load(
            root / f"train{j:03}.pt", map_location="cpu", weights_only=True
        )
        ids, M, f, _, _, gt, k = torch.load(
            root / f"learned/train{j}.pt", map_location="cpu", weights_only=True
        )
        if list(k) != ids_expected[4 * j : 4 * j + 4] or list(sample["keys"]) != list(
            k
        ):
            raise ValueError("Cache keys disagree")
        ix = (gt[..., 0] >= 0).sum(1) >= 2
        batches.append((sample["img"], ids[ix], M[ix], f[ix], gt[ix]))
    for ep in range(4):
        logs = []
        for j in torch.randperm(len(batches)):
            images, ids, M, f, y = batches[j]
            for k in torch.randperm(len(ids)).split(192):
                if not len(k):
                    continue
                outputs = forward_all(modules, images, ids[k], M[k], f[k])
                e = torch.stack([err(x, y[k], y[k, :, 0] >= 0).mean() for x in outputs])
                loss = e @ torch.tensor([0.64, 0.8, 1.0])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    modules.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
                logs.append(e.detach())
        print(ep + 1, torch.stack(logs).mean(0))
    torch.save(modules.state_dict(), output)


def cv2_threads():
    import cv2

    cv2.setNumThreads(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("mode", choices=["shared", "stack"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    fit(args.cache, args.mode == "shared", args.output)
