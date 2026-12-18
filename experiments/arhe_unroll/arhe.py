"""CPU reference for the local, post-coarse ARHE update. All matrices use column coordinates."""

import torch
import cv2
import numpy as np
from torch import nn
from torch.nn import functional as F


def proj(M, xy):
    z = F.pad(xy, (0, 1), value=1) @ M.transpose(1, 2)
    return z[..., :2] / torch.where(z[..., 2:].abs() > 1e-5, z[..., 2:], 1.0)


def frame(idx):
    A = torch.eye(3).repeat(len(idx), 1, 1)
    A[:, 0, 0] = A[:, 1, 1] = 16
    A[:, 0, 2] = (idx % 20) * 32 + 16
    A[:, 1, 2] = (idx // 20 % 15) * 32 + 16
    return A


def grid(n, start, step):
    a = torch.arange(n) * step + start
    return torch.cartesian_prod(a, a).flip(1).float()[None]


points = grid(4, -11, 8) / 16
corners = grid(2, -1, 2)


def crop(images, ids, side, M, r):
    # output pixel index -> normalized source -> ETO coordinates -> native pixels
    W = torch.eye(3).repeat(len(ids), 1, 1)
    W[:, 0, 0] = W[:, 1, 1] = r / 32
    W[:, 0, 2] = W[:, 1, 2] = -31.5 * r / 32
    maps = (M.detach() @ W).numpy()
    out = np.empty((len(ids), 64, 64), np.uint8)
    for i, k in enumerate(ids.tolist()):
        im = images[k // 300][side].numpy()
        h, w = im.shape
        A = maps[i]
        A[0] = A[0] * (w / 640) - 0.5 * A[2]
        A[1] = A[1] * (h / 480) - 0.5 * A[2]
        cv2.warpPerspective(
            im, A, (64, 64), dst=out[i], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
    return torch.from_numpy(out).float()


class MaskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(54, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU()
        )
        self.att = nn.Linear(32, 1)
        self.read = nn.Sequential(
            nn.Linear(32 * 3 + 3, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU()
        )
        self.delta = nn.Linear(32, 8)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.judge = nn.Sequential(nn.Linear(40, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, M, f, m):
        weight = F.avg_pool2d(m[:, None].float(), 4, 4).flatten(1)
        val = self.enc(f)
        att = (self.att(val).squeeze(2) + torch.log(weight + 1e-8)).softmax(1)
        coord = f[:, :, -2:]
        key = torch.cat([torch.ones_like(coord[:, :, :1]), coord], 2)
        summary = (key.mT @ (val * att[..., None])).flatten(1)
        center = (att[:, None] @ coord).squeeze(1)
        h = self.read(torch.cat([summary, center, weight.mean(1, keepdim=True)], 1))
        z = self.delta(h).tanh()
        D = torch.eye(3) + F.pad(
            z * z.new_tensor([0.12, 0.12, 0.28, 0.12, 0.12, 0.28, 0.05, 0.05]), (0, 1)
        ).reshape(-1, 3, 3)
        pred = proj(M @ D, points)
        accept = self.judge(torch.cat([h, z], 1).detach()).flatten()
        return pred, accept


def err(x, y, v):
    return ((x - y).norm(dim=-1).clamp_max(16) * v).sum(1) / v.sum(1).clamp_min(1)


def feature(img, ids, M):
    vals = []
    for k in torch.arange(len(ids)).split(192):
        r = torch.full((len(k),), 2.0)
        a, b = [
            crop(img, ids[k], side, z, r)
            for side, z in enumerate([frame(ids[k]), M[k]])
        ]
        x = F.unfold(torch.cat([a, b])[:, None], 8, stride=2).transpose(1, 2)
        u, v = F.normalize(x - x.mean(2, keepdim=True), dim=2).chunk(2)
        pos = (grid(8, 7, 2) @ x.new_tensor([1, 29])).long()[0]
        off = grid(7, -3, 1)[0]
        ix = pos[:, None] + (off @ x.new_tensor([1, 29])).long()
        q = (u[:, pos] @ v.mT).gather(2, ix.expand(len(k), -1, -1))
        prob = (q * 14).softmax(-1)
        vel = prob @ (off * 2)
        rel = q.amax(-1).clamp(0, 1) * prob.amax(-1).sqrt()
        vals.append(
            torch.cat(
                [
                    q,
                    vel / 4,
                    rel[..., None],
                    grid(8, -0.875, 0.25).expand(len(k), -1, -1),
                ],
                2,
            )
        )
    return torch.cat(vals)


def delta(net, f, mask, kind="H"):
    w = F.avg_pool2d(mask[:, None].float(), 4, 4).flatten(1)
    v = net.enc(f)
    prob = (net.att(v).squeeze(2) + torch.log(w + 1e-8)).softmax(1)
    xy = f[:, :, -2:]
    K = torch.cat([torch.ones_like(xy[:, :, :1]), xy], 2)
    h = net.read(
        torch.cat(
            [
                (K.mT @ (v * prob[..., None])).flatten(1),
                (prob[:, None] @ xy).squeeze(1),
                w.mean(1, keepdim=True),
            ],
            1,
        )
    )
    z = net.delta(h).tanh() * h.new_tensor(
        [0.12, 0.12, 0.28, 0.12, 0.12, 0.28, 0.05, 0.05]
    )
    if kind == "T":
        z = z * z.new_tensor([0, 0, 1, 0, 0, 1, 0, 0])
    if kind == "A":
        z = z * z.new_tensor([1, 1, 1, 1, 1, 1, 0, 0])
    return torch.eye(3) + F.pad(z, (0, 1)).view(-1, 3, 3)


def stages(modules, images, ids, M, f):
    for i, net in enumerate(modules):
        if i:
            f = feature(images, ids, M.detach())
        M = M @ delta(net, f, torch.ones(len(ids), 32, 32))
        yield proj(M, points)


def make_heads(warm_start, shared):
    """Load the same initial H head in all three positions."""
    from copy import deepcopy

    net = MaskHead()
    net.load_state_dict(warm_start)
    net.judge.requires_grad_(False)
    return nn.ModuleList([net] if shared else [deepcopy(net) for _ in range(3)])


def forward_all(heads, images, ids, matrices, features=None):
    if len(heads) not in (1, 3):
        raise ValueError("Provide one shared or three independent heads")
    if features is None:
        features = feature(images, ids, matrices)
    return stages(
        [heads[0]] * 3 if len(heads) == 1 else heads, images, ids, matrices, features
    )
