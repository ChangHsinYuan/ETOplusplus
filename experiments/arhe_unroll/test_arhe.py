"""Run from the experiment directory with python -m unittest -v."""

import unittest
import torch
from arhe import MaskHead, make_heads, forward_all, frame, points, proj
from train import check


class TestUnroll(unittest.TestCase):
    def test_isolation(self):
        m = {
            "train128": [["10", "ab", "a", "b"]],
            "dev240": [["20", "cd", "c", "d"]],
            "test1500": [["30", "ef", "e", "f"]],
        }
        self.assertEqual(check(m), ["ab"])
        m["dev240"][0][2] = "b"
        with self.assertRaises(ValueError):
            check(m)
        m["dev240"][0] = ["10", "cd", "c", "d"]
        with self.assertRaises(ValueError):
            check(m)

    def test_unroll(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        cells = torch.tensor([21, 43])
        M = frame(cells)
        image = torch.randint(0, 256, (480, 640), dtype=torch.uint8)
        state = MaskHead().state_dict()
        for shared, want in [(True, 12985), (False, 38955)]:
            heads = make_heads(state, shared)
            self.assertEqual(
                sum(p.numel() for p in heads.parameters() if p.requires_grad), want
            )
            out = list(forward_all(heads, [(image, image)], cells, M))
            self.assertEqual(len(out), 3)
            self.assertTrue(all(torch.equal(p, proj(M, points)) for p in out))
            out[-1].mean().backward()
            for head in heads:
                self.assertGreater(float(head.delta.bias.grad.abs().sum()), 0)
        state["delta.bias"][2] = 0.1
        out = list(forward_all(make_heads(state, True), [(image, image)], cells, M))
        self.assertTrue((out[-1][..., 0] > out[0][..., 0]).all())
