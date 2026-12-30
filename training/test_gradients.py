"""Synthetic CPU checks of network gradients. No optimizer or user data."""

import unittest
from unittest.mock import patch

import torch

from convertgs.r69 import attention, field, network

from . import steps


class GradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.n = 19
        self.ix = torch.repeat_interleave(torch.arange(len(field.WIDTHS)), torch.tensor(field.WIDTHS))
        shapes = [(3,), (3,), (1,), (4,), (1, 3), (15, 3), (16, 1)]
        self.dy = {
            key: torch.randn(self.n, *shape)
            for key, shape in zip(steps.pipe.HEAD_KEYS, shapes, strict=True)
        }

    def test_chunked_fusion_adjoint(self):
        f = {key: torch.randn(self.n, 75) for key in ("y", "displacement", "bend")}
        h = torch.randn(self.n, 28)
        replay = steps._fusion_adjoint(f, self.ix, h, self.dy, chunk=7)
        h.requires_grad_(True)
        y = steps.pipe.decode(f, h, self.ix)
        loss = sum((y[k] * v).sum() for k, v in self.dy.items())
        reference = torch.autograd.grad(loss, h)[0]
        torch.testing.assert_close(replay, reference, rtol=1e-5, atol=1e-6)

    def _check(self, model):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(v.isfinite().all() for v in grads))
        self.assertGreater(sum(v.abs().sum() for v in grads), 0)

    @patch.object(attention.Kernel, "apply", staticmethod(attention.reference))
    def test_all_heads_with_reference_attention(self):
        # The CUDA renderer and CUDA attention backward are outside this test.
        g, l, h = network.GlobalNet(), network.LocalNet(), network.FusionNet()
        edges = (torch.randint(0, self.n, (self.n, 8), dtype=torch.int32), torch.randn(self.n, 8))
        f = {
            "i": edges[0],
            "prior": edges[1],
            "x": torch.randn(self.n, 85),
            "solution": torch.randn(self.n, 32),
            "direction": torch.randn(self.n, 75),
        }
        out = network.decode_global(self.dy, f, g(f))
        torch.autograd.backward([out[k] for k in self.dy], list(self.dy.values()))
        self._check(g)
        local = l(torch.randn(self.n, 144), (edges, edges))
        steps._backward("L", local, torch.randn_like(local))
        self._check(l)
        x = torch.randn(self.n, 280)
        hidden = h(x, None, edges)[1]
        fused = h(x, hidden, edges)[0]
        steps._backward("H", fused, torch.randn_like(fused))
        self._check(h)


if __name__ == "__main__":
    unittest.main()
