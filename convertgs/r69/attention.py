"""Fused fixed edge attention (eight neighbors, 24 values)."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch

SO58 = Path(__file__).parent / "_build" / "attn58.so"


@lru_cache(None)
def backend():
    h = ct.CDLL(str(SO58))
    p = ct.c_void_p
    for f, n in [(h.attend58, 5), (h.grad58, 6)]:
        f.argtypes = [p, ct.c_int] + [p] * n
        f.restype = ct.c_int
    return h


def invoke(op, *args):
    assert all(
        x.is_cuda and x.is_contiguous() and x.device.index == torch.cuda.current_device()
        for x in args
    )
    code = op(torch.cuda.current_stream().cuda_stream, len(args[0]), *[x.data_ptr() for x in args])
    if code:
        raise RuntimeError("attention CUDA " + str(code))


class Kernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, idx, prior):
        n = len(z)
        assert z.shape == (n, 32) and z.dtype == prior.dtype == torch.float32
        assert (
            idx.shape == prior.shape == (n, 8)
            and idx.dtype == torch.int32
            and not prior.requires_grad
        )
        out = z.new_empty(n, 24)
        a = z.new_empty(n, 8)
        invoke(backend().attend58, idx, prior, z, out, a)
        ctx.save_for_backward(idx, z, a, out)
        return out

    @staticmethod
    def backward(ctx, dy):
        i, z, a, y = ctx.saved_tensors
        x = torch.zeros_like(z)
        invoke(backend().grad58, i, z, a, y, dy.contiguous(), x)
        return x, None, None


def reference(z, idx, bias):
    neighbors = z[idx.long()]
    w = (bias + 0.5 * torch.sum(z[:, None, :4] * neighbors[:, :, 4:8], dim=2)).softmax(1)
    return (w[..., None] * neighbors[:, :, 8:]).sum(1)
