"""WSR image VJP for the outer objective and the optional one-pass image features.
The interface never updates any scene parameters. Derived from the prior adjoint42 kernel.
"""

import collections
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from ..j6.resp import Cam, I, P, Par


def Sweep(g, cameras):
    # Lazy import keeps the network inspectable before CUDA compilation.
    from ..j6.stats import Sweep as NativeSweep

    return NativeSweep(g, cameras)


HERE = Path(__file__).resolve().parent


class Tune(ct.Structure):
    _fields_ = [
        (k, ct.c_float)
        for k in [
            "xy",
            "scale",
            "rot",
            "opacity",
            "dc",
            "rest",
            "weight",
            "wrest",
            "l1",
            "l2",
            "ssim",
            "charb",
            "b1",
            "b2",
            "eps",
            "decay",
        ]
    ]


class Buffer(ct.Structure):
    _fields_ = [
        (k, P)
        for k in [
            "geo",
            "sh",
            "items",
            "jobs",
            "count",
            "raw",
            "state",
            "shstate",
            "units",
            "grad",
            "output",
            "shout",
        ]
    ]


SO = HERE / "_build" / "sparse42.so"


@lru_cache(None)
def lib():
    a = ct.CDLL(str(SO)).adjoint42
    a.argtypes = [P, I, Cam, Par, Tune, Buffer] + [P] * 7 + [I]
    a.restype = I
    return a


def rates(
    lr=1.0,
    pos=0.008,
    scale=0.003,
    rot=0.0015,
    opacity=0.014,
    dc=0.004,
    rest=0.00055,
    weight=0.0016,
    wrest=0.0016,
    loss=(0.55, 0.48, 0.25, 0.0),
    betas=(0.9, 0.985),
    eps=0.00012,
    decay=0.0,
):
    assert len(loss) == 4 and len(betas) == 2
    return Tune(
        *[x * lr for x in (pos, scale, rot, opacity, dc, rest, weight, wrest)],
        *loss,
        *betas,
        eps,
        decay,
    )


def ptr(x):
    if x is not None:
        return x.data_ptr()


class Solver:
    def __init__(self, g, cams, update=False):
        self.cams = cams
        self.g = g
        self.s = Sweep(g, cams)
        w = self.s.w
        x = g["means"]
        self.n = n = len(x)
        self.update = update
        assert (
            x.device.type == "cuda"
            and x.device.index == torch.cuda.current_device()
            and x.dtype == torch.float32
        )
        self.raw = torch.cat(
            [x, g["scales"], g["opacities"], x.new_zeros((n, 1)), F.normalize(g["quats"], dim=1)], 1
        ).contiguous()
        assert self.raw.shape == (n, 12)
        self.grad = x.new_empty(n, 10)
        self.total = max(c.w * c.h for c in self.s.v)
        # No autograd graph is constructed on these transient buffers.
        self.rgb = x.new_empty(self.total * 3)
        self.temp = x.new_empty(self.total * 15)
        self.part = x.new_empty(self.total * 9)
        self.adj = x.new_empty(self.total, 4)
        self.stats = x.new_zeros(5)
        self.geo_grad = self.coef_grad = self.gs = self.cs = self.units = None
        assert not update, "no per-scene solver"
        self.geo_grad = x.new_zeros(n, 11)
        self.coef_grad = x.new_zeros(n, 16, 4)
        self.buf = Buffer(
            *map(
                ptr,
                [
                    w.geo,
                    w.sh,
                    w.items,
                    w.jobs,
                    w.count,
                    self.raw,
                    self.gs,
                    self.cs,
                    self.units,
                    self.grad,
                    self.geo_grad,
                    self.coef_grad,
                ],
            )
        )
        self.kernel = lib()

    def step(self, i, target, lr, record=False):
        w = self.s.w
        c = self.s.v[i]
        if not (
            target.is_cuda
            and target.device == self.raw.device
            and target.dtype == torch.float16
            and target.is_contiguous()
            and tuple(target.shape) == (3, c.h, c.w)
        ):
            raise ValueError("expect contiguous CUDA CHW half target matching camera")
        img = self.s.run(i, 0)
        rc = self.kernel(
            torch.cuda.current_stream().cuda_stream,
            self.n,
            c,
            w.par,
            lr,
            self.buf,
            ptr(img),
            ptr(target),
            ptr(self.rgb),
            ptr(self.temp),
            ptr(self.part),
            ptr(self.adj),
            ptr(self.stats) if record else None,
            int(self.update),
        )
        if rc:
            raise RuntimeError(f"adjoint42 {rc}")
        return self.rgb[: 3 * c.h * c.w].view(3, c.h, c.w)

    def gradients(self, count, t):
        assert not self.update
        self.s.check()
        if len({(c.h, c.w) for c in self.s.v}) != 1:
            raise ValueError("mix of full-res shapes in VJP")
        scale = 1.0 / (count * self.total * 3)
        r = self.geo_grad
        sh = self.coef_grad
        loss = (self.stats[0] + self.stats[1] * t.ssim) / count
        grad = {
            "means": r[:, :3],
            "scales": r[:, 3:6],
            "quats": r[:, 6:10],
            "opacities": r[:, 10:11],
            "features_dc": sh[:, :1, :3],
            "features_rest": sh[:, 1:, :3],
            "weight_sh": sh[:, :, 3:4],
            "sigma": self.stats[3:4],
            "weight_background": self.stats[2:3],
        }
        return loss, {k: torch.mul(v, scale).contiguous() for k, v in grad.items()}


# Merge one loss per view, even for mixed camera resolutions. Each bucket's
# adjoint is divided by its pixel count before averaging by number of views.
@torch.no_grad()
def merge(y, cs, images, sets, loss_weights):
    tune = rates(loss=loss_weights)
    # VJP normalizes raw gradients by 3*W*H*count for an equal-size batch.
    # Average those gradients per view across buckets BEFORE applying the
    # existing reciprocal-loss rescale, so this also holds for different H.
    loss = y["means"].new_zeros(())
    mse = loss.clone()
    out = {}
    count = len(cs)
    assert sorted(x for group in sets for x in group) == list(range(count))
    for ids in sets:
        sol = Solver(y, [cs[i] for i in ids], update=False)
        for j, i in enumerate(ids):
            sol.step(j, images[i].cuda(non_blocking=True).contiguous(), tune, True)
        l, d = sol.gradients(len(ids), tune)
        mse.add_(sol.stats[4], alpha=1.0 / count)
        w = len(ids) / count
        loss.add_(l, alpha=w)
        for k, b in d.items():
            if k not in out:
                out[k] = b.mul_(w)
            else:
                out[k].add_(b, alpha=w)
        del sol, d, l, b
    m = loss.clamp_min(8.0e-5).reciprocal()
    for t in out.values():
        t.mul_(m)
    return float(loss), float(mse), out


@torch.no_grad()
def supervise(y, cs, images, loss_weights=(0.12, 1.0, 0.08, 0.002)):
    buckets = collections.defaultdict(list)
    for i, (c, t) in enumerate(zip(cs, images, strict=True)):
        key = (c["height"], c["width"])
        assert t.shape == (3, *key)
        buckets[key].append(i)
    return merge(y, cs, images, list(buckets.values()), loss_weights)
