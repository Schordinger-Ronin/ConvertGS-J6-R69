"""The local proposal is expressed in 75 coordinates and 12 bands.

Order: xyz, log scales, opacity logit, normalized quaternion, 4 RGB SH
bands, 4 scalar weight SH bands. Work in footprint and weight DC units
for displacement, then convert the result back to the raw PLY frame.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from . import vjp as S
from .sampling import pictured, stream_indices, views12
from .vjp import ptr

ROOT = Path(__file__).resolve().parent / "_build"
WIDTHS = [3, 3, 1, 4, 3, 9, 15, 21, 1, 3, 5, 7]
UNITS = [0.078, 0.05, 0.18, 0.022, 0.09, 0.014, 0.014, 0.014, 0.055, 0.05, 0.05, 0.05]


def units(g):
    x = g["means"]
    mx = g["scales"].amax(dim=1).clamp(-12.0, 5.0).exp()
    cap = float(mx[:: max(1, len(x) // 65536)].median().item()) * 4
    return torch.stack(
        [mx.clamp(max=cap), g["weight_sh"][:, 0, 0].abs().clamp(0.15, 15.0)], 1
    ).contiguous()


def flat(g):
    return torch.cat(
        [
            g["means"],
            g["scales"],
            g["opacities"],
            F.normalize(g["quats"], dim=1),
            torch.cat((g["features_dc"], g["features_rest"]), dim=1).flatten(1),
            g["weight_sh"].flatten(1),
        ],
        1,
    )


def pack(g, x):
    assert x.shape == (len(g["means"]), 75)
    return dict(
        g,
        means=x[:, :3].contiguous(),
        scales=x[:, 3:6].contiguous(),
        opacities=x[:, 6:7].contiguous(),
        quats=F.normalize(x[:, 7:11], dim=1).contiguous(),
        features_dc=x[:, 11:14].contiguous()[:, None, :],
        features_rest=x[:, 14:59].contiguous().reshape(-1, 15, 3),
        weight_sh=x[:, 59:].contiguous()[:, :, None],
    )


def apply_delta(g, d, u=None):
    if u is None:
        u = units(g)
    x = flat(g)
    x[:, :3] += d[:, :3] * u[:, 0:1]
    x[:, 3:59] += d[:, 3:59]
    x[:, 59:] += d[:, 59:] * u[:, 1:2]
    return pack(g, x)


@lru_cache(None)
def maps10():
    idx = torch.repeat_interleave(torch.arange(len(WIDTHS)), torch.tensor(WIDTHS))
    return idx.cuda(), torch.tensor(UNITS)[idx].cuda()


def scaled10(coeff):
    return torch.tensor(coeff, dtype=torch.float32, device="cuda").index_select(0, maps10()[0])


def group_rms(v):
    return (
        torch.cat([x.square().mean(1, True) for x in v.split(WIDTHS, 1)], 1).clamp_min(0.0).sqrt()
    )


def cross(a, b):
    return torch.cross(a, b, dim=1)


def vrot(q, u, inverse=False):
    w, x = q[:, :1], q[:, 1:]
    t = cross(x, u)
    return u + 2.0 * (cross(x, t) + (-w if inverse else w) * t)


def localangle(q, d):
    w, x = q[:, :1], q[:, 1:]
    return 2.0 * (w * d[:, 1:] - d[:, :1] * x - cross(x, d[:, 1:]))


def increment(q, omega):
    w, x = q[:, :1], q[:, 1:]
    return 0.5 * torch.cat([-(x * omega).sum(1, True), w * omega + cross(x, omega)], 1)


def shape_limit(g, u, step, eta=0.15, soft=0.025, balance=0.0, pos=True, rot=True, scale=True):
    q = F.normalize(g["quats"], dim=1)
    s = (g["scales"].exp() / u[:, :1]).clamp(min=soft, max=1.0e4)
    d = step
    stability = eta
    if pos:
        a = vrot(q, d[:, :3], inverse=True)
        coeff = torch.rsqrt(1.0 + (a / s / stability).square())
        pos0 = vrot(q, coeff * a)
    else:
        pos0 = d[:, :3]
    if rot:
        b = localangle(q, d[:, 7:11])
        ratios = s.roll(1, 1) / s.roll(-1, 1)
        sensitivity = ratios - 1.0 / ratios
        coef = torch.rsqrt(1.0 + (b * sensitivity / stability).square())
        q0 = increment(q, coef * b)
    else:
        q0 = d[:, 7:11]
    l = d[:, 3:6]
    if scale:
        l = l * torch.rsqrt(1.0 + (l * 1.4 / stability).square())
    w = d[:, 59:]
    if torch.is_tensor(balance) or balance != 0.0:
        # Isotropic dilation e^z has projected mass multiplier e^(2z) away from the minimum radius.
        # This is a first-order surrogate when anisotropic. Weight scaling keeps all 16 harmonics.
        w = (
            w
            + torch.expm1(-balance * (2.0 / 3.0) * l.sum(1, True))
            * g["weight_sh"][:, :, 0]
            / u[:, 1:2]
        )
    return torch.cat([pos0, l, d[:, 6:7], q0, d[:, 11:59], w], 1)


@lru_cache(None)
def order16():
    return torch.tensor([1.0] * 1 + [0.75] * 3 + [0.36] * 5 + [0.18] * 7, device="cuda")


def predict16(g, v, unit, mo):
    if v is None or not mo:
        return g
    return apply_delta(g, v.float() * mo, unit)


@lru_cache(None)
def bandunit():
    return scaled10([0.17, 0.18, 0.78, 0.078, 0.21, 0.074, 0.045, 0.033, 0.14, 0.13, 0.088, 0.063])


def mean17(x):
    return torch.cat([v.mean(1, True) for v in x.split(WIDTHS, 1)], 1)


@lru_cache(None)
def scales17():
    return torch.tensor(
        [
            [0.025, 0.029, 0.115, 0.015, 0.055, 0.009, 0.007, 0.005, 0.045, 0.029, 0.019, 0.014],
            [0.14, 0.125, 0.156, 0.09, 0.19, 0.15, 0.13, 0.10, 0.14, 0.13, 0.105, 0.08],
            [0.74, 0.76, 0.76, 0.68, 0.67, 0.69, 0.72, 0.74, 0.74, 0.74, 0.76, 0.76],
            [0.025, 0.021, 0.014, 0.032, 0.026, 0.036, 0.038, 0.044, 0.019, 0.024, 0.029, 0.04],
        ],
        device="cuda",
    )


@lru_cache(None)
def env17():
    return scaled10([0.38, 0.46, 1.6, 0.13, 0.56, 0.144, 0.091, 0.070, 0.65, 0.47, 0.32, 0.22])


@lru_cache(None)
def inv17():
    return 1.0 / env17()


def act17(
    g,
    c,
    a,
    v=None,
    *,
    mo=0.0,
    gain=1.0,
    memory=1.0,
    anchor=1.0,
    coherence=1.0,
    fraction=1.0,
    projection=1.0,
    cap=1.0,
):
    ix, _ = maps10()
    r = scales17()
    if a is None:
        z, u, b, k = [h.index_select(0, ix) for h in r]
    else:
        new, pred, carry, back = a.chunk(4, 1)
        # Separate statistical and optical channels. Both gates have bounded range.
        z = (r[0] * torch.exp(1.65 * new.tanh())).index_select(1, ix)
        u = (r[1] * torch.exp(1.5 * pred.tanh())).index_select(1, ix)
        decay = carry.tanh()
        b = (
            r[2] + (0.943 - r[2]) * decay.clamp_min(0.0) + (r[2] - 0.03) * decay.clamp_max(0.0)
        ).index_select(1, ix)
        k = (r[3] * torch.exp(1.80 * back.tanh())).index_select(1, ix)
    vote = c["match"].float()
    evidence = 1.0 + 0.82 * coherence * vote
    x = gain * evidence * (fraction * z * c["Z"].float() + projection * u * c["U"].float())
    # Elastic retention of prior attributes in directions poorly supported across cameras.
    d = x - c["lag"].float() * (anchor * k * (0.68 - 0.54 * vote))
    if v is not None:
        d = d + v.float() * ((b * memory).clamp(0.0, 0.95) - mo)
    bound = (0.28 * cap) * env17()
    d = bound * torch.tanh(d / bound)
    d = shape_limit(g, c["unit"], d, 0.151 * cap, 0.05)
    return d


@lru_cache(None)
def max12():
    return scaled10([0.32, 0.36, 1.4, 0.083, 0.58, 0.42, 0.29, 0.24, 0.62, 0.50, 0.37, 0.32])


@lru_cache(None)
def mlib12():
    fn = ct.CDLL(str(ROOT / "metric12.so")).metric12
    fn.argtypes = [S.P, S.I, S.Cam, S.Par, S.Buffer] + [S.P] * 5 + [S.I] * 4 + [ct.c_float] * 2
    fn.restype = S.I
    return fn


@torch.no_grad()
def gather12(g, cs, ims, stride=2, phase=0, robust=0.16, lift=0.12, order=None):
    assert len(cs) == len(ims) > 0 and stride > 0 and 0 <= lift <= 1
    a = S.Sweep(g, cs)
    w = a.w
    n = a.n
    u = units(g)
    geo = a.x.new_zeros(n, 48)
    sh = a.x.new_zeros(n, 4, 16, 4)
    tmp = a.x.new_empty(n, 44)
    b = S.Buffer(
        *map(ptr, [w.geo, w.sh, w.items, w.jobs, w.count, None, None, None, u, None, None, None])
    )
    op = mlib12()
    stream = torch.cuda.current_stream().cuda_stream
    ids = stream_indices(
        list(range(len(cs))) if order is None else order, len(cs), stride, "stagger", phase
    )
    for i, ox, oy in ids:
        im = ims[i]
        cam = a.v[i]
        assert (
            im.shape == (3, cam.h, cam.w)
            and im.dtype == torch.float16
            and im.is_cuda
            and im.is_contiguous()
        )
        rc = op(
            stream,
            n,
            cam,
            w.par,
            b,
            ptr(w.img),
            ptr(im),
            ptr(tmp),
            ptr(geo),
            ptr(sh),
            w.cap,
            stride,
            ox,
            oy,
            robust,
            lift,
        )
        if rc:
            raise RuntimeError("WSR metric12 error " + str(rc))
    a.check()
    return geo, sh, u


@lru_cache(None)
def lib18():
    lib = ct.CDLL(str(ROOT / "impact18.so"))
    for n, t in [
        ("visit18", [S.Cam, S.Par, S.Buffer] + [S.P] * 3 + [S.I] * 5),
        ("reduceGraph18", [S.P] * 6),
    ]:
        f = getattr(lib, n)
        f.argtypes = [S.P, S.I] + t
        f.restype = S.I
    return lib


def reduce18(h, ids, prior):
    n = len(ids)
    assert h.shape == (n, 32) and ids.shape == prior.shape == (n, 8)
    for v, t in zip((h, ids, prior), (torch.long, torch.int32, torch.float32)):
        assert v.is_cuda and v.is_contiguous() and v.dtype == t
    out = torch.empty_like(ids)
    b = torch.empty_like(prior)
    m = torch.empty_like(prior)
    rc = lib18().reduceGraph18(
        torch.cuda.current_stream().cuda_stream, n, *map(ptr, (h, ids, prior, out, b, m))
    )
    if rc:
        raise RuntimeError(("packed WSR graph", rc))
    return out, b, m


@torch.no_grad()
def graph18(g, cams, base, pr, stride=2, width=32, debug=False):
    assert 1 <= width <= 32
    ids = views12(cams, width, 0, 0)
    cs = pictured(cams, ids)
    a = S.Sweep(g, cs)
    w = a.w
    n = a.n
    maxsize = max(c.h * c.w for c in a.v)
    wins = torch.zeros((maxsize, 2), device="cuda", dtype=torch.long)
    rows = torch.zeros((n, 32), device="cuda", dtype=torch.long)
    buf = S.Buffer(
        *map(ptr, [w.geo, w.sh, w.items, w.jobs, w.count, None, None, None, None, None, None, None])
    )
    op = lib18().visit18
    stream = torch.cuda.current_stream().cuda_stream
    subs = stream_indices(list(range(len(cs))), len(cs), stride, "stagger", 33381)
    for j, ox, oy in subs:
        rc = op(
            stream,
            n,
            a.v[j],
            w.par,
            buf,
            ptr(w.img),
            ptr(wins),
            ptr(rows),
            w.cap,
            stride,
            ox,
            oy,
            j,
        )
        if rc:
            raise RuntimeError(str(("impact18", rc)))
    a.check()
    y, p, m = reduce18(rows, base.int().contiguous(), pr.float().contiguous())
    if debug:
        return y, p, m, rows, cs
    return y, p, m


@lru_cache(None)
def avg18op():
    fn = ct.CDLL(str(ROOT / "peers18.so")).average18
    fn.argtypes = [S.P, S.I] + [S.P] * 5 + [ct.c_float]
    fn.restype = S.I
    return fn


@torch.no_grad()
def message18(x, i, p, m, temp=0.76):
    assert x.shape == (len(i), 75) and x.dtype == torch.float16
    assert i.shape == p.shape == (len(x), 8) and i.dtype == torch.int32 and p.dtype == torch.float32
    if m is not None:
        assert m.shape == i.shape and m.dtype == torch.float32
    assert all(
        v.is_contiguous() and v.is_cuda and v.device == x.device
        for v in (x, i, p, m)
        if v is not None
    )
    y = torch.empty_like(x)
    rc = avg18op()(
        torch.cuda.current_stream().cuda_stream, len(x), *map(ptr, (x, i, p, m, y)), temp
    )
    if rc:
        raise RuntimeError(str(("average18", rc)))
    return y


def act18(g, c, a, v, *, interaction=1.0, **kw):
    if a is None:
        return act17(g, c, None, v, **kw)
    orig, mix = a.split((48, 12), 1)
    ix, _ = maps10()
    # Positive coefficients subtract evidence shared by the two endpoints.
    # Negative coefficients fill occluded appearance. The zero state is exactly V17.
    gamma = 0.88 * interaction * mix.tanh().index_select(1, ix)
    z = c["Z"].float() - gamma * c["peer"].float()
    return act17(g, dict(c, Z=z), orig, v, **kw)


class Options20(ct.Structure):
    _fields_ = [
        (s, ct.c_float)
        for s in [
            "mo",
            "gain",
            "memory",
            "anchor",
            "coherence",
            "fraction",
            "projection",
            "cap",
            "interaction",
        ]
    ]


@lru_cache(None)
def lib20():
    lib = ct.CDLL(str(ROOT / "packed20.so"))
    lib.basis20.argtypes = [S.P, S.I] + [S.P] * 8 + [ct.c_float] * 3
    lib.motion20.argtypes = [S.P, S.I] + [S.P] * 7 + [S.I] + [S.P] * 3 + [Options20]
    for f in (lib.basis20, lib.motion20):
        f.restype = S.I
    return lib


def guard20(v, shape, dtype):
    assert v.shape == shape and v.is_cuda and v.dtype == dtype and v.is_contiguous(), (
        v.shape,
        v.dtype,
        v.stride(),
    )


@torch.no_grad()
def basis20(G, B, nowflat, baseflat, unit, nv, stride, rho):
    n = G.shape[0]
    for z, shape in (
        (G, (n, 48)),
        (B, (n, 4, 16, 4)),
        (nowflat, (n, 75)),
        (baseflat, (n, 75)),
        (unit, (n, 2)),
    ):
        guard20(z, shape, torch.float32)
    op = lib20().basis20
    act = torch.empty((4, n, 75), device=G.device, dtype=torch.half)
    a = (nv / 64.0) ** 0.58 * (2.0 / stride) ** 1.5 * 1.4
    f = 0.00025 * (nv / 48.0) ** 0.5 * 2.0 / stride
    check = op(
        torch.cuda.current_stream().cuda_stream,
        n,
        *map(ptr, (G, B, nowflat, baseflat, unit, max12(), order16(), act)),
        a,
        rho * rho,
        f * f,
    )
    if check:
        raise RuntimeError(str(("basis20", check)))
    return {"unit": unit, "Z": act[0], "match": act[1], "U": act[2], "lag": act[3]}


@torch.no_grad()
def move20(
    g,
    c,
    a,
    v=None,
    *,
    mo=0.0,
    gain=1.0,
    memory=1.0,
    anchor=1.0,
    coherence=1.0,
    fraction=1.0,
    projection=1.0,
    cap=1.0,
    interaction=1.0,
):
    n = len(c["Z"])
    peer = c.get("peer")
    for x in (c["Z"], c["match"], c["U"], c["lag"], v, peer):
        if x is not None:
            guard20(x, (n, 75), torch.float16)
    nnout = a.shape[1] if a is not None else 0
    if a is not None:
        assert nnout in (48, 60)
        a = a.contiguous()
        guard20(a, (n, nnout), torch.float32)
    assert cap > 0.0
    d = torch.empty((n, 75), device=g["means"].device, dtype=torch.float32)
    cfg = Options20(mo, gain, memory, anchor, coherence, fraction, projection, cap, interaction)
    rc = lib20().motion20(
        torch.cuda.current_stream().cuda_stream,
        n,
        *map(ptr, (c["Z"], c["match"], c["U"], c["lag"], v, peer, a)),
        nnout,
        *map(ptr, (scales17(), env17(), d)),
        cfg,
    )
    if rc:
        raise RuntimeError(str(("motion20", rc)))
    return shape_limit(g, c["unit"], d, 0.151 * cap, 0.05)


@lru_cache(None)
def descriptors20():
    fn = ct.CDLL(str(ROOT / "features20.so")).descriptors20
    fn.argtypes = [S.P, S.I] + [S.P] * 14 + [ct.c_float, S.I]
    fn.restype = S.I
    return fn


def desc20(gf, G, B, c, v, j, nv, stride):
    u = c["unit"]
    n = len(u)
    if v is not None:
        guard20(v, (n, 75), torch.half)
    mid = u[::128, 0].log().median()
    out = torch.empty((n, 128), device=gf.device, dtype=torch.half)
    scale = (nv / 96.0) ** 0.5 * (4.0 / (stride * stride)) * 1.25 * 0.00085
    args = (
        gf,
        G,
        B,
        u,
        mid,
        c["Z"],
        c["match"],
        c["U"],
        c["lag"],
        v,
        env17(),
        max12(),
        bandunit(),
        out,
    )
    rc = descriptors20()(torch.cuda.current_stream().cuda_stream, n, *map(ptr, args), scale, j)
    if rc:
        raise RuntimeError(str(("desc20", rc)))
    return out


@torch.no_grad()
def make20(
    g,
    base,
    cs,
    ims,
    idx,
    pr,
    v,
    j,
    phase,
    *,
    stride=2,
    lift=0.40,
    robust=0.13,
    noise=0.006,
    features=True,
    projection=True,
):
    G, B, u = gather12(g, cs, ims, stride=stride, phase=phase, lift=lift, robust=robust)
    gf = flat(g)
    c = basis20(G, B, gf, base, u, len(cs), stride, noise)
    if not projection:
        c["U"].zero_()
    if features:
        x = desc20(gf, G, B, c, v, j, len(cs), stride)
        c.update(x=x[:, :96], hist=x[:, 96:], idx=idx, prior=pr)
    return c
