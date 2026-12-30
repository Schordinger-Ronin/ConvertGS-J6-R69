"""Global branch measurements. Fixed-scene statistics are detached.

The analytic solution and an interleaved-camera consistency vector are
fed to the network alongside the graph. Neither is applied directly.
"""

import torch

from .candidate20 import candidate
from .neighbors import build_graph
from .signal75 import signal


def shared(g):
    logs = g["scales"].sort(dim=1, descending=True).values
    rad = ((logs[:, :1] + logs[:, 1:2]) * 0.5).exp().clamp_min(1.0e-7)
    return rad.clamp(max=rad.median() * 4), g["weight_sh"][:, 0, 0:1].abs().clamp(0.15, 15.0)


def graph(g):
    i, e = build_graph(g["means"], g["scales"], g["quats"], k=8, candidates=24)
    n = len(i)
    assert (
        i.min() >= 0
        and i.max() < n
        and not torch.any(i == torch.arange(n, device=i.device)[:, None])
    )
    c = g["features_dc"][:, 0]
    diff = (c[i.long()] - c[:, None]).square().mean(-1)
    prior = (
        -0.46 * e[:, :, 4].float()
        + 0.62 * e[:, :, 9].float()
        - 0.6 * e[:, :, 15].float()
        - 0.52 * diff.clamp(max=4)
    )
    return i.contiguous(), prior.clamp(-6, 0.7).contiguous(), e.float().mean(1)


def attributes(g, r, w, edges):
    logs = g["scales"].sort(dim=1, descending=True).values
    return torch.cat(
        [
            logs.sub(logs[:, 0].median()) * 0.35,
            g["features_dc"][:, 0],
            g["features_rest"].square().mean(1).sqrt() * 5.0,
            g["opacities"] * 0.25,
            w.log() * 0.4,
            g["weight_sh"][:, 1:, 0].norm(dim=1, keepdim=True) / w,
            edges[:, [4, 5, 9]],
            r.log().sub(r.median().log()) * 0.25,
        ],
        1,
    )


def pack75(z):
    return torch.cat(
        [
            z[:, 0:3],
            z[:, 3:6].mean(1, keepdim=True),
            z[:, 10:23],
            z[:, 59:63],
            z[:, 6:10].square().mean(1, keepdim=True).sqrt(),
            z[:, 23:59].square().mean(1, keepdim=True).sqrt(),
            z[:, 63:].square().mean(1, keepdim=True).sqrt(),
        ],
        1,
    )


def graphonly(g):
    r, w = shared(g)
    i, p, e = graph(g)
    x = attributes(g, r, w, e)
    return {"i": i, "prior": p, "x": x.clamp(-6, 6).half()}


@torch.no_grad()
def evidence(g, cs, images):
    f = graphonly(g)
    a = candidate(g, cs, images, alpha=0.0, mix=0.92)
    r, w = shared(g)
    # Store offsets in metric-normalized units, never half precision world coordinates.
    step = torch.cat(
        [
            a["pos"] / r,
            a["scale"],
            a["dc"].flatten(1),
            a["rest"].flatten(1),
            a["weight"].squeeze(-1) / w,
        ],
        1,
    ).clamp(-12, 12)
    conf = torch.log1p(a["support"].clamp_min(0)) * 0.22
    del a
    t = signal(g, cs, images, parts=16)
    z = -t["grad"] / (t["rms"] + 0.00020)
    strength = pack75(t["rms"]).mul(250).log1p() * 0.4
    x = torch.cat([f["x"].float(), pack75(z), strength, conf, step[:, :20] * 10], 1)
    assert x.shape[1] == 85 and step.shape[1] == 32
    f.update(x=x.clamp(-6.0, 6.0).half(), direction=z.half(), solution=step.half())
    assert all(torch.isfinite(v).all() for v in f.values())
    return f
