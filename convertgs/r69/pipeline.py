"""R69 frozen five-round refinement using training photos and camera poses.

A state contains the current Gaussian dictionary, the previous accepted scene
and per-point physical units. The two candidates branch from the same scene.
The global network takes derivatives of the WSR fit, the local one consults
four measurements on a spatial and a co-visibility graph, and a recurrent
fusion network proposes a common update. There is no per-scene optimizer.
"""

import math
from pathlib import Path

import torch

from . import field as R
from .evidence import evidence, graph
from .network import D, FusionNet, GlobalNet, LocalNet, decode_global
from .sampling import pictured

MO = 0.51
BLOCK = 4
HEAD_KEYS = ("means", "scales", "opacities", "quats", "features_dc", "features_rest", "weight_sh")
KEYS = ("Z", "U", "match", "lag", "unit", "peer")


def load_models(weights_dir):
    """Load a strict, unwrapped state_dict for each released component."""
    nets = []
    for cls, label in ((GlobalNet, "G"), (LocalNet, "L"), (FusionNet, "H")):
        model = cls()
        path = Path(weights_dir) / (label + ".pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        nets.append(model.cuda().eval().requires_grad_(False))
    return tuple(nets)


@torch.no_grad()
def initial(g, cs, ims):
    """Cache L and H edges once. G recomputes its spatial edges each round."""
    if len(g["means"]) < 9:
        raise ValueError("R69 needs at least nine Gaussians for eight non-self neighbors")
    if not (0 < len(cs) == len(ims)) or len({c["name"] for c in cs}) != len(cs):
        raise ValueError("Supply one feedback image per distinct training camera")
    for c, im in zip(cs, ims, strict=True):
        if tuple(c.get("background", (0, 0, 0))) != (0, 0, 0):
            raise ValueError("R69 was trained with a black background")
        if im.dtype != torch.float16 or im.shape != (3, c["height"], c["width"]):
            raise ValueError("Expected CHW half-precision RGB for every training view")
    i, p, _ = graph(g)
    j, q, count = R.graph18(g, cs, i, p)
    if not ((j >= 0).all() and j.max() < len(i) and torch.isfinite(q).all()):
        raise ValueError("Invalid co-visibility graph")
    neighbors = ((i, p), (j, q), count)
    images = [im.cuda(non_blocking=True).contiguous() for im in ims]
    return (g, None, R.units(g)), (R.flat(g), cs, images, neighbors)


def recipe(step):
    r = 0.991**step
    return {"mo": MO, "gain": 0.105 * r, "projection": 0.58, "anchor": 0.36 * r, "coherence": 0.68}


@torch.no_grad()
def enrich(c, neighbors, first, j, views):
    _near, visible, mass = neighbors
    has = visible is not None
    if has:
        i, p = visible
        # The appearance vector lives in a shared RGB/SH frame; geometric offsets do not.
        peers = R.message18(c["Z"], i, p, mass)
        peers[:, :11] = 0
        c["peer"] = peers
    if not first:
        return None
    x = c.pop("x")
    h = c.pop("hist")
    meta = h.new_zeros((len(h), 16))
    if has:
        v = c["peer"].float()
        z = c["Z"].float()
        meta[:, :12] = (R.mean17(v * z) / (R.group_rms(z) * R.group_rms(v) + 0.003)).half()
        if mass is not None:
            meta[:, 12] = (mass > 0.0).float().mean(1).half()
            meta[:, 13] = (mass * 5.0).sum(1).log1p().half()
    meta[:, 14] = math.log1p(views) / 5.0
    meta[:, 15] = math.log1p(j) / 4.0
    return torch.cat((x, h, meta), 1).clamp_(-6.0, 6.0).contiguous()


@torch.no_grad()
def context(y, anchors, cs, ims, v, unit, neighbors, j, phase, first):
    ix = R.views12(cs, 96 if not j else 32, j, phase)
    scout = R.predict16(y, v, unit, MO)
    ctx = R.make20(
        scout,
        anchors,
        pictured(cs, ix),
        pictured(ims, ix),
        None,
        None,
        v,
        j,
        331 * j + phase,
        stride=2,
        lift=0.40,
        robust=0.13,
        noise=0.012,
        features=first,
    )
    x = enrich(ctx, neighbors, first, j, len(ix))
    return x, scout, {k: ctx[k] for k in KEYS if k in ctx}


def response(scout, c, h, v, kw, fast=True):
    if fast:
        q = h[:, :60].contiguous() if h is not None else None
        return R.move20(scout, c, q, v, **kw)
    assert h is not None
    if "peer" in c:
        return R.act18(scout, c, h[:, :60], v, **kw)
    return R.act17(scout, c, h[:, :48], v, **kw)


def gated(y, scout, c, v, h, kw, fast=True, stop=True):
    d = response(scout, c, h, v, kw, fast=fast)
    dv = d if v is None else d + MO * v.float()
    if h is None or not stop:
        return R.apply_delta(scout, d, c["unit"]), dv.half()
    # Blend the whole motion, including momentum, with the identity operation.
    # Taking the identity also cancels the accumulated velocity for this band.
    # At zero outputs this reproduces the existing fixed response (up to roundoff).
    ix, _ = R.maps10()
    gate = (1.0 + 1.12 * torch.tanh(1.6 * h[:, 60:72])).clamp(0.0, 1.045).index_select(1, ix)
    a = R.flat(y)
    t = R.flat(R.apply_delta(scout, d, c["unit"]))
    out = R.pack(y, a + gate * (t - a))
    vel = dv * gate
    if fast:
        vel = vel.half()
    else:
        # Same rounded velocity on replay, straight-through derivative of the storage cast.
        vel = vel + (vel.half().float() - vel).detach()
    return out, vel


@torch.no_grad()
def segment(model, state, scene, j, phase, record=False):
    # scene contains only support cameras, fit photos, original scene attributes and a graph.
    y, v, unit = state
    source, cs, ims, neighbors = scene
    assert j % BLOCK == 0
    memory = []
    for r in range(BLOCK):
        step = j + r
        xx, g, c = context(y, source, cs, ims, v, unit, neighbors, step, phase, r == 0)
        if r == 0:
            x = xx
            if x is None:
                h = None
            else:
                h = model(x, neighbors[:2])
                if record:
                    assert h is not None
        y, v = gated(y, g, c, v, h, recipe(step), fast=True, stop=True)
        unit = c["unit"]
        if record:
            memory.append(c)
        del xx, g, c
    return (y, v, unit), (x, h, memory)


def delta_raw(g, raw):
    d = R.flat(g) - raw
    # Replace antipodal quaternion by its representation closest to the origin quaternion
    q = raw[:, 7:11]
    dq = d[:, 7:11]
    dq.copy_(torch.where(((q + dq) * q).sum(1, True) < 0.0, -2.0 * q - dq, dq))
    return d


def proposal(m, y, prev, ctx, j):
    y1 = decode_global(y, ctx, m(ctx))
    if prev is None:
        return y1
    fac = 0.42 if j + 1 < 4 else 0.22
    return dict(
        y1,
        **{
            k: y1[k] + (y[k] - prev[k]) * fac * (0.4 if k.startswith("features") else 1.0)
            for k in HEAD_KEYS
        },
    )


def factors(h):
    # The final four readouts are shared between image supervision and the auxiliary objective.
    a, b = h[:, :12], h[:, 12:24]
    total = h[:, 24:25]
    part = h[:, 25:28].repeat_interleave(4, dim=1)
    trust = (1.0 + 1.14 * torch.tanh(1.30 * (a + 0.13 * total + 0.17 * part))).clamp(0.0, 2.1)
    # When replacing the current broad move seems harmful a smaller local move can still be chosen.
    bend = (1.44 * torch.tanh(1.5 * (b - 0.11 * total - 0.14 * part))).clamp(-0.30, 1.44)
    return trust, bend


def decode(f, h, ix):
    # All three vectors refer to the PLY coordinate frame. R.pack renormalizes quaternions.
    trust, bend = factors(h)
    a = trust.index_select(1, ix)
    b = bend.index_select(1, ix)
    raw = f["y"] + a * f["displacement"] + b * f["bend"]
    return R.pack({"means": raw[:, :3]}, raw)


@torch.no_grad()
def commit(before, proposal, f, h):
    if h is None:
        # Equal mixing in PLY coordinates with antipodal quaternions aligned.
        y = R.pack(proposal[0], f["y"] + 0.5 * (f["displacement"] + f["bend"]))
    else:
        y = decode(f, h, R.maps10()[0])
        y = {**proposal[0], **y}
    return (y, before[0], R.units(y))


@torch.no_grad()
def prepare(base, state, env, b, phase):
    old, prev, units = state
    _, cs, images, neighbors = env
    # Neither branch can look at the other candidate. The two describe different
    # fits at the current scene. R64 keeps its extrapolation from the previous accepted state.
    ctx = evidence(old, cs, images)
    broad = proposal(base[0], old, prev, ctx, b)
    del ctx
    y = R.flat(old)
    d = delta_raw(broad, y)
    p = R.pack(old, y + d)
    del broad
    nxt = (p, old, units)
    # R65 local readout starts without momentum and takes exactly four substeps.
    # The post-initial 32-view window rotates by a deterministic seed. No held view.
    local, (x, h, _) = segment(
        base[1], (old, None, units), (y, cs, images, neighbors), 0, phase + 101 * b
    )
    turn = delta_raw(local[0], y)
    del local

    def scale(u):
        z = u.clone()
        z[:, :3] /= units[:, :1].clamp_min(1.0e-12)
        z[:, 59:] /= units[:, 1:]
        return z * R.inv17()

    u = scale(d)
    v = scale(turn)
    um = R.group_rms(u)
    vm = R.group_rms(v)
    angle = R.mean17(u * v) / (0.00002 + um * vm)
    z = x.new_empty((len(x), D))
    # These 40 channels are reserved in the checkpoint and masked in H.
    z[:, :40].zero_()
    z[:, 40:184] = x
    z[:, 184:256] = h.tanh()
    z[:, 256:268] = torch.log((0.0005 + um) / (0.0005 + vm))
    z[:, 268:280] = angle
    z.clamp_(-6.0, 6.0)
    return nxt, {"y": y, "displacement": d, "bend": turn}, z


@torch.no_grad()
def predict(models, g, cameras, images):
    """Five frozen rounds with no held-out cameras, labels, scoring or tuning."""
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in models):
        raise RuntimeError("Freeze all three networks before inference")
    state, env = initial(g, cameras, images)
    edge = env[-1][0]
    hidden = None
    for b in range(5):
        trial, f, x = prepare(models[:2], state, env, b, 0)
        h, hidden = models[2](x, hidden, edge)
        state = commit(state, trial, f, h)
        del trial, f, x, h
    out = state[0]
    if not all(torch.isfinite(out[k]).all() for k in HEAD_KEYS):
        raise FloatingPointError("Non-finite Gaussian after R69 inference")
    return out
