"""Directed eight-neighbor graph using Morton windows and Gaussian overlap.

Sort local candidates by Euclidean distance. Rerank their shapes by the
Bhattacharyya distance of regularized normal distributions. Keep five close
neighbors and three spanning the remaining ranks when enough points exist.
"""

import torch

EDGE_FIELDS = (
    "local_dx",
    "local_dy",
    "local_dz",
    "log_radial",
    "log_bhattacharyya",
    "overlap",
    "log_spatial",
    "log_shape",
    "abs_cos_long",
    "abs_cos_short",
    "plane_i",
    "plane_j",
    "delta_log_long",
    "delta_log_mid",
    "delta_log_short",
    "context",
)
EDGE_DIM = len(EDGE_FIELDS)


def _orient(e, view):
    # A missing or locally orthogonal camera direction uses a reproducible
    # fallback. In a tie, the first dominant world coordinate is positive.
    sign = e.gather(1, e.abs().argmax(1, keepdim=True))
    if view is not None:
        dot = (view * e).sum(1, keepdim=True)
        sign = torch.where(dot.abs() > 1.0e-7, dot, sign)
    return torch.where(sign < 0, -e, e)


def local_frame(log_scale, quat, view_dir=None):
    """Return [B,3,3] basis with *columns* long/middle/short, and sorted logs.

    view_dir is an optional per-point reference from the mean toward cameras.
    Transforms local increments by U @ x. Tied lengths keep input axis order.
    """
    quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1.0e-20)
    w, x, y, z = quat.unbind(1)
    # Each row is one world-space axis, before sorting.
    axes = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y + w * z),
            2 * (x * z - w * y),
            2 * (x * y - w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z + w * x),
            2 * (x * z + w * y),
            2 * (y * z - w * x),
            1 - 2 * (x * x + y * y),
        ),
        1,
    ).view(-1, 3, 3)
    logs, order = log_scale.sort(dim=1, descending=True, stable=True)
    axes = axes.gather(1, order[..., None].expand(-1, -1, 3))
    e1 = _orient(axes[:, 0], view_dir)
    e3 = _orient(axes[:, 2], view_dir)
    e2 = torch.linalg.cross(e3, e1, dim=1)
    return torch.stack((e1, e2, e3), dim=2), logs


def _geometry(xyz, logs, quat, view, device, chunk):
    # FP64 keeps Cholesky stable for the very flat Gaussians found in 3DGS.
    # Only six entries are stored for each symmetric covariance matrix.
    n = len(xyz)
    geom = torch.empty((n, 10), device=device, dtype=torch.float64)
    frames = torch.empty((n, 3, 3), device=device, dtype=torch.float32)
    sorted_logs = torch.empty((n, 3), device=device, dtype=torch.float32)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)

        def block(a, sl=sl):
            return a[sl].to(device=device, dtype=torch.float64)

        u, s = local_frame(
            block(logs).clamp(-40, 40), block(quat), block(view) if view is not None else None
        )
        # Isotropic regularization relative to this ellipsoid's largest
        # variance, preserving scale invariance across scene coordinates.
        var = torch.exp(2.0 * s)
        var = var + 1.0e-8 * var[:, :1]
        x, y, z = u.unbind(1)

        def dot(a, b, var=var):
            return (a * b * var).sum(1)

        geom[sl, :3] = block(xyz)
        geom[sl, 3:9] = torch.stack(
            (dot(x, x), dot(x, y), dot(x, z), dot(y, y), dot(y, z), dot(z, z)), 1
        )
        geom[sl, 9] = var.log().sum(1)
        frames[sl], sorted_logs[sl] = u, s
    return geom, frames, sorted_logs


def _score(center, neighbor):
    """Bhattacharyya distance via Cholesky without materializing dense [B,C,3,3]."""
    xx, xy, xz, yy, yz, zz = ((center[..., 3:9] + neighbor[..., 3:9]) * 0.5).unbind(-1)
    a = xx.sqrt()
    b, c = xy / a, xz / a
    d = (yy - b * b).clamp_min(1.0e-60).sqrt()
    e = (yz - b * c) / d
    f = (zz - c * c - e * e).clamp_min(1.0e-60).sqrt()
    x, y, z = (neighbor[..., :3] - center[..., :3]).unbind(-1)
    q1 = x / a
    q2 = (y - b * q1) / d
    q3 = (z - c * q1 - e * q2) / f
    spatial = 0.125 * (q1.square() + q2.square() + q3.square())
    shape = (a.log() + d.log() + f.log() - 0.25 * (center[..., 9] + neighbor[..., 9])).clamp_min_(
        0.0
    )
    return spatial, shape


def _select(spatial, shape, k, valid_count=None):
    batch, count = spatial.shape
    near = (2 * k + 1) // 3
    if count == k:
        # There is no broader context beyond the k nearest candidates.
        near = k
    scores = spatial + shape
    if valid_count is not None:
        # Morton streams may contain fewer unique candidates than the cap.
        scores.masked_fill_(
            torch.arange(count, device=scores.device)[None] >= valid_count[:, None], torch.inf
        )
    chosen = torch.argsort(scores, dim=1, stable=True)[:, :near]
    if near == k:
        return chosen, near
    # Unselected columns stay in their original Euclidean order.
    remaining = torch.arange(count, device=chosen.device).expand(batch, -1).clone()
    remaining.scatter_(1, chosen, count)
    remaining = remaining.sort(1).values
    far = k - near
    rank = torch.arange(1, far + 1, device=chosen.device)
    if valid_count is None:
        context = remaining.index_select(1, rank * (count - near) // far - 1)
    else:
        rank = rank[None] * (valid_count[:, None] - near) // far - 1
        context = remaining.gather(1, rank)
    return torch.cat((chosen, context), 1), near


def _edges(geometry, sl, cand, k, valid_count=None):
    geom, frames, logs = geometry
    center = geom[sl, None, :]
    spatial, shape = _score(center, geom[cand])
    pick, near = _select(spatial, shape, k, valid_count)
    idx = cand.gather(1, pick)
    spatial = spatial.gather(1, pick).float()
    shape = shape.gather(1, pick).float()
    dist = spatial + shape
    delta = (geom[idx][..., :3] - center[..., :3]).float()
    radius = torch.linalg.vector_norm(delta, dim=-1)
    ui, uj = frames[sl], frames[idx]
    si, sj = logs[sl, None, :], logs[idx]
    # The 3 local coordinates are signed and measured in the target's own
    # standard deviations. The global radial contrast is symmetric.
    # Keep edge geometry at FP32 when called from a mixed-precision network.
    with torch.autocast(device_type=delta.device.type, enabled=False):
        local = torch.bmm(delta, ui)
    pos = torch.asinh(local * (-si).exp()).clamp(-12, 12)
    log_radial = torch.log1p(radius * (-0.5 * (si + sj).mean(-1)).exp())
    cos = (ui[:, None] * uj).sum(-2).abs().clamp_max_(1.0)
    length = radius.clamp_min(1.0e-20)
    plane_i = local[..., 2].abs() / length
    plane_j = (delta * uj[..., 2]).sum(-1).abs() / length
    edge = torch.empty((*idx.shape, EDGE_DIM), device=idx.device, dtype=torch.float32)
    edge[..., :3] = pos
    edge[..., 3:12] = torch.stack(
        (
            log_radial,
            dist.log1p(),
            (-dist).exp(),
            spatial.log1p(),
            shape.log1p(),
            cos[..., 0],
            cos[..., 2],
            plane_i,
            plane_j,
        ),
        -1,
    )
    edge[..., 12:15] = sj - si
    edge[..., 15] = 0.0
    edge[:, near:, 15] = 1.0
    return idx.to(torch.int32), edge.clamp_(-12, 12).to(torch.float16)


def _spread(v):
    """Split 21 bits into every third bit, using only positive signed masks."""
    v = (v | (v << 32)) & 0x001F00000000FFFF
    v = (v | (v << 16)) & 0x001F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    return (v | (v << 2)) & 0x1249249249249249


def _morton(xyz, shift):
    # One uniform world scale per rotation. Padding allows subgrid translations
    # to change cell boundaries without clipping points at either end.
    lo, hi = xyz.amin(0), xyz.amax(0)
    scale = (hi - lo).amax().clamp_min(1.0e-30)
    u = (xyz - lo) * (0.84 / scale) + shift
    x, y, z = (u * (1 << 21)).to(torch.int64).clamp_(0, (1 << 21) - 1).unbind(1)
    return _spread(x) | (_spread(y) << 1) | (_spread(z) << 2)


def _orders(xyz):
    # Orthonormal rows. FP64 avoids TF32 quantization before computing 21-bit codes.
    rotations = (
        xyz.new_tensor(
            [
                [[3, 0, 0], [0, 3, 0], [0, 0, 3]],
                [[2, -2, 1], [1, 2, 2], [-2, -1, 2]],
                [[1, -2, 2], [2, 2, 1], [-2, 1, 2]],
            ]
        )
        / 3.0
    )
    shifts = xyz.new_tensor([[0.011, 0.053, 0.093], [0.127, 0.023, 0.031], [0.047, 0.107, 0.143]])
    ids = torch.arange(len(xyz), device=xyz.device)
    streams = []
    for u, shift in zip(rotations.unbind(0), shifts.unbind(0)):
        order = _morton(xyz @ u.T, shift).argsort(stable=True)
        rank = torch.empty_like(order)
        rank.scatter_(0, order, ids)
        streams.append((order, rank))
    return streams


def _candidates(xyz, streams, sl, offsets, cap):
    """Gather fixed-width Morton windows. Padding duplicates sort after valid ids."""
    pieces = []
    width = offsets.numel()
    for order, rank in streams:
        center = rank[sl, None]
        start = (center - width // 2).clamp(0, len(xyz) - width - 1)
        positions = start + offsets[None]
        positions.add_((positions >= center).to(positions.dtype))
        pieces.append(order[positions])
    ids = torch.cat(pieces, 1).sort(1).values
    # First stream alone guarantees >= k unique, non-self candidates, even
    # on identical positions. Distance then id determine the Euclidean order.
    duplicates = ids[:, 1:] == ids[:, :-1]
    d2 = (xyz[ids] - xyz[sl, None, :]).square().sum(-1)
    d2[:, 1:].masked_fill_(duplicates, torch.inf)
    cols = d2.argsort(dim=1, stable=True)[:, :cap]
    valid = (ids.size(1) - duplicates.sum(1)).clamp_max_(cap)
    return ids.gather(1, cols), valid


@torch.no_grad()
def build_graph(
    xyz,
    log_scale,
    quat,
    k=8,
    candidates=24,
    chunk=32768,
    *,
    view_dir=None,
    half_window=None,
    progress=None,
):
    """Return int32 [N,k], fp16 [N,k,16] on the input device.

    The optional reference vector points from each center toward the cameras.
    Slice geometry computation to avoid allocating all N*C distances. This
    function neither probes device availability nor performs automatic offload.
    Rebuild after topology changes. No nearest-neighbor guarantee outside the
    candidate windows. Raise candidates to trade throughput for graph quality.
    """
    n = len(xyz)
    if not (1 <= k < n < 2**31 and candidates >= k and chunk > 0):
        raise ValueError("Require 1 <= k < N, candidates >= k, chunk > 0 and int32 indices.")
    if half_window is None:
        half_window = max((k + 1) // 2, (candidates + 2) // 3)
    if half_window < 1 or 2 * half_window < k or 6 * half_window < candidates:
        raise ValueError("Require 2*half_window >= k and 6*half_window >= candidates.")
    device = xyz.device
    data = []
    for t, d in ((xyz, 3), (log_scale, 3), (quat, 4)) + (
        ((view_dir, 3),) if view_dir is not None else ()
    ):
        if t.device != device or tuple(t.shape) != (n, d):
            raise ValueError(f"Expected tensor of shape {(n, d)} on {device}.")
        data.append(t.detach().float().contiguous())
    if not torch.stack([t.isfinite().all() for t in data]).all().item():
        raise ValueError("Geometry contains non-finite values.")
    candidates = min(n - 1, candidates)
    width = min(n - 1, 2 * half_window)
    chunk = min(chunk, max(1, (1 << 19) // candidates), max(1, (1 << 20) // (3 * width)))
    geom = _geometry(data[0], data[1], data[2], data[3] if len(data) == 4 else None, device, chunk)
    coords = geom[0][:, :3].contiguous()
    streams = _orders(coords)
    offsets = torch.arange(width, device=device)
    idx = torch.empty((n, k), dtype=torch.int32, device=device)
    edge = torch.empty((n, k, EDGE_DIM), dtype=torch.float16, device=device)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        sl = slice(start, stop)
        cand, valid = _candidates(coords, streams, sl, offsets, candidates)
        idx[sl], edge[sl] = _edges(geom, sl, cand, k, valid)
        if progress:
            progress(stop, n)
    return idx, edge
