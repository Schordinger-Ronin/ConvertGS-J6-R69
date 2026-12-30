"""One fixed-scene WSR feedback pass, without retaining a rendering tape."""

from operator import index

import torch

from .vjp import Solver, rates


@torch.no_grad()
def signal(g, cs, images, parts=8, loss=(0.0, 1.0, 0.0, 0.0)):
    """Compute first and RMS moments across interleaved camera groups.

    Each camera is used once on the original scene. As in field63.pool,
    group responses are sums, without division by pixel or view count.
    The P nonempty groups cs[k::P] differ in size by at most one.
    A group contributes 1/P to each moment, including zero responses.

    grad and rms columns are xyz, log scale, quaternion, opacity logit,
    RGB DC, 15 RGB triples in SH order, and 16 scalar SH weights.
    Only position and weight derivatives are scaled by rad and wn.
    """
    m = len(cs)
    p = min(index(parts), m)
    if p <= 0 or len(images) != m:
        raise ValueError("Expected matching nonempty cameras/images and positive parts")
    if len({c["name"] for c in cs}) != m:
        raise ValueError("Repeated feedback camera")
    xyz = g["means"]
    n = len(xyz)
    if not n or xyz.dtype != torch.float32:
        raise ValueError("Expected nonempty float32 WSR scene")
    scales = g["scales"].float().sort(dim=1, descending=True).values
    rad = ((scales[:, :1] + scales[:, 1:2]) * 0.5).exp_().clamp_min_(1.0e-7)
    rad.clamp_(max=4.0 * rad.median())
    wn = g["weight_sh"][:, 0, 0:1].float().abs().clamp_(0.15, 15.0)
    del scales

    params = rates(loss=loss)
    solver = Solver(g, cs, update=False)
    geo, sh = solver.geo_grad, solver.coef_grad
    if geo.shape != (n, 11) or sh.shape != (n, 16, 4):
        raise ValueError("Unexpected WSR adjoint buffer dimensions")
    grad = xyz.new_zeros((n, 75))
    rms = torch.zeros_like(grad)

    # Accumulate into views of the two final buffers. Avoid materializing
    # an additional 75-float array for every Gaussian in each group.
    def accumulate(first, second, src):
        first.add_(src)
        second.addcmul_(src, src)

    for k in range(p):
        geo.zero_()
        sh.zero_()
        for j in range(k, m, p):
            target = (
                images[j].to(device=xyz.device, dtype=torch.float16, non_blocking=True).contiguous()
            )
            solver.step(j, target, params, False)
            del target
        geo[:, :3].mul_(rad)
        sh[:, :, 3].mul_(wn)
        accumulate(grad[:, :11], rms[:, :11], geo)
        accumulate(grad[:, 11:59].view(n, 16, 3), rms[:, 11:59].view(n, 16, 3), sh[:, :, :3])
        accumulate(grad[:, 59:], rms[:, 59:], sh[:, :, 3])
    solver.s.check()
    del solver, geo, sh
    grad.div_(p)
    rms.div_(p).sqrt_()
    result = {"grad": grad, "rms": rms, "rad": rad, "wn": wn}
    limits = torch.stack([v for x in result.values() for v in torch.aminmax(x)])
    if not torch.isfinite(limits).all().item():
        raise FloatingPointError("Nonfinite WSR feedback or unit scale")
    return result
