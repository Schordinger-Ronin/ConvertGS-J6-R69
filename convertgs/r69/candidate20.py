"""One WSR measurement pass for a frozen J6 model, without updating that model."""

import torch


@torch.no_grad()
def candidate(g, cs, images, alpha=0.0, mix=0.9):
    """Extract additive proposals using the first dynamic_refine.analytic20 sweep.

    Supply ordered training cameras and matching CHW targets (CPU FP16 is fine).
    The 20 unknowns are local. The returned deltas use the original PLY bases.
    Add rest to features_rest[:, :3], broadcast scale across the three log axes,
    and add weight directly to weight_sh. Support is the sum of each Gaussian's
    WSR pixel shares over all supplied views, without averaging or normalization.
    """
    from ..j6 import dynamic_refine as dr

    if not len(cs) or len(cs) != len(images):
        raise ValueError("Need one training image per camera and at least one camera")
    x = g["means"]
    n = len(x)
    if not n or x.shape != (n, 3) or x.dtype != torch.float32 or not x.is_contiguous():
        raise ValueError("Expected nonempty, contiguous FP32 Gaussian centers")
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Disable TF32 to match the J6 solver")

    with torch.autocast(device_type=x.device.type, enabled=False):
        centers = dr.controls(cs, x)
        axes = dr.base.frames(g)
        acc = dr.base.blank(x)
        ext = x.new_zeros(60, n)
        coeff, amplitude = dr.gpu.coeff(g["weight_sh"], "product")
        sweep = dr.Sweep(g, cs)
        for j, target in enumerate(images):
            mass, moments = dr.sample(sweep, j, axes, target, alpha, mix)
            dr.base.add(acc, x, mass, moments, centers[j])
            dr.gpu.add(ext, x, mass, moments, centers[j], coeff, amplitude)
        sweep.check()
        del sweep, mass, moments, amplitude

        # Keep the same block size, pivot, regularization and trust region as J6.
        # The first iteration has no history and no accumulated displacement.
        chunks = []
        for start in range(0, n, 131072):
            sl = slice(start, start + 131072)
            base = dr.base.unpack(acc[:, sl])
            system = dr.solve.assemble(base, dr.gpu.expand(ext[:, sl]))
            offset = x.new_zeros(len(x[sl]), 5)
            q, h, _, ok = dr.solve.update(system, dr.solve.REG["medium"], None, offset)
            chunks.append((q, h, ok, base[4]))  # base[4] is sum of mass, base[5] counts views.
            del system, base
        q, h, ok, support = (torch.cat(parts) for parts in zip(*chunks))
        del acc, ext, chunks

        # Undo the solver's perspective coordinates and area-preserving pivot.
        s = 1.0 + q[:, 0]
        shift = (h / s[:, None]).view(n, 4, 3)
        motion = q[:, 1:] / s[:, None]
        gain = s * torch.exp(-2.0 * motion[:, 0])
        updated = dr.gpu.transport(coeff, motion[:, 4:], "product") * gain[:, None, None]
        out = {
            "dc": shift[:, :1] / dr.C0,
            "rest": shift[:, 1:] / dr.C1,
            "pos": dr.mul(axes, motion[:, 1:4]),
            "scale": motion[:, :1],
            "weight": updated - g["weight_sh"],
            "support": support[:, None],
        }
        sizes = {
            "dc": (1, 3),
            "rest": (3, 3),
            "pos": (3,),
            "scale": (1,),
            "weight": (16, 1),
            "support": (1,),
        }
        for key, value in out.items():
            if value.shape != (n, *sizes[key]) or value.dtype != torch.float32:
                raise RuntimeError(f"Unexpected {key} layout {value.shape}, {value.dtype}")
            out[key] = value.contiguous()
        checks = torch.stack([ok.all(), *(v.isfinite().all() for v in out.values())])
        if not checks.all().item():
            raise FloatingPointError("Failed 20-variable solve or non-finite proposal")
        return out
