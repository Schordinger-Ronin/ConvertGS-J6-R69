"""Optional native integration check. Synthetic scene only. No optimizer steps."""
from pathlib import Path

import numpy as np
import torch

from convertgs.r69.network import GlobalNet, LocalNet, FusionNet
from convertgs.r69.pipeline import load_models, predict
from training.steps import global_step, local_step, fusion_step
from convertgs.j6 import convert


def main():
    torch.manual_seed(27)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    n = 1025
    means = torch.rand(n, 3, device="cuda") - 0.5
    means[:, 2] -= 2
    src = dict(means=means, features_dc=torch.randn(n, 1, 3, device="cuda") * 0.2,
               features_rest=means.new_zeros(n, 15, 3), opacities=means.new_zeros(n, 1),
               scales=means.new_full((n, 3), -3.6), quats=means.new_zeros(n, 4))
    src["quats"][:, 0] = 1.
    cams = []
    for i in range(7):
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = (i - 3) * 0.06
        cams.append(dict(name=str(i), c2w=pose, center=pose[:3, 3].copy(),
                         intrinsics=np.array([[85, 0, 40], [0, 85, 32], [0, 0, 1]], dtype=np.float32),
                         width=80, height=64, background=(0., 0., 0.)))
    cs, query = cams[:5], cams[5:]
    # J6 uses only the ordered teacher for a set this small.
    g = convert(src, cs, budget=961)
    assert len(g["means"]) == 961
    photos = [torch.rand(3, 64, 80, device="cuda", dtype=torch.float16) for _ in cs]
    targets = [torch.rand(3, 64, 80, dtype=torch.float16) for _ in query]
    batch = g, cs, photos, query, targets
    frozen = load_models(Path(__file__).resolve().parents[1] / "weights")
    y = predict(frozen, g, cs, photos)
    assert len(y["means"]) == len(g["means"])
    print("J6 and frozen R69 OK", flush=True)
    for cls, fun in (
        (GlobalNet, lambda net: global_step(net, batch)),
        (LocalNet, lambda net: local_step(net, batch, 2, 0, 256)),
        (FusionNet, lambda net: fusion_step(net, frozen[2], frozen[:2], batch, 2, 2, 256)),
    ):
        net = cls().cuda().train()
        loss, mse = fun(net)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        assert float(norm) > 0 and np.isfinite(loss + mse)
        print(cls.__name__, "loss", loss, "grad norm", float(norm), flush=True)


if __name__ == "__main__":
    main()
