"""Frozen R69 refinement of J6 Gaussian models."""


def refine(g, cameras, weights_dir):
    """Return a new WSR tensor dictionary with unchanged count, sigma and background.

    g is a raw Stage 1 WSR model on the selected CUDA device. cameras contains
    training views only. The checkpoint was validated at 1M splats. Eight
    distinct non-self neighbors require a minimum of nine input Gaussians.
    """
    from pathlib import Path

    import torch

    from ..io import load_image
    from .build import HERE, LIBRARIES

    if not torch.cuda.is_available() or not g["means"].is_cuda:
        raise ValueError("Expected a CUDA WSR scene")
    if len(g["means"]) < 9 or not cameras:
        raise ValueError("R69 needs at least nine Gaussians and one training view")
    paths = [HERE / "_build" / (name + ".so") for name in LIBRARIES]
    paths += [HERE.parent / "j6" / "_build" / f"{name}.so" for name in ("native20", "window")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Build first with python -m convertgs.j6.build "
                "and python -m convertgs.r69.build"
            )
    from .pipeline import load_models, predict

    with (
        torch.cuda.device(g["means"].device),
        torch.no_grad(),
        torch.autocast("cuda", enabled=False),
    ):
        saved = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            models = load_models(Path(weights_dir))
            # The camera list is the training allowlist. No directory scan.
            images = [load_image(c).half().contiguous().pin_memory() for c in cameras]
            return predict(models, g, cameras, images)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved
