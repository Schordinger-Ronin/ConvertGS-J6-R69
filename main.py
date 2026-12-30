"""Run ConvertGS on an arbitrary supported PLY. No benchmark names or fixed paths."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Graphdeco 3DGS or 79-field WSR PLY")
    p.add_argument("--output", type=Path, required=True, help="New WSR PLY. Existing files are protected")
    p.add_argument("--scene", type=Path, help="COLMAP directory with images and sparse/0")
    p.add_argument("--split", type=Path, help="Training allowlist JSON. Default: SCENE/split.json, else every 8th held out")
    p.add_argument("--images", default="images", help="Image directory relative to scene")
    p.add_argument("--holdout", type=int, default=8, help="Stride used only without a split JSON")
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--stage", choices=["auto", "j6", "r69", "init"], default="auto",
                   help="auto: 3DGS runs J6 then R69, WSR runs R69. init: only add constant weights")
    p.add_argument("--budget", type=int, default=1_000_000, help="Maximum Gaussians retained by J6")
    p.add_argument("--save-j6", type=Path, help="Also export the intermediate J6 model during a two-stage run")
    p.add_argument("--weights", type=Path, default=HERE / "weights", help="Directory containing G.pt, L.pt and H.pt")
    p.add_argument("--sigma", type=float, help="Required for init only. WSR depth limit in scene units")
    p.add_argument("--background-weight", type=float, default=0.02, help="init only")
    return p


def _plan(stage, is_wsr):
    if stage in {"j6", "init"} and is_wsr:
        raise ValueError("J6 and init take an ordered 3DGS input, not a WSR model")
    if stage == "r69" and not is_wsr:
        raise ValueError("R69 takes a WSR model. Use --stage auto for ordered 3DGS")
    if stage == "auto":
        return ["r69"] if is_wsr else ["j6", "r69"]
    return [stage]


def _check_paths(args):
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    targets = [args.output] + ([args.save_j6] if args.save_j6 else [])
    if len(set(p.resolve() for p in targets)) != len(targets):
        raise ValueError("Choose distinct intermediate and final PLY filenames")
    for p in targets:
        if p.suffix.lower() != ".ply":
            raise ValueError("Expected .ply output")
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"Output already exists: {p}")


def run(args):
    import torch
    from convertgs.io import initialize, load_ply, save_wsr_ply
    from convertgs.cameras import load_cameras

    _check_paths(args)
    start = time.perf_counter()
    if args.stage != "init":
        if not args.scene:
            raise ValueError("J6/R69 need --scene with training images and cameras. See --stage init for PLY only")
        if args.sigma is not None or args.background_weight != 0.02:
            raise ValueError("Only --stage init accepts manual global parameters")
        if not torch.cuda.is_available():
            raise RuntimeError("J6/R69 require a CUDA build of PyTorch and an NVIDIA GPU")
    elif args.sigma is None:
        raise ValueError("--stage init requires --sigma in scene depth units")
    device = "cpu" if args.stage == "init" else "cuda"
    g = load_ply(args.input, device=device)
    plan = _plan(args.stage, "weight_sh" in g)
    if args.save_j6 and len(plan) != 2:
        raise ValueError("--save-j6 is for two-stage runs. For J6 alone use --output")
    count = len(g["means"])
    if "j6" in plan and args.budget < 2:
        raise ValueError("J6 budget must be at least 2")
    if "r69" in plan:
        if (min(args.budget, count) if "j6" in plan else count) < 9:
            raise ValueError("R69 needs at least 9 points for an eight-neighbor graph")
        for name in ("G.pt", "L.pt", "H.pt"):
            if not (args.weights / name).is_file():
                raise FileNotFoundError(args.weights / name)
    cameras = [] if device == "cpu" else load_cameras(
        args.scene, args.split, holdout=args.holdout, max_width=args.max_width, image_dir=args.images)
    print(f"Loaded {count:,} Gaussians and {len(cameras)} training cameras", flush=True)
    report = dict(input_gaussians=count, train_cameras=len(cameras))
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(20261211)

    # Each stage takes raw (logit/log-scale) parameters and returns raw WSR.
    # Keeping gradients disabled here is independent of offline network training.
    with torch.no_grad():
        for i, stage in enumerate(plan, 1):
            print(f"[{i}/{len(plan)}] {stage.upper()}", flush=True)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if stage == "init":
                g = initialize(g, args.sigma, args.background_weight)
            elif stage == "j6":
                from convertgs.j6 import convert
                g = convert(g, cameras, budget=args.budget)
            else:
                from convertgs.r69 import refine
                g = refine(g, cameras, args.weights)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            report[stage + "_wall_s"] = round(seconds, 3)
            print(f"  {len(g['means']):,} points, {seconds:.2f} s", flush=True)
            if stage == "j6" and args.save_j6:
                save_wsr_ply(args.save_j6, g)
        save_wsr_ply(args.output, g)
    report.update(output=str(args.output), output_gaussians=len(g["means"]),
                  total_wall_s=round(time.perf_counter() - start, 3))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError, FloatingPointError) as exc:
        sys.exit(f"ConvertGS: {exc}")


if __name__ == "__main__":
    main()
