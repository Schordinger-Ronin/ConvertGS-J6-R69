"""Portable training of R69 using preconverted WSR scenes.

Run from the repository root with python -m training.train --help.
"""

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

from .data import load_batch, read_manifest
from .schedule import RECIPES, schedule


def _atomic_save(payload, path):
    import torch

    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def _fingerprint(scenes, stage, epochs, out):
    """Protect against resuming with a different plan or frozen network."""
    signature = {
        "stage": stage,
        "epochs": epochs,
        "recipe": asdict(RECIPES[stage]),
        "scenes": [asdict(scene) for scene in scenes],
    }
    if stage == "H":
        for name in ("G", "L"):
            signature[name] = hashlib.sha256((out / f"{name}.pt").read_bytes()).hexdigest()
    encoded = json.dumps(signature, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _train_stage(stage, args, scenes):
    import torch

    from convertgs.r69.network import FusionNet, GlobalNet, LocalNet

    from .steps import fusion_step, global_step, local_step

    cfg = RECIPES[stage]
    epochs = args.epochs or cfg.epochs
    plan = list(schedule(stage, len(scenes), epochs))
    out = args.out
    exported = out / f"{stage}.pt"
    checkpoint = out / f"{stage}.resume.pt"
    fingerprint = _fingerprint(scenes, stage, epochs, out)
    if (exported.exists() or checkpoint.exists()) and not args.resume:
        raise FileExistsError(f"{stage} already exists in {out}. Use --resume or a new output.")
    if exported.exists() and not checkpoint.exists():
        raise ValueError(f"No matching training state for {exported}. Use a new output.")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    classes = {"G": GlobalNet, "L": LocalNet, "H": FusionNet}
    net = classes[stage]().cuda().train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg.peak_lr, betas=(0.9, 0.99), weight_decay=cfg.decay, fused=True
    )
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError(f"{stage} schedule, data roles, or upstream weights changed")
        start = state["completed"]
        if not 0 < start <= len(plan):
            raise ValueError(f"Invalid {stage} checkpoint step: {start}")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        del state
        if start == len(plan) and exported.exists():
            expected = torch.load(exported, map_location="cpu", weights_only=True)
            weights = ema.state_dict()
            if set(expected) != set(weights) or any(
                not torch.equal(expected[key], v.cpu()) for key, v in weights.items()
            ):
                raise ValueError(f"{exported} does not match the completed EMA")
            print(f"{stage}: complete, reusing {exported}", flush=True)
            return
        if exported.exists():
            raise ValueError(f"Found {exported} with an unfinished checkpoint")

    if stage == "H":
        base = []
        for key in ("G", "L"):
            m = classes[key]()
            m.load_state_dict(torch.load(out / f"{key}.pt", map_location="cpu", weights_only=True))
            base.append(m.cuda().eval().requires_grad_(False))

    # The published L checkpoint came from epoch one of a two-epoch LR schedule.
    horizon = max(len(plan), 2 * len(scenes)) if stage == "L" else len(plan)
    begin = time.monotonic()
    print(f"{stage}: starting at {start}/{len(plan)}", flush=True)
    for index in range(start, len(plan)):
        scene_idx, rotation, blocks = plan[index]
        scene = scenes[scene_idx]
        rate = cfg.learning_rate(index, horizon)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        batch = load_batch(scene, rotation)
        if len(batch[0]["means"]) < 9:
            raise ValueError(f"{scene.name}: R69 requires at least nine Gaussians")
        if stage == "G":
            loss, mse = global_step(net, batch)
        elif stage == "L":
            loss, mse = local_step(net, batch, blocks, rotation, args.chunk)
        else:
            loss, mse = fusion_step(net, ema, base, batch, blocks, rotation, args.chunk)
        del batch
        if not math.isfinite(loss + mse):
            raise FloatingPointError(f"{stage}/{scene.name}: nonfinite query loss")
        norm = float(
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip, error_if_nonfinite=True)
        )
        if norm == 0.0:
            raise RuntimeError(
                f"{stage}/{scene.name}: zero gradient. Check alignment and visibility."
            )
        opt.step()
        completed = index + 1
        with torch.no_grad():
            for averaged, current in zip(ema.parameters(), net.parameters(), strict=True):
                averaged.lerp_(current, max(cfg.ema_rate, 1.0 / completed))
        if completed % args.save_every == 0 or completed % len(scenes) == 0:
            _atomic_save(
                {
                    "fingerprint": fingerprint,
                    "completed": completed,
                    "net": net.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                },
                checkpoint,
            )
        elapsed = time.monotonic() - begin
        eta = elapsed * (len(plan) - completed) / (completed - start)
        print(
            f"{stage} {completed}/{len(plan)} {scene.name} blocks={blocks} "
            f"loss={loss:.6f} mse={mse:.6f} lr={rate:.3g} norm={norm:.4g} "
            f"elapsed={elapsed:.1f}s eta={eta:.0f}s",
            flush=True,
        )
    _atomic_save({k: v.cpu() for k, v in ema.state_dict().items()}, exported)
    print(f"{stage}: wrote {exported}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="New directory, separate from the included weights")
    parser.add_argument("--stage", choices=("all", "G", "L", "H"), default="all")
    parser.add_argument("--epochs", type=int, help="Override duration for one stage only")
    parser.add_argument("--chunk", type=int, default=65536, help="Replay chunk in Gaussians")
    parser.add_argument("--save-every", type=int, default=20, help="Resume interval in updates")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate scene lists and poses only")
    args = parser.parse_args()
    if args.epochs is not None and (args.epochs < 1 or args.stage == "all"):
        parser.error("--epochs requires one stage and a positive integer")
    if min(args.chunk, args.save_every) < 1:
        parser.error("--chunk and --save-every must be positive")
    if not args.check and args.out is None:
        parser.error("Specify --out or use --check")
    scenes = read_manifest(args.manifest)
    if args.check:
        from convertgs.cameras import load_cameras

        for i, scene in enumerate(scenes, 1):
            allowed = list(scene.feedback + scene.queries)
            roles = {"train": allowed, "test": list(scene.held_out)}
            load_cameras(scene.root, split=roles)
            print(
                f"{i}/{len(scenes)} {scene.name}: {len(scene.feedback)} feedback, "
                f"{len(scene.queries)} query, {len(scene.held_out)} excluded"
            )
        return

    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in ("G", "L", "H") if args.stage == "all" else (args.stage,):
        _train_stage(stage, args, scenes)


if __name__ == "__main__":
    main()
