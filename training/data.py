"""Explicit, disjoint camera roles. One training example is one complete scene."""

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scene:
    name: str
    root: Path
    ply: Path
    feedback: tuple[str, ...]
    queries: tuple[str, ...]
    held_out: tuple[str, ...]
    query_count: int

    def targets(self, epoch: int) -> list[str]:
        """Rotate the supervision subset without reassigning camera roles."""
        pool = list(self.queries)
        random.Random(39891).shuffle(pool)
        start = (self.query_count * epoch) % len(pool)
        return (pool + pool)[start : start + self.query_count]


def _names(values, role):
    if not isinstance(values, list):
        raise TypeError(f"{role} must be a list")
    for name in values:
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError(f"Invalid {role} image name: {name!r}")
        if ".." in Path(name).parts or str(Path(name)) != name:
            raise ValueError(f"Expected a normalized, relative image path: {name!r}")
    return tuple(values)


def read_manifest(path: Path) -> list[Scene]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON array of training scenes")
    scenes = []
    seen_names, seen_roots, seen_models = set(), set(), set()
    for entry in entries:
        name = entry["id"]
        root, ply, split = (
            (path.parent / entry[key]).resolve(strict=True) for key in ("scene", "ply", "split")
        )
        if not root.is_dir() or not ply.is_file():
            raise ValueError(f"Expected scene directory and WSR file for {name}")
        if not isinstance(name, str) or not name.strip() or name in seen_names:
            raise ValueError(f"Invalid or duplicate scene id: {name!r}")
        if root in seen_roots or ply in seen_models:
            raise ValueError(f"Repeated scene directory or PLY at {name}")
        seen_names.add(name)
        seen_roots.add(root)
        seen_models.add(ply)
        roles = json.loads(split.read_text(encoding="utf-8"))
        feedback, query, test = (_names(roles[key], key) for key in ("train", "query", "test"))
        names = feedback + query + test
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate image in or across roles for {name}")
        if not 1 <= len(feedback) <= 512:
            raise ValueError(f"{name}: select 1 to 512 feedback photographs")
        count = entry.get("query_count", 4)
        if type(count) is not int or not 1 <= count <= len(query):
            raise ValueError(f"{name}: choose query_count between 1 and {len(query)}")
        scenes.append(Scene(name, root, ply, feedback, query, test, count))
    return scenes


def cameras_for(scene: Scene, epoch: int):
    from convertgs.cameras import load_cameras

    selected = scene.targets(epoch)
    names = [*scene.feedback, *selected]
    # Telling the loader about unused labels prevents aliasing across camera ids.
    excluded = list(scene.held_out) + [q for q in scene.queries if q not in selected]
    cameras = load_cameras(scene.root, split={"train": names, "test": excluded})
    bank = {c["name"]: c for c in cameras}
    if set(names) != set(bank) or len(cameras) != len(names):
        raise ValueError(f"{scene.name}: loader changed the requested camera roles")
    paths = [Path(c["image_path"]).resolve(strict=True) for c in cameras]
    if len(set(paths)) != len(paths):
        raise ValueError(f"{scene.name}: repeated resolved image paths")
    return [bank[n] for n in scene.feedback], [bank[n] for n in selected]


def load_batch(scene: Scene, epoch: int):
    """The query pictures are consumed exclusively by the rendering loss."""
    from convertgs.io import load_image, load_wsr_ply

    cs, q = cameras_for(scene, epoch)
    g = load_wsr_ply(scene.ply, device="cuda")
    images = [load_image(c).half().contiguous().cuda() for c in cs]
    targets = [load_image(c).half().contiguous() for c in q]
    return g, cs, images, q, targets
