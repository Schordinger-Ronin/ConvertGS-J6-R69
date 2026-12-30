"""CPU-only tests of scene roles and the learning schedule."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .data import cameras_for, read_manifest
from .schedule import RECIPES, schedule


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "j6.ply").touch()  # These tests intentionally never read a PLY.
        self.manifest = root / "train.json"
        self.entry = {
            "id": "tiny",
            "scene": ".",
            "ply": "j6.ply",
            "split": "split.json",
            "query_count": 1,
        }
        self.manifest.write_text(json.dumps([self.entry]))
        self.split = root / "split.json"
        self.roles = {"train": ["a.png"], "query": ["b.png", "c.png"], "test": ["held.png"]}
        self.split.write_text(json.dumps(self.roles))

    def test_load_only_selected_images(self):
        (scene,) = read_manifest(self.manifest)
        root = scene.root
        poses = root / "sparse" / "0"
        poses.mkdir(parents=True)
        (poses / "cameras.txt").write_text("1 PINHOLE 4 4 3 3 2 2\n")
        (poses / "images.txt").write_text(
            "".join(
                f"{i} 1 0 0 0 0 0 0 1 {n}\n\n"
                for i, n in enumerate(["a.png", "b.png", "c.png", "held.png"], 1)
            )
        )
        images = root / "images"
        images.mkdir()
        # No image exists for held.png, or for the inactive query.
        for name in ["a.png", *scene.targets(0)]:
            Image.new("RGB", (4, 4)).save(images / name)
        feedback, query = cameras_for(scene, 0)
        self.assertEqual([c["name"] for c in feedback], ["a.png"])
        self.assertEqual([c["name"] for c in query], scene.targets(0))
        self.assertNotEqual(scene.targets(0), scene.targets(1))

    def test_overlapping_roles(self):
        for role in ("train", "query", "test"):
            self.split.write_text(json.dumps({**self.roles, role: [*self.roles[role], "a.png"]}))
            with self.assertRaisesRegex(ValueError, "Duplicate image"):
                read_manifest(self.manifest)

    def test_repeat_scene(self):
        self.manifest.write_text(json.dumps([self.entry, {**self.entry, "id": "copy"}]))
        with self.assertRaisesRegex(ValueError, "Repeated scene"):
            read_manifest(self.manifest)

    def test_schedule(self):
        for stage, recipe in RECIPES.items():
            plan = list(schedule(stage, 1122, recipe.epochs))
            self.assertEqual(len(plan), 1122 * recipe.epochs)
            for i in range(0, len(plan), 1122):
                self.assertEqual(sorted(t[0] for t in plan[i : i + 1122]), list(range(1122)))
            if stage == "H":
                self.assertEqual(sum(t[2] for t in plan), 2856)
                self.assertEqual({t[1] for t in plan}, {2})


if __name__ == "__main__":
    unittest.main()
