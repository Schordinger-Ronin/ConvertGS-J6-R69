"""Small, dataset-independent checks. No file from a real scene is needed."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

from convertgs import io as model_io
from convertgs.cameras import load_cameras
from main import main, _plan


def source(path, count=29, degree=1):
    fields = [
        *model_io.XYZ, *model_io.DC, *model_io.REST[:3 * ((degree + 1)**2 - 1)],
        "opacity", *model_io.SCALE, *model_io.ROT,
    ]
    # Reverse the order to ensure the loader reads property names.
    v = np.zeros(count, dtype=[(k, "<f4") for k in reversed(fields)])
    v["rot_0"] = 1
    v["z"] = 3
    for k in fields:
        if k.startswith("f_rest_"):
            v[k] = int(k[7:]) + 1
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(path))


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.p = self.root / "input.ply"

    def test_ply_layouts(self):
        for degree in range(4):
            source(self.p, degree=degree)
            x = model_io.load_ply(self.p)
            rest = x["features_rest"]
            self.assertEqual(rest.shape, (29, 15, 3))
            n = (degree + 1)**2 - 1
            self.assertEqual(rest[:, n:].count_nonzero(), 0)
            if n:
                self.assertEqual(rest[0, 0].tolist(), [1, n+1, 2*n+1])
            y = model_io.initialize(x, 18.0)
            dst = self.root / f"wsr{degree}.ply"
            model_io.save_wsr_ply(dst, y)
            z = model_io.load_wsr_ply(dst)
            self.assertTrue(all(torch.equal(y[k], z[k]) for k in y))
            table = PlyData.read(str(dst))["vertex"].data
            self.assertEqual(list(table.dtype.names), model_io.FIELDS)
            self.assertEqual(table["info"][1], 18.0)
            self.assertAlmostEqual(table["info"][0], .02)
            self.assertTrue((table["info"][2:] == 0).all())
            with self.assertRaises(FileExistsError):
                model_io.save_wsr_ply(dst, y)

    def test_command(self):
        source(self.p)
        dest = self.root / "init.ply"
        args = ["--stage", "init", "--input", str(self.p), "--output", str(dest), "--sigma", "5"]
        with redirect_stdout(io.StringIO()):
            rec = main(args)
        self.assertEqual(rec["output_gaussians"], 29)
        with self.assertRaises(SystemExit):
            main(args)
        self.assertEqual(_plan("auto", False), ["j6", "r69"])
        self.assertEqual(_plan("auto", True), ["r69"])
        with self.assertRaises(ValueError):
            _plan("j6", True)

    def test_xyz_only_rejected(self):
        self.p.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                          "property float y\nproperty float z\nend_header\n0 0 0\n")
        with self.assertRaisesRegex(ValueError, "missing"):
            model_io.load_ply(self.p)

    def test_split_and_camera_loading(self):
        # Deliberately never create the test or query photos.
        directory = self.root / "sparse/0"
        directory.mkdir(parents=True)
        images = self.root / "images"
        images.mkdir()
        Image.new("RGBA", (24, 16), (255, 0, 0, 0)).save(images / "b.png")
        (directory / "cameras.txt").write_text("5 PINHOLE 24 16 18 16 12 8\n")
        names = ["c.png", "a.png", "b.png"]
        (directory / "images.txt").write_text("".join(
            f"{i} 1 0 0 0 0 0 1 5 {name}\n\n" for i, name in enumerate(names)))
        split = dict(train=["b.png"], query=["c.png"], test=["a.png"])
        (self.root / "split.json").write_text(json.dumps(split))
        cam, = load_cameras(self.root, max_width=12)
        self.assertEqual(cam["name"], "b.png")
        np.testing.assert_allclose(cam["intrinsics"], [[9, 0, 6], [0, 8, 4], [0, 0, 1]])
        np.testing.assert_allclose(cam["center"], [0, 0, -1])
        self.assertEqual(model_io.load_image(cam).count_nonzero(), 0)
        (directory / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 5, 1, 24, 16, 18, 16, 12, 8))
        with (directory / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(names)))
            for i, name in enumerate(names):
                f.write(struct.pack("<i7di", i, 1, 0, 0, 0, 0, 0, 1, 5))
                f.write(name.encode() + b"\0" + struct.pack("<Q", 0))
        other, = load_cameras(self.root, split, max_width=12)
        np.testing.assert_array_equal(other["c2w"], cam["c2w"])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load_cameras(self.root, dict(train=["b.png"], test=["b.png"]))

    def test_released_weights(self):
        weights = Path(__file__).resolve().parents[1] / "weights"
        checks = (weights / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(checks), 3)
        for line in checks:
            digest, name = line.split()
            path = weights / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(all(torch.is_tensor(v) for v in state.values()))


if __name__ == "__main__":
    unittest.main()
