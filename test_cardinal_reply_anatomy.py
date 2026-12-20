import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "artifacts/cardinal-world/connectomes/sources"
ATLAS = SOURCES.parent / "fafb-v783-human-multiscale-v2"


class ReplyAnatomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = json.loads(
            (ROOT / "cardinal_reply_anatomy.json").read_text(encoding="utf-8")
        )["groups"]

    def test_fly_boundaries_have_independent_regions_and_native_micron_scale(self):
        group = self.groups["fly"]
        points = np.array(group["points"])
        triangles = np.array(group["triangles"])
        self.assertEqual(len(set(group["names"])), 78)
        ids = points[:, 3].astype(int)
        self.assertEqual(set(ids), set(range(78)))
        self.assertTrue(np.all(ids[triangles] == ids[triangles[:, :1]]))
        region = group["names"].index("Left Antennal mechanosensory and motor center")
        with ZipFile(SOURCES / "JFRC2NP.surf.fw.zip") as archive:
            head, raw = archive.read("AMMC_L.ply").split(b"end_header\n", 1)
        count = int(
            next(
                line for line in head.splitlines() if line.startswith(b"element vertex")
            ).split()[-1]
        )
        anatomical = np.frombuffer(raw, "<f4", 3 * count).reshape(-1, 3) / 1000.0
        displayed = points[ids == region, :3]
        self.assertTrue(np.all(displayed >= anatomical.min(0) - 0.005))
        self.assertTrue(np.all(displayed <= anatomical.max(0) + 0.005))
        self.assertTrue(
            np.all(np.ptp(displayed, axis=0) > 0.80 * np.ptp(anatomical, axis=0))
        )

    def test_human_all_registered_centers_match_and_both_cortical_surfaces_span_depth(
        self,
    ):
        group = self.groups["human"]
        atlas = json.loads((ATLAS / "manifest.json").read_text())
        labels = atlas["human_labels"]
        hemispheres = {"L": "Left", "R": "Right", "M": "Midline"}
        self.assertEqual(
            group["names"],
            [hemispheres[side] + " " + name.replace("_", " ") for side, name in labels],
        )
        coords = np.fromfile(ATLAS / "coordinates.bin", dtype="<f4").reshape(-1, 3)[
            atlas["fly_cells"] :
        ]
        points = np.array(group["points"])
        displayed = {tuple(row) for row in points}
        for i, point in enumerate(coords.astype(float).round(2)):
            self.assertIn((*point, i), displayed)
        triangles = points[np.array(group["triangles"])]
        self.assertTrue((triangles[:, :, 3] == -1).all())
        self.assertTrue(
            (np.ptp(triangles[:, :, :3].reshape(-1, 3), axis=0) > 100).all()
        )

    def test_h01_samples_are_published_somas_in_the_correct_layers_and_physical_units(
        self,
    ):
        group = self.groups["h01"]
        with np.load(SOURCES / "h01-somas-c3" / "metadata.npz") as source:
            xyz = (source["positions"].astype(float) * [0.008, 0.008, 0.033]).round(2)
            idx = {name: i for i, name in enumerate(group["names"])}
            expected = {
                (*pt, idx.get(layer, -1)) for pt, layer in zip(xyz, source["layers"])
            }
        self.assertLessEqual({tuple(row) for row in group["points"]}, expected)
        self.assertEqual(
            set(idx),
            {
                "Layer 1",
                "Layer 2",
                "Layer 3",
                "Layer 4",
                "Layer 5",
                "Layer 6",
                "White matter",
            },
        )


if __name__ == "__main__":
    unittest.main()
