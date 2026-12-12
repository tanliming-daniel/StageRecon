"""Small, dataset-independent regression cases for the S10 renderer."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "tools" / "multishot"
SOURCE = ROOT / "taahm_v3"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage = load("taahm_install", SOURCE / "install.py")
sys.path.insert(0, str(ROOT))
try:
    stable = load("taahm_stable", SOURCE / "code" / "stable.py")
finally:
    sys.path.pop(0)


def view(start, raw, color):
    return dict(l=start, r=start + 10, old=raw, area=.2, world=np.zeros(3),
                desc=[50, color, 0, 0, 0, 0])


class TAAHMTest(unittest.TestCase):
    def test_missing_detections_and_mask_speckles(self):
        self.assertFalse(stable.valid([10, 20, 510, 620, 24, .99], 1280, 720))
        self.assertTrue(stable.valid([10, 20, 510, 620, 160000, .99], 1280, 720))
        self.assertEqual(list(stable.runs([0, 1, 6, 13, 14], 6)), [[0, 1, 6], [13, 14]])

    def test_reverse_shot_reused_id(self):
        views = [view(0, 0, 40), view(10, 0, -40), view(20, 2, -40)]
        groups = stable.assign(views, [])
        self.assertEqual(len(groups), 2)
        self.assertNotEqual(views[0]["id"], views[1]["id"])
        self.assertEqual(views[1]["id"], views[2]["id"])

    def test_same_shot_never_collapses_two_people(self):
        views = [view(0, 0, 30), view(10, 1, 30), view(10, 2, 30)]
        stable.assign(views, [])
        self.assertNotEqual(views[1]["id"], views[2]["id"])

    def test_overlapping_fragments_are_not_joined(self):
        views = [dict(l=0, rows={i: [0, 0, 90, 200] for i in ids})
                 for ids in ([1, 2, 3], [3, 4, 5])]
        self.assertEqual(len(stable.join_fragments(views, {}, [], 1280, 720, {})), 2)

    def test_smoothing_preserves_static_position(self):
        data = np.tile([130., 220., 35.], (8, 1))
        np.testing.assert_allclose(stable.smooth(data, 4), data)

    def test_install_is_complete_and_cannot_replace_live_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                stage.install(batch)
            (batch / "plan.json").write_text("{}")
            target = stage.install(batch)
            for name in ("actor_review", "stable", "fit_furniture_depth", "shot_presence"):
                self.assertTrue((target / "code" / (name + ".py")).is_file())
            with self.assertRaises(FileExistsError):
                stage.install(batch)


if __name__ == "__main__":
    unittest.main()
