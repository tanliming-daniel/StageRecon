import unittest
import sys
from pathlib import Path
from copy import deepcopy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/multishot'))
from reviewed_view import apply_views
from crop_geometry import projected_head


class StaticViewTests(unittest.TestCase):
    def setUp(self):
        cam = dict(world_to_camera_rotation=np.diag([1, -1, -1]).tolist(),
                   camera_center=[0, 0, 10], world_to_camera_translation=[0, 0, 10],
                   intrinsics=[[1700, 0, 640], [0, 1700, 360], [0, 0, 1]])
        self.cameras = dict(scene_frame=dict(world_to_blender=np.eye(4).tolist()),
                            frames=[deepcopy(cam) for _ in range(3)])
        self.frame = dict(proxy_up_world=[0, 0, 1], head_anchor_world=[.1, .05, 8],
                          head_rotation_world=np.eye(3).tolist(), render_head_radius=.105)
        self.shots = [dict(key=str(i), lo=20+i, hi=20+i) for i in range(3)]
        self.view = dict(cut=1, shot="1", eye=[0, 0, 1.5], target=[2, 0, 1.1])
        self.review = dict(camera_sha256="a"*64, reviewer="operator", reason="Camera points at floor",
                           views=[self.view])
        self.actors = dict(render_views=self.review,
                           tracks=[dict(frames=[deepcopy(self.frame) for _ in range(3)])])

    def test_keep_projection_body_up_and_other_shots(self):
        before = deepcopy(self.cameras["frames"])
        apply_views(self.actors, self.cameras, self.shots, "a"*64)
        frames = self.actors["tracks"][0]["frames"]
        after = self.cameras["frames"]
        for i in (0, 2):
            self.assertEqual(before[i], after[i])
            self.assertEqual(frames[i], self.frame)
        self.assertEqual(frames[1]["proxy_up_world"], self.frame["proxy_up_world"])
        self.assertEqual(after[1]["camera_center"], self.view["eye"])
        np.testing.assert_allclose(projected_head(self.frame, before[1]),
                                   projected_head(frames[1], after[1]), atol=1e-5)

    def test_wrong_view_or_non_outlier_fails_closed(self):
        for change in (dict(cut=2), dict(shot="stale"), dict(target=[0, 0, 1.5]),
                       dict(eye=[0, np.nan, 2])):
            self.review["views"] = [dict(self.view, **change)]
            with self.assertRaises(ValueError):
                apply_views(self.actors, self.cameras, self.shots, "a"*64)
        self.review["views"] = [self.view]
        with self.assertRaises(ValueError):
            apply_views(self.actors, self.cameras, self.shots, "b"*64)
        self.cameras["frames"][1]["world_to_camera_rotation"] = [[1,0,0],[0,0,-1],[0,1,0]]
        with self.assertRaises(ValueError):
            apply_views(self.actors, self.cameras, self.shots, "a"*64)
