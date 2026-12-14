import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/multishot"))
import season_contract as sc


class SeasonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(format="eligible", manifest="eligible.json", clips="clips")
        self.entries = {}
        for ep, start in [("S09E17", 1), ("S09E17", 3), ("S09E17", 7), ("S11E02", 9)]:
            key = f"{ep}/x_f{start}-f{start+1}.mp4"
            video = self.root / "clips" / key
            video.parent.mkdir(parents=True, exist_ok=True)
            video.touch()
            self.entries[key] = "."
        for name in sc.FILES + ("render_job.json",):
            (self.root / name).write_text("{}")
        self.write("eligible.json", self.entries)
        self.shots = sc.plan(self.cfg, self.root)["groups"][0]
        self.sam = dict(
            emitted_frame_count=4,
            tracks=[dict(track_id=1, frames=[dict(frame_index=i) for i in [0, 3]])],
        )

    def write(self, name, obj):
        (self.root / name).write_text(json.dumps(obj))

    def test_group_boundaries(self):
        result = sc.plan(self.cfg, self.root)
        self.assertEqual((len(result["groups"]), len(result["singletons"])), (1, 2))
        self.assertEqual(self.shots[0]["ep"], "S09E17")

    def test_batch_and_eligible_equivalent(self):
        self.write(
            "batch.json",
            dict(
                clips={k: dict(status="completed", output_dir=v) for k, v in self.entries.items()}
            ),
        )
        self.assertEqual(
            sc.plan(dict(self.cfg, format="batch", manifest="batch.json"), self.root),
            sc.plan(self.cfg, self.root),
        )

    def test_missing_input(self):
        (self.root / "actor_tracks.json").unlink()
        with self.assertRaises(ValueError):
            sc.plan(self.cfg, self.root)

    def test_reject_partial(self):
        for data in [
            dict(self.sam, emitted_frame_count=2),
            dict(self.sam, tracks=[]),
            dict(self.sam, tracks=self.sam["tracks"] * 2),
        ]:
            with self.assertRaises(ValueError):
                sc.check_sam(data, self.shots)

    def test_missing_second_shot(self):
        self.sam["tracks"][0]["frames"].pop()
        with self.assertRaises(ValueError):
            sc.check_sam(self.sam, self.shots)

    def prepare_proof(self):
        scene = self.root / "scene.blend"
        scene.write_bytes(b"room")
        self.write("timeline.json", dict(frames=4))
        self.write("association_input.json", self.sam)
        self.write(
            "camera_track.json",
            dict(frames=[{}] * 4, scene_frame=dict(source_blend_sha256=sc.digest(scene))),
        )
        self.write("actor_tracks.json", dict(tracks=[dict(track_id=1, frames=[{}] * 4)]))
        self.write(
            "identity.json", [dict(shot=x["key"], sequence_id=1, sam_id=1) for x in self.shots]
        )
        self.write("shots.json", self.shots)
        with self.assertRaises(FileNotFoundError):
            sc.verify(self.root, scene)
        self.write(
            "tracking.json",
            dict(
                method="sam3-full-sequence-v1",
                scene=sc.digest(scene),
                files={f: sc.digest(self.root / f) for f in sc.FILES},
            ),
        )
        sc.verify(self.root, scene)

    def test_proof(self):
        self.prepare_proof()
        scene = self.root / "scene.blend"
        scene.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            sc.verify(self.root, scene)
        scene.write_bytes(b"room")
        self.write("identity.json", dict(stale=True))
        with self.assertRaises(ValueError):
            sc.verify(self.root, scene)

    def test_same_contract_across_shows(self):
        folder = Path(__file__).resolve().parents[1] / "tools/multishot/configs"
        configs = [sc.read(folder / (k + ".json")) for k in ["seinfeld", "himym", "elr", "frasier"]]
        self.assertEqual(len({c["output"] for c in configs}), 4)
        for cfg in configs:
            self.assertFalse({"skip_sam", "entrypoint", "script"} & cfg.keys())
            self.assertTrue({"manifest", "clips", "output", "scene", "format"} <= cfg.keys())

    def test_reject_untracked_identity(self):
        self.prepare_proof()
        self.write(
            "identity.json", [dict(shot=x["key"], sequence_id=1, sam_id=99) for x in self.shots]
        )
        receipt = sc.read(self.root / "tracking.json")
        receipt["files"]["identity.json"] = sc.digest(self.root / "identity.json")
        self.write("tracking.json", receipt)
        with self.assertRaisesRegex(ValueError, "no SAM3 evidence"):
            sc.verify(self.root, self.root / "scene.blend")
