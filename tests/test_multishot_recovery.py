import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/multishot"))
from association import match
from relink import assign
from shot_recovery import supplement

BOX = [1, 2, 99, 110]


def data(n, box=BOX):
    return {i: dict(frame_index=i, bbox_xyxy=box) for i in range(n)}


class CutawayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from importlib.util import module_from_spec, spec_from_file_location
        from types import SimpleNamespace
        from unittest.mock import patch

        path = Path(__file__).resolve().parents[1] / "tools/multishot/visibility.py"
        spec = spec_from_file_location("test_visibility", path)
        cls.visibility = module_from_spec(spec)
        stub = SimpleNamespace(make_caster=None, apply_gain=None)
        with patch.dict(sys.modules, {"fit_furniture_depth": stub}):
            spec.loader.exec_module(cls.visibility)

    def test_lower_edge_occlusion(self):
        from types import SimpleNamespace
        hit = SimpleNamespace(name="shelf"), 4
        side = (9, 0)
        chin = (0, 17)
        def probe(hits):
            return self.visibility.head_blockers(lambda x, y: hits.get((x, y)),
                                                  (0, 0, 20, 20), 6, 0.1)
        self.assertEqual(probe({side: hit, chin: hit}), [hit, hit])
        self.assertFalse(probe({side: hit, chin: (SimpleNamespace(name="other"), 4)}))
        self.assertFalse(probe({side: hit, chin: (hit[0], 7)}))
        self.assertFalse(probe({chin: hit}))
        self.assertEqual(len(probe({(0, 0): hit, side: hit, (-9, 0): hit})), 3)

    def test_stable_cutaways_obey_shot_edges(self):
        cuts = {0: [], 10: ["trim"], 16: [], 20: []}
        imports = {"door": [10], "wall": [11, 15], "bookcase": [20]}
        v = self.visibility
        merged = v.stable_cutaways(cuts, imports, 25)
        self.assertEqual(merged, {0: ["door"], 10: ["trim", "wall"], 16: ["bookcase"], 20: []})
        for name, keys in v.cutaway_keys(merged, imports, 25).items():
            state = None
            for i in range(25):
                state = dict(keys).get(i + 1, state)
                self.assertEqual(state, name in merged[max(k for k in cuts if k <= i)])

    def test_mask_transitions_do_not_reopen_wall_during_shot(self):
        keys = self.visibility.cutaway_keys({0: ["wall"], 4: [], 7: ["wall"]},
                                             {"wall": [1, 2, 6], "door": [3]}, 9)
        self.assertEqual(keys, {"wall": [(1, True), (3, True), (5, False),
                                         (6, True), (7, False), (8, True)]})
        self.assertEqual(self.visibility.cutaway_keys({}, {"wall": [1]}, 3), {})

    def test_pan_and_observed_head_depth(self):
        from types import SimpleNamespace
        import numpy as np

        v = self.visibility
        obj = SimpleNamespace(name="wall", animation_data=None)
        cams = dict(resolution=dict(width=160, height=90), scene_frame=dict(units_per_meter=1),
                    frames=[dict(i=i, world_to_camera_rotation=np.eye(3),
                                 world_to_camera_translation=np.zeros(3)) for i in range(5)])
        depths = [10, 10, .6, 10, 10]
        v.make_caster = lambda scene, matrix, cam: lambda x, y: (obj, depths[cam["i"]])
        v.projected_head = lambda f, cam: (70, 55, 10)
        def blockers(targets):
            return v.camera_blockers(cams, 0, 5, np.eye(4), None, targets)
        self.assertEqual(blockers([]), {"wall"})
        depths[:] = [2] * 5
        self.assertFalse(blockers([]))
        person = dict(head_anchor_world=[0, 0, 4])
        self.assertEqual(blockers([[person] * 5]), {"wall"})
        self.assertFalse(blockers([[dict(person, observation_status="hold")] * 5]))
        obj.animation_data = True
        self.assertFalse(blockers([[person] * 5]))


class RecoveryTests(unittest.TestCase):
    def test_reviewed_lower_crop_needs_two_consistent_tracks(self):
        from presence import clipped_support
        raw = {i: [460, 655, 640, 719] for i in range(50)}
        heads = dict(tracks=[dict(track_id=2, frames=list(data(50, raw[0]).values()))])
        fix = dict(clipped_head=2, head_keys=[[0, 550, 745, 90], [19, 560, 735, 90],
                                              [49, 551, 745, 91]])
        check = lambda f: clipped_support(f, sorted(raw), raw, heads, 720)
        self.assertEqual(check(fix), 50)
        for bad in [dict(fix, clipped_head=3), dict(fix, head_keys=[]),
                    dict(fix, head_keys=[[0, 200, 745, 90]]),
                    dict(fix, head_keys=[[0, 550, 686, 120]])]:
            with self.assertRaises(ValueError):
                check(bad)
        for box in [[461, 655, 639, 710], [505, 640, 692, 719], [400, 430, 640, 719]]:
            heads["tracks"][0]["frames"] = list(data(50, box).values())
            with self.assertRaises(ValueError):
                check(fix)

    def test_edge_detection_requires_confirmed_component(self):
        from shot_recovery import local_box
        full = [0, 306, 758, 719]
        component = [0, 306, 171, 719]
        row = dict(frame_index=279, bbox_xyxy=full, mask_component_bbox_xyxy=component,
                   touches_image_boundary=True, localization_bbox_xyxy=component)
        local = [dict(track_id=1, frames=[row])]
        result = match(local, {2: {279: dict(bbox_xyxy=component)}}, 0, 280)
        self.assertEqual(result[1]["status"], "match")
        self.assertEqual(local_box(dict(row, touches_image_boundary=False)), full)
        self.assertEqual(local_box(dict(row, localization_bbox_xyxy=full)), full)
        outside = [0, 300, 171, 719]
        self.assertEqual(local_box(dict(row, mask_component_bbox_xyxy=outside,
                                        localization_bbox_xyxy=outside)), full)

    def test_position_review_bound_to_actor_and_observed_frames(self):
        from relink import correct_positions
        from season_contract import digest
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            f = p / "association_input.json"
            f.write_text(json.dumps({"tracks": [{"track_id": 3, "frames": list(data(3).values())}]}))
            shot = dict(lo=20, hi=22, key="shot")
            audit = [dict(shot="shot", sam_id=3, sequence_id=2)]
            review = dict(association_sha256=digest(f), links=[[0, 2, 3]], shots=["shot"],
                          sheet_sha256="a"*64, reviewer="test", reason="Checked camera and positions")
            fix = dict(cut=0, actor=2, keys=[[0, 30, 40, 6], [2, 70, 40, 6]])
            decision = dict(visual_review=review, positions=[fix])
            frame = dict(head_anchor_world=[0, 0, 3], render_radius=.2,
                         render_head_radius=.1, proxy_up_world=[0, -1, 0])
            actors = dict(tracks=[dict(track_id=2, frames=[frame.copy() for _ in range(3)])])
            cam = dict(world_to_camera_rotation=[[1,0,0],[0,1,0],[0,0,1]],
                       world_to_camera_translation=[0,0,0], intrinsics=[[120,0,50],[0,120,40],[0,0,1]])
            cams = dict(resolution=dict(width=100, height=80), frames=[cam]*3)
            args = (actors, [shot], audit, decision, cams, p)
            correct_positions(*args)
            from crop_geometry import projected_head
            point = projected_head(actors["tracks"][0]["frames"][1], cam)
            self.assertAlmostEqual(point[0], 50)
            self.assertAlmostEqual(point[1], 40)
            for field, val in [("actor", 1), ("cut", 1), ("keys", [[0, 1, 4, 6], [3, 4, 4, 6]])]:
                decision["positions"] = [dict(fix, **{field: val})]
                with self.assertRaises(ValueError):
                    correct_positions(*args)
            decision["positions"] = [fix]
            review["association_sha256"] = "f"*64
            with self.assertRaises(ValueError):
                correct_positions(*args)

    def test_only_fully_hidden_proxies_are_ignored(self):
        from shot_recovery import eligible_actor
        hidden = dict(render_absent=True, bbox_xyxy=BOX)
        self.assertFalse(eligible_actor(dict(frames=[hidden, hidden])))
        self.assertTrue(eligible_actor(dict(frames=[hidden, {}])))
        self.assertTrue(eligible_actor(dict(frames=[])))
        self.assertFalse(eligible_actor(dict(frames=[{}], proxy_quality={"eligible": False})))

    def test_short_perfect_overlap_loses(self):
        locals_ = [dict(track_id=1, frames=list(data(100).values()))]
        choice = match(locals_, {2: data(1), 3: data(100, [1, 2, 98, 110])}, 0, 100)[1]
        self.assertEqual(choice["raw"], 3)
        self.assertEqual(choice["status"], "match")

    def test_true_tie_requires_review(self):
        local = [dict(track_id=1, frames=list(data(10).values()))]
        sam = {2: data(10, [1, 2, 90, 110]), 3: data(10, [10, 2, 99, 110])}
        self.assertEqual(match(local, sam, 0, 10)[1]["status"], "ambiguous")
        self.assertEqual(match(local, {2: data(10), 3: data(10)}, 0, 10)[1]["status"], "duplicate")
        self.assertEqual(match(local, {}, 0, 10)[1]["status"], "unmatched")

    def test_return_actor_keeps_pose_and_no_overlap(self):
        shots = [dict(key=str(i), lo=10 + i, hi=10 + i) for i in range(3)]
        audit = [dict(shot=str(i), sequence_id=0, sam_id=0) for i in range(3)]
        actors = dict(tracks=[dict(track_id=0, frames=list(data(3).values()))])
        decision = dict(ids=[0, 1, 0], shots=["0", "1", "2"], links=[[i, 0, 0] for i in range(3)])
        assign(actors, shots, audit, decision)
        self.assertEqual([x["sequence_id"] for x in audit], [0, 1, 0])
        self.assertEqual(actors["tracks"][0]["frames"][1]["observation_status"], "hold")
        self.assertEqual(actors["tracks"][1]["frames"][1]["frame_index"], 1)
        with self.assertRaises(ValueError):
            assign(actors, shots, audit, decision)

    def test_reprompt_keeps_original_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "frames").mkdir()
            for i in range(6):
                (p / "frames" / f"{i:06d}.jpg").touch()
            (p / "actor_tracks.json").write_text(
                json.dumps(dict(tracks=[dict(frames=list(data(3).values()))]))
            )
            shots = [dict(bundle=tmp, lo=0, hi=2), dict(bundle=tmp, lo=3, hi=5)]
            sam = dict(
                emitted_frame_count=6, tracks=[dict(track_id=2, frames=list(data(3).values()))]
            )

            def extract(frames, out):
                self.assertEqual(len(list(frames.glob("*.jpg"))), 3)
                return dict(
                    emitted_frame_count=3, tracks=[dict(track_id=2, frames=list(data(3).values()))]
                )

            supp = supplement(sam, shots, p, extract)
            self.assertEqual([d["assigned"] for d in supp], [3])
            self.assertEqual([r["frame_index"] for r in sam["tracks"][1]["frames"]], [3, 4, 5])
            sam["emitted_frame_count"] = 5
            with self.assertRaises(ValueError):
                supplement(sam, shots, p, extract)

    def test_explicit_review_cannot_reuse_a_different_cut(self):
        import season_contract as sc

        shots = [dict(key="a", lo=0, hi=2), dict(key="b", lo=3, hi=5)]
        audit = [dict(shot=s["key"], sequence_id=0, sam_id=2) for s in shots]
        links = sc.shot_links(shots, audit)
        report = dict(
            method=sc.CUT_VERSION,
            weights=sc.WEIGHTS_SHA,
            links=links,
            samples=[[0, 1, 2], [3, 4, 5]],
            scores=[[0, 1, 0.39]],
            issues=[["weak_continuity", 0, 1]],
        )
        evidence = {2: set(range(6))}
        with self.assertRaises(ValueError):
            sc.verify_cuts(report, shots, audit, evidence)
        report["visual_review"] = dict(
            links=links,
            shots=["a", "b"],
            observations=[1, 4],
            reviewer="test",
            reason="same person turning in a green jacket",
            sheet_sha256="b" * 64,
        )
        sc.verify_cuts(report, shots, audit, evidence)
        report["visual_review"]["observations"] = [1, 1]
        with self.assertRaises(ValueError):
            sc.verify_cuts(report, shots, audit, evidence)
        report["visual_review"]["observations"] = [1, 4]
        report.update(samples=[[], [3, 4, 5]], scores=[], issues=[["insufficient_evidence", 0]])
        with self.assertRaises(ValueError):
            sc.verify_cuts(report, shots, audit, evidence)

    def test_explicit_binding_requires_duplicate_evidence(self):
        from association import reviewed_matches

        local = [dict(track_id=1, frames=list(data(10).values()))]
        sam = {2: data(10, [1, 2, 90, 110]), 3: data(10, [10, 2, 99, 110])}
        review = dict(choices=[dict(cut=0, local=1, raw=3, frame=5, reason="plaid shirt at right edge")],
                      sheet_sha256="a"*64, reviewer="test")
        d = match(local, sam, 0, 10)
        reviewed_matches(d, review, 0, local, sam, 0, 10)
        self.assertEqual(d[1]["raw"], 3)
        self.assertEqual(d[1]["prior"]["status"], "ambiguous")
        for frame in [10, -1]:
            review["choices"][0]["frame"] = frame
            with self.assertRaises(ValueError):
                reviewed_matches(match(local, sam, 0, 10), review, 0, local, sam, 0, 10)

    def test_excluding_a_prop_requires_an_observation_and_a_surviving_actor(self):
        shots = [dict(key="a",lo=0,hi=0),dict(key="b",lo=1,hi=1)]
        audit = [dict(shot=s,sequence_id=i,sam_id=i) for s,i in [("a",0),("a",1),("b",1)]]
        tracks = dict(tracks=[dict(track_id=1,frames=[{},{}])])
        decision = dict(shots=["a","b"],links=[[0,0,0],[0,1,1],[1,1,1]],ids=[None,1,1],
                        visual_review=dict(reviewer="test",sheet_sha256="a"*64))
        association = dict(tracks=[dict(track_id=0,frames=[dict(frame_index=0)])])
        with self.assertRaises(ValueError):
            assign(tracks, shots, audit, decision, association)
        decision["excluded"] = [dict(index=0,frame=1,reason="Santa ornament on table")]
        with self.assertRaises(ValueError):
            assign(tracks, shots, audit, decision, association)
        decision["excluded"][0]["frame"] = 0
        assign(tracks, shots, audit, decision, association)
        self.assertEqual(len(audit),2)
        self.assertEqual(len(tracks["tracks"]),1)

    def test_late_sam_entry_needs_explicit_review(self):
        local = [dict(track_id=1, frames=list(data(1).values()))]
        sam = {9: {i: r for i, r in data(20).items() if i > 0}}
        choice = match(local, sam, 0, 10)[1]
        self.assertEqual(choice["status"], "adjacent")
        self.assertEqual(choice["support"], 0)
        self.assertEqual(match(local, sam, 0, 1)[1]["status"], "unmatched")
        sam[9][3]["bbox_xyxy"] = [300, 200, 430, 600]
        self.assertEqual(match(local, sam, 0, 10)[1]["status"], "unmatched")

    def test_reviewed_entry_requires_bound_sam_and_body_evidence(self):
        from presence import restore
        from season_contract import digest

        shots = [dict(key="a",lo=0,hi=1),dict(key="b",lo=2,hi=16)]
        actors = dict(tracks=[],proxy_convention=dict(up_world=[0,-1,0],height_world=1.7))
        cams = [dict(world_to_camera_rotation=[[1,0,0],[0,1,0],[0,0,1]],
                     world_to_camera_translation=[0,0,0],
                     intrinsics=[[550,0,320],[0,550,200],[0,0,1]],frame_name=str(i))
                for i in range(17)]
        cameras = dict(frames=cams,scene_frame=dict(units_per_meter=1))
        pose = dict(track=5,uv=[[50,50]]*7,xyz=[[0,0,3]]*7,support=[-1]*5+[12,12])
        review = dict(shots=["a","b"],reviewer="test",sheet_sha256="e"*64,
                      reason="standing person at left",association_sha256="d"*64)
        decision = dict(visual_review=review,restore=[dict(cut=1,raw=5,actor=5,
                        head_keys=[[2,50,50,20],[6,52,49,20],[16,55,50,20]])],
                        facing=[dict(shot=1,actor=5)])
        audit = []
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = p/"association_input.json"
            a.write_text(json.dumps(dict(tracks=[dict(track_id=5,frames=list(data(17).values()))])))
            with self.assertRaises(ValueError):
                restore(actors,shots,audit,p,p,decision,cameras)
            review["association_sha256"] = digest(a)
            (p/"body.json").write_text(json.dumps(dict(rows=[])))
            with self.assertRaises(ValueError):
                restore(actors,shots,audit,p,p,decision,cameras)
            (p/"body.json").write_text(json.dumps(dict(rows=[dict(pose,frame=i) for i in [2,8,16]])))
            restore(actors,shots,audit,p,p,decision,cameras)
            self.assertEqual(len(actors["tracks"][0]["frames"]),17)
            self.assertEqual(audit[0]["sam_id"],5)
            self.assertEqual(audit[0]["shot"],"b")
            with self.assertRaises(ValueError):
                restore(actors,shots,audit,p,p,decision,cameras)
