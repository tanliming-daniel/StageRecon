"""Clip held actors outside observed spans and protect observed heads from set geometry."""

import numpy as np
from crop_geometry import projected_head
from fit_furniture_depth import make_caster, apply_gain


def solve(scene, cameras, actors, shots, audit, association):
    matrix = cameras["scene_frame"].get("world_to_blender")
    cams = cameras["frames"]
    visible = [set() for _ in cams]
    tracks = {t["track_id"]: t["frames"] for t in actors["tracks"]}
    raw = {t["track_id"]: {r["frame_index"] for r in t["frames"]} for t in association["tracks"]}
    report = []
    start = 0
    for shot in shots:
        end = start + shot["hi"] - shot["lo"] + 1
        for link in audit:
            if link["shot"] != shot["key"]:
                continue
            tid = link["sequence_id"]
            seen = sorted(i for i in raw[link["sam_id"]] if start <= i < end)
            if not seen:
                raise ValueError("No evidence in shot")
            # Fill internal detection dropouts only. No pre-entry ghosts or
            # cross-cut holds projected into the next camera.
            frames = tracks[tid]
            for i in range(seen[0], seen[-1] + 1):
                visible[i].add(tid)
            if matrix is None:
                continue
            ratios = []
            obstacles = set()
            for j in np.linspace(0, len(seen) - 1, min(12, len(seen)), dtype=int):
                i = seen[j]
                f, cam = frames[i], cams[i]
                target = projected_head(f, cam)
                if not target:
                    continue
                x, y, r, h = target
                if not (
                    0 <= x < cameras["resolution"]["width"]
                    and 0 <= y < cameras["resolution"]["height"]
                ):
                    continue
                ray = make_caster(scene, np.asarray(matrix), cam)
                z = (
                    np.asarray(cam["world_to_camera_rotation"]) @ f["head_anchor_world"]
                    + cam["world_to_camera_translation"]
                )[2]
                hits = [
                    ray(x + dx * r, y + dy * h)
                    for dx, dy in ((0, 0), (-0.45, 0), (0.45, 0), (0, 0.45), (0, -0.45))
                ]
                front = [v for v in hits if v and 0.01 < v[1] < z - 0.7 * f["render_head_radius"]]
                if len(front) < 3:
                    continue
                obstacles.update(v[0].name for v in front)
                ratios.append(0.97 * min(v[1] for v in front) / max(z, 0.01))
            if len(ratios) >= 2:
                gain = float(np.clip(np.min(ratios), 0.015, 1.0))
                for i in range(start, end):
                    f = frames[i]
                    apply_gain(f, cams[i], gain)
                    f["render_height"] *= gain
                    if "render_lower_extent" in f:
                        f["render_lower_extent"] *= gain
                report.append(
                    dict(shot=shot["key"], track=tid, gain=gain, objects=sorted(obstacles))
                )
        start = end
    return visible, report
