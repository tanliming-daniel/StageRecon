"""Clip held actors outside observed spans and protect observed heads from set geometry."""

import numpy as np
from crop_geometry import projected_head
from fit_furniture_depth import make_caster, apply_gain


def camera_blockers(cameras, start, end, matrix, scene, targets):
    """Find set surfaces directly in front of the lens, consistently across one shot."""
    from collections import Counter
    dims = cameras["resolution"]
    units = cameras["scene_frame"]["units_per_meter"]
    votes = Counter()
    severe = set()
    times = np.linspace(start, end-1, min(9, end-start), dtype=int)
    for i in times:
        ray = make_caster(scene, np.asarray(matrix), cameras["frames"][i])
        hits = Counter()
        blocked = set()
        cam = cameras["frames"][i]
        for frames in targets:
            f = frames[i]
            if f.get("observation_status") == "hold":
                continue
            head = projected_head(f, cam)
            if not head or not (0 <= head[0] < dims["width"] and 0 <= head[1] < dims["height"]):
                continue
            v = ray(*head[:2])
            z = (np.asarray(cam["world_to_camera_rotation"]) @ f["head_anchor_world"]
                 + cam["world_to_camera_translation"])[2]
            if v and 0 < v[1] < .8*z:
                blocked.add(v[0].name)
        for y in np.linspace(.07, .93, 5):
            for x in np.linspace(.05, .95, 9):
                hit = ray(x*dims["width"], y*dims["height"])
                if hit and not hit[0].animation_data and 0 < hit[1] and (hit[1] < 1.10*units or hit[0].name in blocked):
                    hits[hit[0].name] += 1
        # A pan can intersect a wall for only part of a shot. A near-full
        # obstruction is sufficient even if the majority of views are clear.
        if sum(hits.values()) >= 36:
            severe.update(name for name, count in hits.items() if count >= 4)
        if sum(hits.values()) >= 23:
            votes.update(name for name, count in hits.items() if count >= 3)
    return severe | {name for name, count in votes.items() if count*2 > len(times)}


def stable_cutaways(cuts, original, count):
    """Keep a near-lens wall hidden through its shot, never across a cut."""
    merged = {}
    starts = sorted(cuts)
    frames = {name: set(indices) for name, indices in original.items()}
    for start, end in zip(starts, starts[1:] + [count]):
        # Imported indices are one-based. A wall can intersect the near
        # plane between the nine geometry samples, even for a single frame.
        span = range(start + 1, end + 1)
        added = {name for name, indices in frames.items() if not indices.isdisjoint(span)}
        merged[start] = sorted(set(cuts[start]) | added)
    return merged


def cutaway_keys(cuts, original, count):
    """Combine zero-based shot masks and the importer's one-based animated masks."""
    keys = {}
    current = set()
    prior = {}
    names = set().union(*cuts.values())
    auto = {n: set(original.get(n, [])) for n in names}
    for i in range(count):
        if i in cuts:
            current = set(cuts[i])
        for n in names:
            before = i+1 in auto[n]
            value = before or n in current
            # Replace original transitions even where the merged mask stays on.
            if prior.get(n) != (before, value):
                keys.setdefault(n, []).append((i+1, value))
                prior[n] = (before, value)
    return keys


def head_blockers(ray, target, depth, radius):
    """Include a persistent obstacle crossing the lower edge and side of the face."""
    x, y, r, h = target
    threshold = depth - 0.7 * radius
    probes = ((0, 0), (-0.45, 0), (0.45, 0), (0, 0.45), (0, -0.45))
    hits = [ray(x + dx * r, y + dy * h) for dx, dy in probes]
    front = [v for v in hits if v and 0.01 < v[1] < threshold]
    if not front:
        return []
    lower = ray(x, y + 0.85 * h)
    if lower and 0.01 < lower[1] < threshold:
        # A side and chin hidden by the same surface are sufficient even
        # when the head centre remains visible. Ignore isolated edge hits.
        if any(v[0].name == lower[0].name for v in front):
            return front + [lower]
    return front if len(front) >= 3 else []


def solve(scene, cameras, actors, shots, audit, association, cutaways=None):
    matrix = cameras["scene_frame"].get("world_to_blender")
    cams = cameras["frames"]
    visible = [set() for _ in cams]
    tracks = {t["track_id"]: t["frames"] for t in actors["tracks"]}
    raw = {t["track_id"]: {r["frame_index"] for r in t["frames"]} for t in association["tracks"]}
    report = []
    start = 0
    for shot in shots:
        end = start + shot["hi"] - shot["lo"] + 1
        hidden = set()
        if matrix is not None and cutaways is not None:
            # Workbench respects hide_render per object. Resolve a wall plus
            # adjacent trim together and restore all of it at the next cut.
            targets = [tracks[r["sequence_id"]] for r in audit if r["shot"] == shot["key"]]
            for _ in range(3):
                names = camera_blockers(cameras, start, end, matrix, scene, targets) - hidden
                if not names:
                    break
                for name in names:
                    scene.objects[name].hide_render = True
                hidden.update(names)
            cutaways[start] = sorted(hidden)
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
                front = head_blockers(ray, target, z, f["render_head_radius"])
                if not front:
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
        for name in hidden:
            scene.objects[name].hide_render = False
        start = end
    return visible, report
