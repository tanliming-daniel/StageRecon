"""Restore shot-local observations with explicit, image-bound corrections."""
import re

import numpy as np

from season_contract import digest, read, require


def restore(actors, shots, audit, package, evidence, decision, cameras):
    if not decision.get("restore"):
        return
    from visible_actors import make_frame, recovered_rotations, has_face
    from crop_geometry import place_head

    review = decision["visual_review"]
    require(review["association_sha256"] == digest(package / "association_input.json")
            and review["shots"] == [s["key"] for s in shots]
            and re.fullmatch("[0-9a-f]{64}", review["sheet_sha256"])
            and review["reviewer"] and len(review["reason"].strip()) >= 12,
            "Unbound restoration")
    tracks = {t["track_id"]: t for t in actors["tracks"]}
    raw = {t["track_id"]: {f["frame_index"]: f["bbox_xyxy"] for f in t["frames"]}
           for t in read(package / "association_input.json")["tracks"]}
    body = read(evidence / "body.json")["rows"]
    cams = cameras["frames"]
    units = cameras["scene_frame"]["units_per_meter"]
    height = actors["proxy_convention"]["height_world"]
    up = np.asarray(actors["proxy_convention"]["up_world"])
    for fix in decision["restore"]:
        cut, src, tid = fix["cut"], fix["raw"], fix["actor"]
        require(0 <= cut < len(shots) and src in raw, "Unknown observation")
        shot = shots[cut]
        start = shot["lo"] - shots[0]["lo"]
        end = shot["hi"] - shots[0]["lo"]
        require(not any(r["shot"] == shot["key"] and
                        (r["sam_id"] == src or r["sequence_id"] == tid) for r in audit),
                "Cannot overwrite an existing observation")
        seen = sorted(i for i in raw[src] if start <= i <= end)
        require(len(seen) >= 12 and max(np.diff(seen)) <= 5, "Sparse SAM3 evidence")
        rows = {r["frame"]: r for r in body if r["track"] == src and r["frame"] in seen
                and "uv" in r and len(r.get("support", [])) >= 7
                and max(r["support"][5:7]) > 1 and np.isfinite(r["xyz"]).all()
                and min(np.asarray(r["xyz"])[:7, 2]) > 0}
        require(len(rows) >= 3 and max(rows)-min(rows) >= 9, "Insufficient body support")
        indices = range(seen[0], seen[-1]+1)
        rotations = recovered_rotations(rows, cams, indices)
        manual = fix.get("head_keys")
        if manual:
            # Reviewed head centre and radius, in source pixels on observed frames.
            require(len(manual) >= 3 and 0 <= manual[0][0] - seen[0] <= 2 and manual[-1][0] == seen[-1]
                    and all(a[0] < b[0] for a, b in zip(manual, manual[1:])), "Invalid head interval")
            keys = {}
            for i, x, y, radius in manual:
                require(i in seen and np.isfinite([x, y, radius]).all() and radius > 2,
                        "Unobserved head correction")
                l, t, r, b = raw[src][i]
                require(l-radius <= x <= r+radius and t-2*radius <= y <= b,
                        "Head correction outside the observed mask")
                keys[i] = [x, y, radius]
        else:
            keys = {}
            for i, row in rows.items():
                if not has_face(row):
                    continue
                uv = np.asarray(row["uv"])
                radius = 0.11 * cams[i]["intrinsics"][0][0] / np.median(np.asarray(row["xyz"])[:5, 2])
                keys[i] = [np.mean(uv[3:5, 0]), np.mean(uv[1:3, 1]), radius]
            require(len(keys) >= 3 and rotations, "Missing face evidence")
        if not rotations:
            require(manual and any(f["shot"] == cut and f["actor"] == tid
                                   for f in decision.get("facing", [])), "No reviewed orientation")
        times = sorted(keys)
        points = np.asarray([keys[i] for i in times])
        targets = np.array([np.interp(list(indices), times, col) for col in points.T]).T
        frames = {}
        for i, target in zip(indices, targets):
            size = 0.106 * units
            depth = size * cams[i]["intrinsics"][0][0] / target[2]
            item = make_frame(cams[i], i, target, depth, size, height, up, rotations.get(i, np.eye(3)))
            require(place_head(item, cams[i], target, size), "Invalid head projection")
            item["position_source"] = "reviewed_sam_body"
            frames[i] = item
        if tid not in tracks:
            track = dict(track_id=tid, first_frame=0, last_frame=len(cams)-1,
                         frame_count=len(cams), proxy_radius_world=0.18*units,
                         proxy_head_radius_world=0.106*units, frames=[{} for _ in cams])
            tracks[tid] = track
            actors["tracks"].append(track)
        for i in range(len(cams)):
            if not start <= i <= end and tracks[tid]["frames"][i]:
                continue
            frame = dict(frames[min(max(i, seen[0]), seen[-1])], frame_index=i,
                         frame_name=cams[i]["frame_name"])
            if i not in frames:
                frame.update(observation_status="hold", position_source="cross_shot_world_hold")
            tracks[tid]["frames"][i] = frame
        audit.append(dict(shot=shot["key"], local=None, sam_id=src, sequence_id=tid,
                          source="reviewed_sam_body", support=len(rows)))
