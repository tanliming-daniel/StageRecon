"""Apply evidence-bound shot assignments to complete pose tracks before rendering."""

from collections import defaultdict
import math
import re
from season_contract import read, require, shot_links, digest


def frozen_tracks(src, package, group, inputs, scene):
    import shutil

    require(src.resolve() != package.resolve(), "Old output must remain immutable")
    meta = read(src / "tracking.json")
    require(
        meta["method"] in ("sam3-full-sequence-v1", "sam3-full-sequence-v2")
        and meta["inputs"] == inputs
        and meta["scene"] == scene
        and meta["sam_sha256"]
        and read(src / "shots.json") == group,
        "Different tracking inputs",
    )
    for name in (
        "identity.json",
        "actor_tracks.json",
        "association_input.json",
        "shots.json",
        "camera_track.json",
        "timeline.json",
    ):
        require(digest(src / name) == meta["files"][name], "Modified source " + name)
    require(
        read(src / "camera_track.json") == read(package / "camera_track.json"), "Different cameras"
    )
    for name in ("actor_tracks.json", "identity.json", "association_input.json"):
        shutil.copyfile(src / name, package / name)
        require(digest(package / name) == meta["files"][name], "Stale copy")
    return meta["sam_sha256"]


def assign(actors, shots, audit, decision, association=None):
    original = shot_links(shots, audit)
    require(
        decision["links"] == original and decision["shots"] == [s["key"] for s in shots],
        "Review belongs to a different tracking result",
    )
    ids = decision["ids"]
    require(len(ids) == len(audit), "Bad mapping")
    removed = {i for i, value in enumerate(ids) if value is None}
    exclusions = decision.get("excluded", [])
    require(len(removed) == len(exclusions) and {x["index"] for x in exclusions} == removed,
            "Missing or duplicate exclusions")
    if removed:
        # Only remove a visually confirmed false detection. Preserve its raw
        # evidence in association_input, and its decision in assignment.json.
        review = decision.get("visual_review", {})
        require(association and review.get("reviewer")
                and re.fullmatch("[0-9a-f]{64}", review.get("sheet_sha256", "")),
                "Missing exclusion evidence")
        observations = {t["track_id"]: {f["frame_index"] for f in t["frames"]}
                        for t in association["tracks"]}
        for x in exclusions:
            cut, _, raw = original[x["index"]]
            frame = x["frame"]
            require(type(frame) == int and frame in observations[raw]
                    and shots[cut]["lo"] <= frame + shots[0]["lo"] <= shots[cut]["hi"]
                    and len(x["reason"].strip()) >= 12, "Invalid exclusion")
        kept = [i for i in range(len(ids)) if i not in removed]
        original = [original[i] for i in kept]
        require({r[0] for r in original} == set(range(len(shots))), "Cannot exclude a whole shot")
        ids = [ids[i] for i in kept]
        audit[:] = [audit[i] for i in kept]
    require(all(type(x) == int and x >= 0 for x in ids), "Bad mapping")
    tracks = {t["track_id"]: t for t in actors["tracks"]}
    spans = defaultdict(dict)
    for link, tid, row in zip(original, ids, audit):
        cut, old, _ = link
        require(cut not in spans[tid], "Cannot merge simultaneous observations")
        spans[tid][cut] = old
        row["previous_id"] = old
        row["sequence_id"] = tid
    out = []
    for tid, by_shot in sorted(spans.items()):
        first = tracks[by_shot[min(by_shot)]]
        item = {
            k: v for k, v in first.items() if k not in ("frames", "furniture_occlusion_samples")
        }
        frames = []
        samples = []
        for cut, s in enumerate(shots):
            a = s["lo"] - shots[0]["lo"]
            b = s["hi"] - shots[0]["lo"] + 1
            if cut in by_shot:
                src = tracks[by_shot[cut]]
                frames.extend(src["frames"][a:b])
                samples.extend(
                    seg
                    for seg in src.get("furniture_occlusion_samples", [])
                    if seg["start"] == a and seg["end"] == b
                )
            else:
                last = (
                    frames[-1]
                    if frames
                    else first["frames"][shots[min(by_shot)]["lo"] - shots[0]["lo"]]
                )
                for i in range(a, b):
                    frames.append(
                        dict(
                            last,
                            frame_index=i,
                            frame_name=f"{i:06d}.jpg",
                            observation_status="hold",
                            position_source="cross_shot_world_hold",
                        )
                    )
        item.update(track_id=tid, frames=frames)
        if samples:
            item["furniture_occlusion_samples"] = samples
        out.append(item)
    actors["tracks"] = out


def correct_facing(actors, shots, decision, cameras):
    # Explicit shot-local correction only, for a visibly frozen head transform.
    for fix in decision.get("facing", []):
        shot = shots[fix["shot"]]
        first = shot["lo"] - shots[0]["lo"]
        last = shot["hi"] - shots[0]["lo"]
        tid = fix["actor"]
        require(
            any(
                link[0] == fix["shot"] and final == tid
                for link, final in zip(decision["links"], decision["ids"])
            ),
            "Unobserved facing target",
        )
        frames = next(t["frames"] for t in actors["tracks"] if t["track_id"] == tid)
        keys = fix["keys"]
        require(
            keys[0][0] == 0
            and keys[-1][0] == last - first
            and all(a[0] < b[0] for a, b in zip(keys, keys[1:])),
            "Invalid facing interval",
        )
        for (a, u, v), (b, x, y) in zip(keys, keys[1:]):
            for k in range(a, b + 1):
                t = (k - a) / (b - a)
                t = t * t * (3 - 2 * t)
                yaw = math.radians(u + (x - u) * t)
                down = math.radians(v + (y - v) * t)
                c, s = math.cos(yaw), math.sin(yaw)
                m, n = math.cos(down), math.sin(down)
                cam = [[s * m, c, s * n], [n, 0, -m], [-c * m, s, -c * n]]
                # side = up cross front, right handed in camera coordinates.
                rot = cameras["frames"][first + k]["world_to_camera_rotation"]
                M = [
                    [sum(rot[l][i] * cam[l][j] for l in range(3)) for j in range(3)]
                    for i in range(3)
                ]
                f = frames[first + k]
                f.update(
                    head_rotation_world=M,
                    facing_world=[r[0] for r in M],
                    animation_keyframe=True,
                    head_update="shot_facing_review",
                )


def correct_positions(actors, shots, audit, decision, cameras, package):
    """Apply reviewed screen-space head keys only to the named actor and shot."""
    if not decision.get("positions"):
        return
    import numpy as np
    from crop_geometry import place_head

    links = shot_links(shots, audit)
    review = decision["visual_review"]
    require(review["association_sha256"] == digest(package / "association_input.json")
            and review["links"] == links
            and review["shots"] == [s["key"] for s in shots]
            and re.fullmatch("[0-9a-f]{64}", review["sheet_sha256"])
            and review["reviewer"] and len(review["reason"].strip()) >= 12,
            "Unbound position review")
    tracks = {t["track_id"]: t["frames"] for t in actors["tracks"]}
    source = {t["track_id"]: {f["frame_index"] for f in t["frames"]}
              for t in read(package / "association_input.json")["tracks"]}
    dims = cameras["resolution"]
    touched = set()
    for fix in decision["positions"]:
        cut, tid = fix["cut"], fix["actor"]
        raw = [r for c, t, r in links if c == cut and t == tid]
        require(len(raw) == 1 and 0 <= cut < len(shots), "Unknown position target")
        lo = shots[cut]["lo"] - shots[0]["lo"]
        hi = shots[cut]["hi"] - shots[0]["lo"]
        seen = sorted(i for i in source[raw[0]] if lo <= i <= hi)
        keys = fix["keys"]
        require(seen and len(keys) >= 2 and seen[0] <= keys[0][0] < keys[-1][0] <= seen[-1]
                and all(a[0] < b[0] for a, b in zip(keys, keys[1:])),
                "Position correction crosses an observation boundary")
        for i, x, y, r in keys:
            require(type(i) == int and i in seen and np.isfinite([x, y, r]).all()
                    and 2 < r < dims["height"] and -2*r <= x <= dims["width"] + 2*r
                    and -2*r <= y <= dims["height"] + 2*r, "Invalid image key")
        for i in range(keys[0][0], keys[-1][0] + 1):
            require((tid, i) not in touched, "Overlapping position corrections")
            touched.add((tid, i))
            target = [np.interp(i, [v[0] for v in keys], [v[j] for v in keys])
                      for j in (1, 2, 3)]
            frame = tracks[tid][i]
            require(place_head(frame, cameras["frames"][i], target, None),
                    "Invalid position projection")
            frame["position_source"] = "reviewed_head_projection"
