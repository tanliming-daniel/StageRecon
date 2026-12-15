"""Keep whole-sequence SAM evidence. Re-prompt on cuts missing a local observation."""

import json
from pathlib import Path
from statistics import median


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return x * y / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x * y)


def eligible_actor(actor):
    """Do not assign an identity to a proxy explicitly hidden for the entire cut."""
    frames = actor["frames"]
    return actor.get("proxy_quality", {}).get("eligible", True) and (
        not frames or any(f.get("render_absent") is not True for f in frames)
    )


def local_box(frame):
    """A clipped observation can include disconnected pixels from another actor."""
    box = frame["bbox_xyxy"]
    component = frame.get("mask_component_bbox_xyxy")
    anchor = frame.get("localization_bbox_xyxy")
    if not frame.get("touches_image_boundary") or not component or not anchor:
        return box
    l, t, r, b = component
    if (box[0] <= l < r <= box[2] and box[1] <= t < b <= box[3]
            and iou(component, box) < 0.4 and iou(component, anchor) >= 0.95):
        return component
    return box


def overlap(boxes, candidate):
    common = boxes.keys() & candidate.keys()
    if not common:
        return 0
    return median(iou(boxes[i], candidate[i]) for i in common) * len(common) / len(boxes)


def supplement(sam, shots, w, extract):
    if sam["emitted_frame_count"] != sum(s["hi"] - s["lo"] + 1 for s in shots):
        raise ValueError("Incomplete whole sequence")
    next_id = max((t["track_id"] for t in sam["tracks"]), default=-1) + 1
    start = 0
    additions = []
    for j, shot in enumerate(shots):
        length = shot["hi"] - shot["lo"] + 1
        existing = [
            {
                r["frame_index"] - start: r["bbox_xyxy"]
                for r in t["frames"]
                if start <= r["frame_index"] < start + length
            }
            for t in sam["tracks"]
        ]
        actors = json.loads((Path(shot["bundle"]) / "actor_tracks.json").read_bytes())
        missing = []
        for actor in actors["tracks"]:
            if not eligible_actor(actor):
                continue
            boxes = {
                f["frame_index"]: local_box(f)
                for f in actor["frames"]
                if "bbox_xyxy" in f and not f.get("render_absent")
            }
            if boxes and max((overlap(boxes, x) for x in existing), default=0) < 0.48:
                missing.append(boxes)
        if missing or not any(existing):
            frames = w / f"cut{j}_frames"
            frames.mkdir(exist_ok=True)
            for i in range(start, start + length):
                dst = frames / f"{i:06d}.jpg"
                if not dst.exists():
                    dst.symlink_to(w / "frames" / dst.name)
            result = extract(frames, w / f"cut{j}_sam")
            if result["emitted_frame_count"] != length:
                raise ValueError("Incomplete supplemental SAM3")
            for track in result["tracks"]:
                boxes = {r["frame_index"]: r["bbox_xyxy"] for r in track["frames"]}
                support = max((overlap(boxes, x) for x in missing), default=0)
                if any(existing) and (
                    support < 0.35 or any(overlap(boxes, x) > 0.7 for x in existing)
                ):
                    continue
                for f in track["frames"]:
                    f["frame_index"] += start
                    f["frame_name"] = f"{f['frame_index']:06d}.jpg"
                additions.append(
                    dict(shot=j, raw=track["track_id"], assigned=next_id, support=support)
                )
                track.update(
                    track_id=next_id,
                    first_frame=track["frames"][0]["frame_index"],
                    last_frame=track["frames"][-1]["frame_index"],
                    source_cut=j,
                )
                next_id += 1
                sam["tracks"].append(track)
        start += length
    return additions
