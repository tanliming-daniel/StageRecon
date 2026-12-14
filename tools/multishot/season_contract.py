"""Shared season planning and full-sequence tracking checks."""

import hashlib
import json
import re
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(cfg, root):
    data = read(root / cfg["manifest"])
    excluded = set(cfg.get("exclude_episodes", []))
    if cfg["format"] == "batch":
        data = {k: v["output_dir"] for k, v in data["clips"].items() if v["status"] == "completed"}
    else:
        require(cfg["format"] == "eligible", "Unknown manifest format")
    entries = []
    for key, bundle in data.items():
        ep = key.split("/")[0]
        if ep in excluded:
            continue
        require(
            re.fullmatch(r"S\d+E\d+", ep)
            and ".." not in Path(key).parts
            and not any(c in key for c in "'\r\n"),
            f"Invalid key {key}",
        )
        match = re.search(r"_f(\d+)-f(\d+)", key)
        require(match, f"Missing source interval {key}")
        lo, hi = map(int, match.groups())
        require(lo <= hi, f"Invalid interval {key}")
        video = root / cfg["clips"] / key
        b = root / bundle
        for f in (video, b / "camera_track.json", b / "render_job.json", b / "actor_tracks.json"):
            require(f.is_file(), f"Missing {f}")
        entries.append(dict(ep=ep, lo=lo, hi=hi, key=key, bundle=str(b)))
    require(entries, "Empty season")
    runs = []
    for row in sorted(entries, key=lambda x: (x["ep"], x["lo"])):
        if runs and runs[-1][-1]["ep"] == row["ep"]:
            prev = runs[-1][-1]["hi"]
            require(row["lo"] > prev, f'Overlapping shots {row["key"]}')
            if row["lo"] == prev + 1:
                runs[-1].append(row)
                continue
        runs.append([row])
    groups, singles = [], []
    for run in runs:
        if len(run) == 1:
            singles.extend(run)
            continue
        while run:
            size = 2 if len(run) in (2, 4) else 3
            groups.append(run[:size])
            run = run[size:]
    return dict(groups=groups, singletons=singles, eligible=len(entries))


def check_sam(sam, shots):
    tracks = sam.get("tracks", [])
    require(len(shots) >= 2, "Expected continuous shots")
    n = sum(s["hi"] - s["lo"] + 1 for s in shots)
    require(sam.get("emitted_frame_count") == n, "Incomplete full-sequence SAM3")
    require(len(set(t["track_id"] for t in tracks)) == len(tracks), "Duplicate SAM3 track")
    frames = set()
    for t in tracks:
        ids = [f["frame_index"] for f in t["frames"]]
        require(
            ids and len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < n,
            "Invalid SAM3 observation indices",
        )
        frames.update(ids)
    start = 0
    for shot in shots:
        end = start + shot["hi"] - shot["lo"] + 1
        require(any(i in frames for i in range(start, end)), f'No SAM3 evidence in {shot["key"]}')
        start = end
    return n


FILES = (
    "shots.json",
    "actor_tracks.json",
    "identity.json",
    "camera_track.json",
    "timeline.json",
    "association_input.json",
)


def verify(folder, scene):
    info = read(folder / "tracking.json")
    require(info["method"] == "sam3-full-sequence-v1", "Wrong tracking mode")
    require(info["scene"] == digest(scene), "Scene mismatch")
    for f in FILES:
        require(info["files"][f] == digest(folder / f), f"Stale {f}")
    shots = read(folder / "shots.json")
    for a, b in zip(shots, shots[1:]):
        require(a["ep"] == b["ep"] and a["hi"] + 1 == b["lo"], "Non-contiguous shots")
    n = check_sam(read(folder / "association_input.json"), shots)
    require(
        n
        == read(folder / "timeline.json")["frames"]
        == len(read(folder / "camera_track.json")["frames"]),
        "Timeline mismatch",
    )
    require(
        read(folder / "camera_track.json")["scene_frame"]["source_blend_sha256"] == info["scene"],
        "Camera and scene mismatch",
    )
    actors = read(folder / "actor_tracks.json")["tracks"]
    actor_ids = {t["track_id"] for t in actors}
    require(actors and len(actor_ids) == len(actors), "Invalid actor roster")
    require(all(len(t["frames"]) == n for t in actors), "Incomplete actor timeline")
    evidence = {
        t["track_id"]: {f["frame_index"] for f in t["frames"]}
        for t in read(folder / "association_input.json")["tracks"]
    }
    audit = read(folder / "identity.json")
    start = 0
    for shot in shots:
        end = start + shot["hi"] - shot["lo"] + 1
        links = [r for r in audit if r["shot"] == shot["key"]]
        require(links, f'Missing identities in {shot["key"]}')
        for link in links:
            require(link["sequence_id"] in actor_ids, "Unknown sequence ID")
            seen = evidence.get(link["sam_id"], set())
            require(any(start <= i < end for i in seen), "ID has no SAM3 evidence in this shot")
        start = end
    return info
