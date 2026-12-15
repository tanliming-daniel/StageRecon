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


CUT_VERSION = "dinov2-vits14-reg-cut-v1"
WEIGHTS_SHA = "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"


def cut_issues(links, samples, scores):
    """Replay the decision without torch on the render worker. Each link is
    [shot index, final ID, raw SAM ID]. Never take SAM continuity as proof.
    """
    require(len(samples) == len(links), "Missing shot samples")
    require(
        len({(s, tid) for s, tid, raw in links}) == len(links),
        "Duplicate sequence ID within a shot",
    )
    require(
        len({(s, raw) for s, tid, raw in links}) == len(links), "Duplicate SAM ID within a shot"
    )
    issues = []
    sim = {}
    for i, j, score in scores:
        require(
            0 <= i < j < len(links) and (i, j) not in sim and -1 <= score <= 1,
            "Invalid cut similarity",
        )
        sim[i, j] = sim[j, i] = score
    by_id = {}
    for i, (shot, tid, _) in enumerate(links):
        by_id.setdefault(tid, set()).add(shot)
        if len(samples[i]) < 3:
            issues.append(["insufficient_evidence", i])
    # Compare every pair, including the return shot in A/B/A. A single
    # persistent proxy has no competing track to disambiguate the reverse.
    for i, (s, a, _) in enumerate(links):
        for j, (t, b, _) in enumerate(links[:i]):
            if s == t or min(len(samples[i]), len(samples[j])) < 3:
                continue
            require((i, j) in sim, "Missing cross-shot comparison")
            score = sim[i, j]
            if a != b:
                if score >= 0.85 and by_id[a].isdisjoint(by_id[b]):
                    issues.append(["possible_fragment", j, i])
                continue
            anchored = any(by_id[a] & scenes for tid, scenes in by_id.items() if tid != a)
            floor = 0.31 if anchored else 0.68
            if score < floor:
                issues.append(["weak_continuity", j, i])
            for k, (other, c, _) in enumerate(links):
                if other != t or c == a or (i, k) not in sim:
                    continue
                # If both actors reappear compare the whole assignment,
                # not just a single ambiguous face or a turned back.
                peer = next((m for m, (u, d, _) in enumerate(links) if u == s and d == c), None)
                if peer is not None:
                    if (peer, j) in sim and (peer, k) in sim and a < c:
                        gain = sim[i, k] + sim[peer, j] - score - sim[peer, k]
                        if gain >= 0.20:
                            issues.append(["possible_swap", j, i, k, peer])
                elif sim[i, k] >= max(0.55, score + 0.15):
                    issues.append(["better_match", j, i, k])
            for k, (other, c, _) in enumerate(links):
                if (
                    other == s
                    and t not in by_id[c]
                    and sim.get((j, k), -1) >= max(0.55, score + 0.15)
                ):
                    issues.append(["better_match", i, j, k])
    return issues


def shot_links(shots, audit):
    order = {s["key"]: i for i, s in enumerate(shots)}
    return [[order[r["shot"]], r["sequence_id"], r["sam_id"]] for r in audit]


def verify_cuts(report, shots, audit, evidence):
    links = shot_links(shots, audit)
    require(
        report["method"] == CUT_VERSION
        and report["weights"] == WEIGHTS_SHA
        and report["links"] == links,
        "Stale cross-shot evidence",
    )
    for (s, _, raw), frames in zip(links, report["samples"], strict=True):
        start = shots[s]["lo"] - shots[0]["lo"]
        end = shots[s]["hi"] - shots[0]["lo"]
        require(
            len(set(frames)) == len(frames)
            and all(start <= i <= end and i in evidence[raw] for i in frames),
            "Invalid shot sample",
        )
    issues = cut_issues(links, report["samples"], report["scores"])
    require(report["issues"] == issues, f"Cross-shot identity review: {issues}")
    if issues:
        # A visual decision is an explicit, separately reported disposition.
        # Match the exact reviewed links, shot keys and source frames. Preserve
        # the original machine alerts even on the visually resolved package.
        review = report.get("visual_review")
        require(
            review and review["links"] == links and review["shots"] == [s["key"] for s in shots],
            f"Cross-shot identity review: {issues}",
        )
        require(
            len(review["observations"]) == len(links)
            and review["reviewer"]
            and len(review["reason"].strip()) >= 12
            and re.fullmatch("[0-9a-f]{64}", review["sheet_sha256"]),
            "Incomplete review record",
        )
        for (shot, _, raw), frame in zip(links, review["observations"], strict=True):
            require(
                frame in evidence[raw]
                and shots[shot]["lo"] <= frame + shots[0]["lo"] <= shots[shot]["hi"],
                "Review frame is not an observation",
            )
        require(
            not any(issue[0] == "insufficient_evidence" for issue in issues),
            "Insufficient evidence cannot be resolved by a label",
        )


FILES = (
    "shots.json",
    "actor_tracks.json",
    "identity.json",
    "cut_identity.json",
    "camera_track.json",
    "timeline.json",
    "association_input.json",
)


def verify(folder, scene):
    info = read(folder / "tracking.json")
    require(info["method"] == "sam3-full-sequence-v2", "Missing v2 cross-shot validation")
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
    require({r["sequence_id"] for r in audit} == actor_ids, "Unlinked actor")
    report = read(folder / "cut_identity.json")
    verify_cuts(report, shots, audit, evidence)
    if report["issues"]:
        require(
            info.get("assignment_sha256")
            and info.get("disposition") == "visual_review"
            and report["visual_review"]["association_sha256"]
            == info["files"]["association_input.json"],
            "Unbound visual review",
        )
    return info
