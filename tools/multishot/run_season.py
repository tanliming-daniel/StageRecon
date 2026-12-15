from contextlib import contextmanager
import tarfile
import os, json, sys, subprocess as sp, tempfile, fcntl, traceback
from pathlib import Path
from fractions import Fraction

CODE = Path(__file__).resolve().parent
import argparse
from season_contract import FILES, plan, require, check_sam, verify, digest

REPO = CODE.parents[1]


def read(p):
    return json.loads(p.read_text())


def save(p, v):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(v, ensure_ascii=False, indent=1))
    temp.replace(p)


def run(*args):
    sp.run([str(x) for x in args], check=True, cwd=REPO)


def count(p):
    return int(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(p),
            ]
        )
    )


def fingerprint(g):
    h = []
    for shot in g:
        b = Path(shot["bundle"])
        h.append(
            [
                digest(f)
                for f in (
                    ROOT / shot["key"],
                    b / "camera_track.json",
                    b / "render_job.json",
                    b / "actor_tracks.json",
                )
            ]
        )
    return h


@contextmanager
def staging(p):
    if args.prepare or args.resume_evidence:
        path = p / "evidence"
        path.mkdir(exist_ok=True)
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="staging-", dir=p) as tmp:
        yield Path(tmp)


def process(g, p, inputs):
    fps = None
    cameras = []
    cuts = []
    for s in g:
        b = Path(s["bundle"])
        c = read(b / "camera_track.json")
        t = read(b / "render_job.json")["timeline"]
        n = s["hi"] - s["lo"] + 1
        require(c["scene_frame"]["source_blend_sha256"] == scene_hash, "Wrong blend")
        require(
            c["frame_mapping_version"] == 1 and n == len(c["frames"]) == t["frame_count"],
            "Invalid frame mapping",
        )
        require(count(ROOT / s["key"]) == n, f"Wrong source frame count: {s['key']}")
        if fps is None:
            fps = Fraction(t["fps"]).limit_denominator(100000)
            base = c.copy()
        require(
            abs(float(fps) - t["fps"]) < 0.0001
            and base["scene_frame"] == c["scene_frame"]
            and base["resolution"] == c["resolution"],
            "Incompatible cameras or fps",
        )
        cuts.append(len(cameras))
        for f in c["frames"]:
            f["frame_index"] = len(cameras)
            f["frame_name"] = f"{len(cameras):06d}.jpg"
            cameras.append(f)
    n = len(cameras)
    base["frames"] = cameras
    save(p / "camera_track.json", base)
    save(p / "shots.json", g)
    with staging(p) as temp:
        w = Path(temp)
        frames = w / "frames"
        frames.mkdir(exist_ok=True)
        listing = w / "gt.list"
        listing.write_text("".join("file '" + str(ROOT / s["key"]) + "'\n" for s in g))
        gt = w / "gt.mkv"
        run(
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing,
            "-c",
            "copy",
            gt,
        )
        assert count(gt) == n
        run(
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            gt,
            "-map",
            "0:v:0",
            # Image indices must follow decode order. Concatenated containers
            # can repeat a timestamp even when all source frames are present.
            "-vf",
            f"settb={1 / fps},setpts=N",
            "-enc_time_base",
            str(1 / fps),
            "-vsync",
            "0",
            "-q:v",
            "3",
            "-start_number",
            "0",
            frames / "%06d.jpg",
        )
        require(
            {f.name for f in frames.glob("*.jpg")} == {f"{i:06d}.jpg" for i in range(n)},
            "Decoded frame sequence does not match camera timeline",
        )
        from relink import assign, frozen_tracks, correct_facing, correct_positions

        if args.reuse_tracking:
            sam_hash = frozen_tracks(args.reuse_tracking, p, g, inputs, scene_hash)
        else:
            receipt = w / "prepared.json"
            if args.resume_evidence or (args.prepare and receipt.exists()):
                meta = read(receipt)
                require(
                    meta["inputs"] == inputs and meta["shots"] == g and meta["scene"] == scene_hash,
                    "Stale evidence inputs",
                )
                for name, sha in meta["files"].items():
                    require(digest(w / name) == sha, f"Stale evidence {name}")
                require(
                    digest(p / "association_input.json") == meta["association"], "Stale association"
                )
                if args.prepare:
                    return
            else:
                from shot_recovery import supplement

                def extract(images, output):
                    run(
                        SAM,
                        REPO / "tools/extract_person_tracks_sam3.py",
                        "--frames-dir",
                        images,
                        "--output-dir",
                        output,
                    )
                    return read(output / "person_tracks.json")

                sam = extract(frames, w / "fullsam")
                save(w / "whole.json", sam)
                added = supplement(sam, g, w, extract)
                save(p / "supplement.json", added)
                save(w / "fullsam/person_tracks.json", sam)
                check_sam(sam, g)
                save(
                    p / "association_input.json",
                    dict(
                        emitted_frame_count=n,
                        tracks=[
                            dict(
                                track_id=t["track_id"],
                                frames=[
                                    {k: v for k, v in f.items() if k != "mask"} for f in t["frames"]
                                ],
                            )
                            for t in sam["tracks"]
                        ],
                    ),
                )
                # Sample within each camera cut, including both ends and short-lived tracks.
                keys = {k for a, b in zip(cuts, cuts[1:] + [n]) for k in [*range(a, b, 5), b - 1]}
                for t in sam["tracks"]:
                    for a, b in zip(cuts, cuts[1:] + [n]):
                        rows = [f for f in t["frames"] if a <= f["frame_index"] < b]
                        if rows:
                            keys.update([rows[0]["frame_index"], rows[-1]["frame_index"]])
                    t["frames"] = [f for f in t["frames"] if f["frame_index"] in keys]
                (w / "masks").mkdir(exist_ok=True)
                save(w / "masks/person_tracks.json", sam)
                run(
                    BODY,
                    REPO / "tools/measure_actor_body.py",
                    "--input-dir",
                    w,
                    "--camera",
                    p / "camera_track.json",
                    "--output",
                    w / "body.json",
                )
                if args.prepare:
                    run(
                        SAM,
                        REPO / "tools/extract_person_tracks_sam3.py",
                        "--frames-dir",
                        frames,
                        "--output-dir",
                        w / "heads",
                        "--prompt",
                        "human head",
                        "--prob-threshold",
                        "0.5",
                    )
                    require(
                        read(w / "heads/person_tracks.json")["emitted_frame_count"] == n,
                        "Missing head frames",
                    )
                    save(
                        receipt,
                        dict(
                            inputs=inputs,
                            shots=g,
                            scene=scene_hash,
                            association=digest(p / "association_input.json"),
                            files={
                                name: digest(w / name)
                                for name in (
                                    "whole.json",
                                    "fullsam/person_tracks.json",
                                    "body.json",
                                    "heads/person_tracks.json",
                                )
                            },
                        ),
                    )
                    return
            extra = [args.bindings.resolve()] if args.bindings else []
            run(BODY, CODE / "assemble.py", p, w, *extra)
            run(
                SAM,
                CODE / "cropped_actors.py",
                p,
                w,
                "--sam",
                SAM,
                "--extractor",
                REPO / "tools/extract_person_tracks_sam3.py",
            )
            run(
                BODY,
                CODE / "repair_proxy_tracks.py",
                p,
                w,
                "--sam",
                SAM,
                "--extractor",
                REPO / "tools/extract_person_tracks_sam3.py",
            )
            sam_hash = digest(w / "fullsam/person_tracks.json")
        reviewed_view = False
        if args.assignment:
            actors, audit = read(p / "actor_tracks.json"), read(p / "identity.json")
            decision = read(args.assignment)
            if decision.get("restore"):
                from presence import restore
                require(args.resume_evidence, "Restoration requires original prepared evidence")
                restore(actors, g, audit, p, w, decision, base)
            if decision.get("excluded"):
                require(decision["visual_review"]["association_sha256"] == digest(p / "association_input.json"),
                        "Exclusion belongs to another tracking result")
            assign(actors, g, audit, decision, read(p / "association_input.json"))
            correct_facing(actors, g, decision, base)
            correct_positions(actors, g, audit, decision, base, p)
            if decision.get("render_views"):
                actors["render_views"] = decision["render_views"]
            save(p / "actor_tracks.json", actors)
            save(p / "identity.json", audit)
            save(p / "assignment.json", decision)
            reviewed_view = bool(actors.get("render_views"))
        elif args.reuse_tracking:
            reviewed_view = bool(read(p / "actor_tracks.json").get("render_views"))
        run(BODY, CODE / "cut_identity.py", p, frames, HUB)
        check = read(p / "cut_identity.json")
        issues = check["issues"]
        if issues:
            require(
                args.assignment and "visual_review" in decision,
                f"Cross-shot identity review: {issues}",
            )
            check["visual_review"] = decision["visual_review"]
            save(p / "cut_identity.json", check)
        save(p / "timeline.json", dict(frames=n, fps=str(fps)))
        require(inputs == fingerprint(g), "Inputs changed during processing")
        save(
            p / "tracking.json",
            dict(
                method="sam3-full-sequence-v2",
                scene=scene_hash,
                inputs=inputs,
                gt_sha256=digest(gt),
                sam_sha256=sam_hash,
                disposition="visual_review" if issues or args.bindings or reviewed_view or (
                    args.assignment and (decision.get("excluded") or decision.get("restore") or decision.get("positions"))
                ) else "automatic",
                bindings_sha256=digest(args.bindings) if args.bindings else None,
                assignment_sha256=digest(args.assignment) if args.assignment else None,
                files={f: digest(p / f) for f in FILES},
            ),
        )
        verify(p, scene)
        if export:
            dest = D / "dispatch"
            dest.mkdir(exist_ok=True)
            archive = dest / (p.parent.name + "_" + p.name + ".tar")
            with tarfile.open(archive.with_suffix(".part"), "w") as out:
                for name in (*FILES, "tracking.json"):
                    out.add(p / name, arcname=name)
                out.add(gt, arcname="gt.mkv")
            archive.with_suffix(".part").replace(archive)
            save(
                p / "exported.json",
                dict(
                    package=archive.name,
                    frames=n,
                    outputs={str(archive.relative_to(D)): digest(archive)},
                ),
            )
            return
        run(
            BLENDER,
            "-b",
            scene,
            "-t",
            "4",
            "--python-exit-code",
            "2",
            "-P",
            CODE / "render.py",
            "--",
            p,
            w,
        )
        run(
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            fps,
            "-start_number",
            "1",
            "-i",
            w / "solid/%06d.jpg",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            w / "preview.mp4",
        )
        assert count(w / "preview.mp4") == n
        run(
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            fps,
            "-start_number",
            "0",
            "-i",
            frames / "%06d.jpg",
            "-framerate",
            fps,
            "-start_number",
            "1",
            "-i",
            w / "solid/%06d.jpg",
            "-i",
            gt,
            "-filter_complex",
            "[0:v]scale=960:540,setsar=1[l];[1:v]setsar=1[r];[l][r]hstack=shortest=1[v]",
            "-map",
            "[v]",
            "-map",
            "2:a?",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            w / "comparison.mp4",
        )
        assert count(w / "comparison.mp4") == n
        for f in ("preview.mp4", "comparison.mp4"):
            (w / f).replace(p / f)
        (p / "last_error.json").unlink(missing_ok=True)
        save(
            p / "complete.json",
            dict(
                frames=n,
                shots=len(g),
                fps=str(fps),
                outputs={
                    str((p / f).relative_to(D)): digest(p / f)
                    for f in ("preview.mp4", "comparison.mp4")
                },
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--group-index", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--resume-evidence", action="store_true")
    mode.add_argument("--reuse-tracking", type=Path)
    parser.add_argument("--assignment", type=Path)
    parser.add_argument("--bindings", type=Path)
    args = parser.parse_args()
    require(not args.bindings or args.resume_evidence, "Bindings require prepared tracking")
    if args.reuse_tracking or args.assignment or args.bindings:
        require(
            args.group_index is not None, "Choose a single group for shot assignments or replay"
        )
    require(
        "MULTISHOT_OUTPUT" not in os.environ, "Remove MULTISHOT_OUTPUT and set output in the config"
    )
    require(__debug__, "Python optimization disables required legacy checks")
    cfg = read(args.config)
    allowed = {
        "format",
        "manifest",
        "clips",
        "scene",
        "output",
        "sam_python",
        "body_python",
        "identity_hub",
        "blender",
        "exclude_episodes",
    }
    require(not set(cfg) - allowed, f"Unknown config keys: {set(cfg)-allowed}")
    root = args.root.resolve()
    ROOT = root / cfg["clips"]
    D = (root / cfg["output"]).resolve()
    scene = root / cfg["scene"]
    scene_hash = digest(scene)
    SAM = root / cfg.get("sam_python", "../sm3r/bin/python")
    BODY = root / cfg.get("body_python", "../flowhmr/.venv/bin/python")
    HUB = root / cfg.get("identity_hub", "../torch_cache/hub")
    BLENDER = root / cfg.get("blender", "../blender-5.1.1-linux-x64/blender")
    export = args.export or os.getenv("MULTISHOT_EXPORT") == "1"
    shard = int(os.getenv("MULTISHOT_SHARD", "0"))
    shards = int(os.getenv("MULTISHOT_SHARDS", "1"))
    require(0 <= shard < shards, "Invalid shard")
    require(not any(c in str(ROOT) for c in "'\r\n"), "Invalid clip root")
    require(args.group_index is None or shards == 1, "Use either group index or shards")
    D.mkdir(parents=True, exist_ok=True)
    with (D / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = plan(cfg, root)
        current.update(config=cfg, scene_sha256=scene_hash, root=str(root))
        if (D / "plan.json").exists():
            require(
                read(D / "plan.json") == current, "Plan or config changed. Choose a fresh output."
            )
        else:
            save(D / "plan.json", current)
    groups = current["groups"]
    print("Groups", len(groups), "singletons", len(current["singletons"]), flush=True)
    if args.plan:
        sys.exit()
    if args.group_index is not None:
        require(0 <= args.group_index < len(groups), "Unknown group")
    failures = 0
    for index, g in enumerate(groups):
        if index % shards != shard or args.group_index not in (None, index):
            continue
        p = D / g[0]["ep"] / f"{g[0]['lo']:08d}_{g[-1]['hi']:08d}"
        p.mkdir(parents=True, exist_ok=True)
        with (p / "process.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                inputs = fingerprint(g)
                if (p / "complete.json").exists() or (p / "exported.json").exists():
                    marker = p / ("exported.json" if export else "complete.json")
                    require(marker.exists(), "Use a separate output for export and local rendering")
                    require(
                        verify(p, scene)["inputs"] == inputs and read(p / "shots.json") == g,
                        "Stale inputs",
                    )
                    require(
                        read(p / "tracking.json").get("assignment_sha256")
                        == (digest(args.assignment) if args.assignment else None),
                        "Assignment changed. Use a fresh output.",
                    )
                    require(
                        read(p / "tracking.json").get("bindings_sha256")
                        == (digest(args.bindings) if args.bindings else None),
                        "Bindings changed. Use a fresh output.",
                    )
                    done = read(marker)
                    require(done.get("outputs"), "Missing output checksums")
                    for name, sha in done["outputs"].items():
                        require(digest(D / name) == sha, "Stale deliverable")
                    continue
                print("START", index, p, flush=True)
                process(g, p, inputs)
                (p / "last_error.json").unlink(missing_ok=True)
                print("PREPARED" if args.prepare else "OK", index, flush=True)
            except Exception as e:
                save(p / "last_error.json", dict(error=str(e), trace=traceback.format_exc()))
                failures += 1
                print("REVIEW", index, str(e), flush=True)
    sys.exit(int(failures > 0))
