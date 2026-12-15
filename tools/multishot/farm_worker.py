"""Consume ready archives. Each process owns one Vulkan device."""

import argparse, fcntl, json, subprocess as sp, tarfile, tempfile, time, traceback
from pathlib import Path
from season_contract import FILES, verify, digest


def run(*args):
    sp.run(list(map(str, args)), check=True)


def count(path):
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
                str(path),
            ]
        )
    )


def render(archive, p, gpu, blender, scene):
    with tempfile.TemporaryDirectory(dir=p) as tmp:
        w = Path(tmp)
        with tarfile.open(archive) as t:
            for name in (*FILES, "tracking.json", "gt.mkv"):
                member = t.getmember(name)
                if not member.isfile():
                    raise ValueError(name)
                with t.extractfile(member) as src, (w / name).open("wb") as dst:
                    import shutil

                    shutil.copyfileobj(src, dst)
        info = verify(w, scene)
        if digest(w / "gt.mkv") != info["gt_sha256"]:
            raise ValueError("Comparison source mismatch")
        t = json.loads((w / "timeline.json").read_text())
        fps = t["fps"]
        n = t["frames"]
        run(
            blender,
            "-b",
            "--gpu-backend",
            "vulkan",
            "--gpu-device",
            f"10de/2204/{gpu}",
            "--gpu-device-no-fallback",
            scene,
            "-t",
            "3",
            "--python-exit-code",
            "2",
            "-P",
            Path(__file__).with_name("render.py"),
            "--",
            w,
            w,
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-framerate",
            fps,
            "-start_number",
            "1",
            "-i",
            w / "solid/%06d.jpg",
        ]
        enc = [
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        run(*cmd, *enc, w / "preview.mp4")
        # Explicitly index both sides by decoded frame, including across concat boundaries.
        run(
            *cmd,
            "-threads",
            "2",
            "-i",
            w / "gt.mkv",
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            f"[1:v]settb=1/({fps}),setpts=N,scale=960:540,setsar=1[l];[0:v]settb=1/({fps}),setpts=N,setsar=1[r];[l][r]hstack=shortest=1[v]",
            "-map",
            "[v]",
            "-map",
            "1:a?",
            *enc,
            "-c:a",
            "aac",
            w / "comparison.mp4",
        )
        for name in ["preview.mp4", "comparison.mp4"]:
            if count(w / name) != n:
                raise ValueError(f"Wrong frame count: {name}")
        for name in [
            "preview.mp4",
            "comparison.mp4",
            "identity.json",
            "cut_identity.json",
            "shots.json",
            "tracking.json",
            "association_input.json",
        ]:
            (w / name).replace(p / name)
        (w / "complete.json").write_text(
            json.dumps(
                dict(
                    frames=n,
                    gpu=gpu,
                    fps=fps,
                    archive_sha256=digest(archive),
                    tracking_method=info["method"],
                    scene_sha256=digest(scene),
                    outputs={f: digest(p / f) for f in ["preview.mp4", "comparison.mp4"]},
                )
            )
        )
        (w / "complete.json").replace(p / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "gpu", "blender"):
        parser.add_argument("--" + arg, required=True)
    a = parser.parse_args()
    root = Path(a.root).resolve()
    checked = {}
    while True:
        for archive in sorted((root / "inbox").glob("*.tar")):
            ep, interval = archive.stem.split("_", 1)
            p = root / ep / interval
            p.mkdir(parents=True, exist_ok=True)
            with (p / "render.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (p / "error.log").exists():
                    continue
                if (p / "complete.json").exists():
                    files = (
                        archive,
                        root / "base.blend",
                        p / "complete.json",
                        p / "preview.mp4",
                        p / "comparison.mp4",
                    )
                    signature = tuple(
                        (f.stat().st_size, f.stat().st_mtime_ns) if f.is_file() else None
                        for f in files
                    )
                    if checked.get(archive) == signature:
                        continue
                    if None in signature:
                        (p / "error.log").write_text("Incomplete existing package")
                        continue
                    checked[archive] = signature
                    done = json.loads((p / "complete.json").read_text())
                    if (
                        done.get("tracking_method") != "sam3-full-sequence-v2"
                        or done.get("archive_sha256") != digest(archive)
                        or done.get("scene_sha256") != digest(root / "base.blend")
                        or any(done.get("outputs", {}).get(f.name) != digest(f) for f in files[-2:])
                    ):
                        (p / "error.log").write_text(
                            "Archive or scene changed. Use a fresh destination."
                        )
                    continue
                try:
                    print("START", p, flush=True)
                    render(archive, p, a.gpu, a.blender, root / "base.blend")
                    print("OK", p, flush=True)
                except Exception:
                    (p / "error.log").write_text(traceback.format_exc())
        time.sleep(4)
