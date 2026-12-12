"""Install the S10 renderer into a fresh batch directory without mutating a running job."""

import argparse
import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
SHARED = (
    "crop_geometry", "cropped_actors", "fit_body_edge", "fit_furniture_depth",
    "fragment_identity", "frame_exits", "furniture_evidence", "proxy_lower_extent",
    "queue_helpers", "stable_crop_scale", "visible_actors",
)
WORKERS = (
    "actor_review", "assemble", "farm_worker", "import_clip_animation", "occlusion",
    "pixels", "render", "repair_proxy_tracks", "shot_motion", "shot_presence", "stable",
)
COMMANDS = (
    "audit", "check4", "demo", "features", "manager", "metrics", "production",
    "rebuild", "regression", "screen",
)


def install(batch):
    batch = Path(batch).resolve()
    if not (batch / "plan.json").is_file():
        raise FileNotFoundError(batch / "plan.json")
    target = batch / "v3"
    sources = {}
    for root, names, directory in (
        (SOURCE.parent, SHARED, "code"),
        (SOURCE / "code", WORKERS, "code"),
        (SOURCE, COMMANDS, ""),
    ):
        for name in names:
            source = root / (name + ".py")
            if not source.is_file():
                raise FileNotFoundError(source)
            sources[source] = target / directory / source.name
    target.mkdir(exist_ok=False)
    for directory in ("code", "evidence", "check4", "logs", "final"):
        (target / directory).mkdir()
    for source, dest in sources.items():
        shutil.copyfile(source, dest)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="multishot_s10 directory containing plan.json")
    print(install(parser.parse_args().batch))
