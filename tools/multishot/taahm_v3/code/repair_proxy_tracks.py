"""Use whole-sequence evidence to repair the proxies before dispatch to Blender."""
import argparse
from pathlib import Path
import subprocess

from cropped_actors import read, save
from frame_exits import resolve_frame_exits
from furniture_evidence import attach_furniture_evidence
from proxy_lower_extent import attach_lower_evidence
from stable_crop_scale import repair_scale
from visible_actors import repair_visible
from shot_presence import plan


def repair(package, staging, sam_python, extractor):
    association = read(package / 'association_input.json')
    if not association['tracks']:
        return
    heads = staging / 'heads' / 'person_tracks.json'
    if not heads.exists():
        subprocess.run([sam_python, str(extractor), '--frames-dir', str(staging / 'frames'),
                        '--output-dir', str(heads.parent), '--prompt', 'human head',
                        '--prob-threshold', '0.5'], check=True)
    repair_visible(package, staging)
    repair_scale(package, staging)
    actors = read(package / 'actor_tracks.json')
    cameras, shots = read(package / 'camera_track.json'), read(package / 'shots.json')
    report = resolve_frame_exits(actors, cameras, shots, read(package / 'identity.json'),
                                 association)
    attach_furniture_evidence(package, staging, actors, cameras, shots)
    attach_lower_evidence(staging, actors, cameras, read(package / 'identity.json'), shots)
    actors['visibility_plan'] = plan(actors, cameras, shots, read(package / 'identity.json'), association)
    save(package / 'actor_tracks.json', actors)
    save(package / 'exit_report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path)
    parser.add_argument('staging', type=Path)
    parser.add_argument('--sam', required=True)
    parser.add_argument('--extractor', required=True)
    args = parser.parse_args()
    repair(args.package, args.staging, args.sam, args.extractor)
