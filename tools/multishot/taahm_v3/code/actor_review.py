"""Shared on-disk review identity. No dependencies in Blender."""
import hashlib
import json
from pathlib import Path


def identity(actor_path):
    path = Path(actor_path)
    return f"{path.parent.parent.name}/{path.parent.name}", hashlib.sha256(path.read_bytes()).hexdigest()


def exclusions(actor_path, review_file):
    if not review_file:
        return []
    key, digest = identity(actor_path)
    data = json.loads(Path(review_file).read_text())
    if data["version"] != 1:
        raise ValueError("Unsupported actor review version")
    entry = data["clips"].get(key)
    if entry and entry["digest"] != digest:
        raise ValueError(f"Actor tracks changed. Review {key} again.")
    votes = reviewed_votes(review_file, key, digest, (entry or {}).get("votes", {}))
    return sorted(int(i) for i, action in votes.items() if action == "exclude")


def automatic_votes(review_file, key, digest):
    path = Path(review_file).with_name("auto_exclusions.json")
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    entry = data.get("clips", {}).get(key, {})
    if entry.get("digest") != digest:
        return {}
    return {track_id: "exclude" for track_id in entry["matches"]}


def reviewed_votes(review_file, key, digest, manual):
    return {**automatic_votes(review_file, key, digest), **manual}
