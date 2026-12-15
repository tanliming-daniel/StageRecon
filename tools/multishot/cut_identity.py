"""Compare final shot-local observations, including repeated SAM tracks across cuts."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from season_contract import (
    CUT_VERSION,
    WEIGHTS_SHA,
    cut_issues,
    digest,
    read,
    require,
    shot_links,
)


def encoder(hub):
    # Local weights only. Never download a different encoder during a production run.
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = torch.hub.load(
        str(hub / "facebookresearch_dinov2_main"),
        "dinov2_vits14_reg",
        source="local",
        pretrained=False,
    )
    weights = hub / "checkpoints/dinov2_vits14_reg4_pretrain.pth"
    require(digest(weights) == WEIGHTS_SHA, "Unexpected DINOv2 weights")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def crops(frame, box):
    h, w = frame.shape[:2]
    x, y, r, b = map(int, box)
    x, y, r, b = max(0, x), max(0, y), min(w, r + 1), min(h, b + 1)
    if min(r - x, b - y) < 32:
        return None
    # Keep the upper body even in wide shots. Limit background at the sides.
    roi = frame[y : min(b, y + int(1.35 * (r - x))), x:r]
    return cv2.resize(roi, (168, 196), interpolation=cv2.INTER_AREA)[:, :, ::-1]


@torch.inference_mode()
def features(model, shots, audit, association, frame_at):
    sam = {t["track_id"]: t["frames"] for t in association["tracks"]}
    requests = {}
    start = 0
    for shot in shots:
        end = start + shot["hi"] - shot["lo"] + 1
        for j, link in enumerate(audit):
            if link["shot"] != shot["key"]:
                continue
            seen = sorted(
                (
                    row
                    for row in sam[link["sam_id"]]
                    if start <= row["frame_index"] < end and row.get("score", 0) >= 0.75
                ),
                key=lambda row: row["frame_index"],
            )
            if len(seen) < 3:
                continue
            for part in np.array_split(np.arange(len(seen)), min(5, len(seen))):
                row = seen[part[len(part) // 2]]
                requests.setdefault(row["frame_index"], []).append((j, row["bbox_xyxy"]))
        start = end
    batch, owners = [], []
    for i in sorted(requests):
        frame = frame_at(i)
        if frame is None:
            raise ValueError(f"Missing source frame {i}")
        for j, box in requests[i]:
            crop = crops(frame, box)
            if crop is not None:
                batch.append(crop)
                owners.append((j, i))
    vectors = [[] for _ in audit]
    indices = [[] for _ in audit]
    for start in range(0, len(batch), 24):
        x = torch.from_numpy(np.stack(batch[start : start + 24])).float() / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        out = torch.nn.functional.normalize(model(x.permute(0, 3, 1, 2)), dim=1).cpu().numpy()
        for (j, i), v in zip(owners[start : start + 24], out):
            vectors[j].append(v)
            indices[j].append(i)
    return indices, vectors


def compare(vectors):
    scores = []
    for j, a in enumerate(vectors):
        for k, b in enumerate(vectors[:j]):
            if min(len(a), len(b)) >= 3:
                score = float(np.median(np.asarray(a) @ np.asarray(b).T))
                scores.append([k, j, round(score, 5)])
    return scores


def check(package, frames, hub):
    shots = read(package / "shots.json")
    audit = read(package / "identity.json")
    links = shot_links(shots, audit)
    samples, vectors = features(
        encoder(hub),
        shots,
        audit,
        read(package / "association_input.json"),
        lambda i: cv2.imread(str(frames / f"{i:06d}.jpg")),
    )
    scores = compare(vectors)
    issues = cut_issues(links, samples, scores)
    report = dict(
        method=CUT_VERSION,
        weights=WEIGHTS_SHA,
        links=links,
        samples=samples,
        scores=scores,
        issues=issues,
    )
    path = package / "cut_identity.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(path)
    return issues


if __name__ == "__main__":
    import sys

    issues = check(*map(Path, sys.argv[1:]))
    if issues:
        print("Cross-shot identity review", issues)
