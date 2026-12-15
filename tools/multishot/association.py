"""One-to-one actor binding with temporal support; do not reward transient duplicates."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from shot_recovery import iou


def match(local, sam, offset, length):
    boxes = [
        {
            offset + f["frame_index"]: f["bbox_xyxy"]
            for f in t["frames"]
            if "bbox_xyxy" in f and not f.get("render_absent")
        }
        for t in local
    ]
    ids = sorted(k for k, v in sam.items() if any(offset <= i < offset + length for i in v))
    costs = np.zeros((len(local), len(ids)))
    pairs = {}
    for j, by_frame in enumerate(boxes):
        for k, tid in enumerate(ids):
            observations = sam[tid]
            common = sorted(observations.keys() & by_frame.keys())
            if not common:
                continue
            v = np.array([iou(by_frame[i], observations[i]["bbox_xyxy"]) for i in common])
            # A track seen on 1/100 frames cannot win over one present for the entire shot.
            recall = float(np.sum(v >= 0.30) / len(by_frame))
            med = float(np.median(v))
            costs[j, k] = 0.50 * recall + 0.50 * float(np.sum(v) / len(by_frame))
            pairs[j, k] = (med, recall, len(common))
    matched = dict(zip(*linear_sum_assignment(-costs)))
    result = {}
    for j, t in enumerate(local):
        tid = t["track_id"]
        if j not in matched or (j, matched[j]) not in pairs:
            result[tid] = dict(status="unmatched", support=len(boxes[j]))
            continue
        k = matched[j]
        med, recall, n = pairs[j, k]
        alt = costs.copy()
        alt[j, k] = -1.0
        rr, cc = linear_sum_assignment(-alt)
        margin = sum(costs[a, b] for a, b in matched.items()) - float(alt[rr, cc].sum())
        aliases = []
        # Two tracks with identical boxes on common frames may be redundant mask IDs.
        # Only resolve using an independently measured near-duplicate trajectory.
        for other, raw in enumerate(ids):
            if other == k or costs[j, other] < costs[j, k] - 0.08 or other in matched.values():
                continue
            common = [
                i for i in sam[raw].keys() & sam[ids[k]].keys() if offset <= i < offset + length
            ]
            count = max(sum(offset <= i < offset + length for i in sam[x]) for x in [ids[k], raw])
            if (
                common
                and len(common) >= 0.85 * count
                and np.quantile(
                    [iou(sam[raw][i]["bbox_xyxy"], sam[ids[k]][i]["bbox_xyxy"]) for i in common],
                    0.1,
                )
                >= 0.85
            ):
                aliases.append(raw)
        status = "match"
        if med < 0.30 or recall < 0.35:
            status = "weak"
        elif margin < 0.08:
            status = "ambiguous"
            if aliases and all(
                ids[l] in aliases or l == k or costs[j, l] < costs[j, k] - 0.08
                for l in range(len(ids))
            ):
                status = "duplicate"
        result[tid] = dict(
            status=status,
            raw=ids[k],
            iou=med,
            recall=recall,
            support=n,
            margin=margin,
            aliases=aliases,
        )
    return result
