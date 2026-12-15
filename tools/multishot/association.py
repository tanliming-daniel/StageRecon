"""One-to-one actor binding with temporal support; do not reward transient duplicates."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from shot_recovery import iou, local_box


def match(local, sam, offset, length):
    boxes = [
        {
            offset + f["frame_index"]: local_box(f)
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
                # A cut may leave a single local observation on frame zero
                # while SAM starts on frame one. Only consider a stable,
                # long-lived continuation in the same shot, never across cuts.
                if len(by_frame) != 1 or offset not in by_frame or length < 5:
                    continue
                span = [i for i in observations if offset < i < offset + length]
                if len(span) < 0.8 * length or not all(offset + i in observations for i in (1, 2, 3)):
                    continue
                continuity = min(iou(by_frame[offset], observations[offset+i]["bbox_xyxy"])
                                 for i in (1, 2, 3))
                if continuity < 0.80:
                    continue
                costs[j, k] = continuity
                pairs[j, k] = (continuity, 0.0, 0)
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
        if not n:
            # No same-frame hit. Require explicit review even on a perfect fit.
            status = "adjacent"
        elif med < 0.30 or recall < 0.35:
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

def reviewed_matches(decisions, bindings, cut, local, sam, offset, length):
    """Resolve a genuine near tie only, retaining both the score and visual evidence."""
    import re
    from season_contract import require

    by_id = {t["track_id"]: t for t in local}
    choices = [r for r in bindings["choices"] if r["cut"] == cut]
    require(len(choices) == len({r["local"] for r in choices}), "Repeated binding")
    for row in choices:
        tid, raw, frame = row["local"], row["raw"], row["frame"]
        prior = decisions[tid]
        require(prior["status"] in {"ambiguous", "adjacent"} and raw in sam
                and offset <= frame < offset + length and frame in sam[raw]
                and re.fullmatch("[0-9a-f]{64}", bindings["sheet_sha256"])
                and bindings["reviewer"] and len(row["reason"].strip()) >= 12,
                "Invalid visual binding")
        single = match([by_id[tid]], {raw: sam[raw]}, offset, length)[tid]
        require((single["status"] == "match" and single["iou"] >= 0.6 and single["recall"] >= 0.6)
                or (single["status"] == prior["status"] == "adjacent" and prior["raw"] == raw),
                "Weak binding")
        decisions[tid] = dict(single, status="reviewed", prior=prior, review=row,
                              reviewer=bindings["reviewer"], sheet_sha256=bindings["sheet_sha256"])
    selected = [v["raw"] for v in decisions.values() if "raw" in v]
    require(len(set(selected)) == len(selected), "Raw identity reused in shot")
