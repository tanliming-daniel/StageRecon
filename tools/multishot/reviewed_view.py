"""Render an explicitly reviewed static view without changing the source camera or SAM evidence."""
import numpy as np
from crop_geometry import projected_head
from season_contract import require


def apply_views(actors, cameras, shots, camera_digest):
    review = actors["render_views"]
    require(review["camera_sha256"] == camera_digest and review.get("reviewer")
            and len(review.get("reason", "").strip()) >= 12 and review.get("views"),
            "Missing or stale camera review")
    alignment = np.asarray(cameras["scene_frame"]["world_to_blender"])
    inverse = np.linalg.inv(alignment)
    rotation = alignment[:3, :3] / np.linalg.norm(alignment[:3, 0])
    used = set()
    for view in review["views"]:
        cut = view["cut"]
        require(type(cut) is int and 0 <= cut < len(shots) and cut not in used
                and shots[cut]["key"] == view["shot"], "Wrong or duplicate camera cut")
        used.add(cut)
        eye = np.asarray(view["eye"], dtype=float)
        target = np.asarray(view["target"], dtype=float)
        require(eye.shape == target.shape == (3,) and np.isfinite([eye, target]).all()
                and np.linalg.norm((target-eye)[:2]) > .1, "Invalid static view")
        z = (target-eye) / np.linalg.norm(target-eye)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z]) @ rotation
        origin = (inverse @ np.r_[eye, 1])[:3]
        start = shots[cut]["lo"] - shots[0]["lo"]
        end = shots[cut]["hi"] - shots[0]["lo"] + 1
        for i in range(start, end):
            camera = cameras["frames"][i]
            old = np.asarray(camera["world_to_camera_rotation"])
            previous = np.asarray(camera["camera_center"])
            # Guard against applying this recovery to ordinary dialogue shots.
            require(abs((rotation @ old[2])[2]) > .65, "Expected a steep camera outlier")
            change = R.T @ old
            replacement = dict(camera, camera_center=origin.tolist(),
                               world_to_camera_rotation=R.tolist(),
                               world_to_camera_translation=(-R @ origin).tolist())
            for track in actors["tracks"]:
                f = track["frames"][i]
                before = projected_head(f, camera)
                for name in ("head_anchor_world", "proxy_center_world", "position_world",
                             "shoulder_world", "pelvis_world"):
                    if f.get(name) is not None:
                        f[name] = (origin + change @ (np.asarray(f[name]) - previous)).tolist()
                for name in ("head_rotation_world", "facing_world"):
                    if f.get(name) is not None:
                        f[name] = (change @ f[name]).tolist()
                # Match the projected head centre, keeping the proxy body vertical.
                up = np.asarray(f["proxy_up_world"])
                up = up / np.linalg.norm(up)
                axis = np.asarray(f["head_rotation_world"])[:, 2] if "head_rotation_world" in f else up
                radius = f["render_head_radius"]
                def offset(u):
                    return (2.08 - np.sqrt(1 + (1.08**2 - 1) * (axis @ u)**2)) * radius * u
                f["head_anchor_world"] = (np.asarray(f["head_anchor_world"]) +
                                          offset(up) - offset(change @ up)).tolist()
                f["animation_keyframe"] = True
                if before and f.get("observation_status") != "hold":
                    after = projected_head(f, replacement)
                    require(after and np.allclose(before, after, atol=.5, rtol=0),
                            "View correction changed projected head")
            cameras["frames"][i] = replacement
