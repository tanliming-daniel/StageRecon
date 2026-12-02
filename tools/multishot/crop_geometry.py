"""Project a centred 1.08:1 proxy head using the shot calibration."""
import numpy as np


def corner_arc(lines, lower, radius=None):
    # Work in units of visible height so thresholds also apply to distant actors.
    points = np.asarray(lines) / lower
    y, x = points[(points[:, 0] < .96)].T
    if len(x) < 6 or np.ptp(y) < .5:
        return None
    candidates = []
    for r in ([radius/lower] if radius else np.linspace(.55, 1.6, 55)):
        cy = np.linspace(-.5, .55, 107)
        radicand = r*r - ((y[None, :] - cy[:, None])/1.066)**2
        valid = radicand.min(axis=1) > 0
        if not valid.any():
            continue
        cy = cy[valid]
        centers = x - np.sqrt(radicand[valid])
        cx = np.median(centers, axis=1)
        bottom = cy + 1.066*np.sqrt(np.maximum(0, r*r - np.minimum(cx, 0)**2))
        error = np.mean(np.minimum(np.abs(centers-cx[:, None]), .08), axis=1) + .45*np.abs(bottom-1)
        j = np.argmin(error)
        candidates.append((error[j], r*lower, cx[j]*lower, cy[j]*lower))
    if not candidates:
        return None
    loss, radius, cx, cy = min(candidates)
    return (radius, cx, cy) if loss < .09 else None


def place_head(frame, cam, target, reference):
    x, y, radius = target
    R = np.asarray(cam['world_to_camera_rotation'])
    T = np.asarray(cam['world_to_camera_translation'])
    K = np.asarray(cam['intrinsics'])
    up = np.asarray(frame['proxy_up_world'])
    up = up/np.linalg.norm(up)
    rotation = frame.get('head_rotation_world')
    axis = np.asarray(rotation)[:, 2] if rotation is not None else up
    shape = np.eye(3) + (1.08**2-1)*np.outer(axis, axis)
    anchor = np.asarray(frame['head_anchor_world'])
    center_to_anchor = 2.08-np.sqrt(up @ shape @ up)
    old_radius = frame['render_head_radius']
    old_depth = (R @ (anchor-center_to_anchor*old_radius*up)+T)[2]
    if old_depth <= .05 or radius < 2:
        return False
    # Tangency of the two image-plane rays to the ellipsoid determines the
    # depth and centre from its left/right silhouette, including off-axis views.
    model = R @ shape @ R.T
    left, right = (x + np.array([-radius, radius])-K[0,2])/K[0,0]
    def support(direction):
        return np.sqrt(direction @ model @ direction)
    sl, sr = support(np.array([1.,0.,-left])), support(np.array([1.,0.,-right]))
    depth_per_radius = (sl+sr)/(right-left)
    size = reference if reference is not None else old_depth/depth_per_radius
    depth = size*depth_per_radius
    if not np.isfinite(depth) or depth <= .05:
        return False
    yy = (y-K[1,2])/K[1,1]
    # Exact vertical midpoint of the projected silhouette (perspective conic).
    v = yy*(depth*depth-size*size*model[2,2])/depth + size*size*model[1,2]/depth
    cc = [left*depth+size*sl, v, depth]
    new_anchor = R.T @ (cc-T) + center_to_anchor*size*up
    for key in ('proxy_center_world','position_world'):
        if key in frame:
            frame[key] = (np.asarray(frame[key])+new_anchor-anchor).tolist()
    frame.update(head_anchor_world=new_anchor.tolist(), render_head_radius=float(size),
                 render_radius=float(frame['render_radius']*depth/old_depth), animation_keyframe=True)
    return True


def projected_head(frame, cam):
    R=np.asarray(cam['world_to_camera_rotation'])
    K=np.asarray(cam['intrinsics'])
    u=np.asarray(frame['proxy_up_world'])
    u=u/np.linalg.norm(u)
    axis=np.asarray(frame['head_rotation_world'])[:,2] if 'head_rotation_world' in frame else u
    shape=np.eye(3)+(1.08**2-1)*np.outer(axis,axis)
    r=frame['render_head_radius']
    center=np.asarray(frame['head_anchor_world'])-(2.08-np.sqrt(u@shape@u))*r*u
    pos=R@center+cam['world_to_camera_translation']
    q=R@shape@R.T*r*r
    denom=pos[2]**2-q[2,2]
    if pos[2]<=0 or denom<=0:return None
    mid=(pos[:2]*pos[2]-q[:2,2])/denom
    square=mid**2-(pos[:2]**2-np.diag(q)[:2])/denom
    if min(square)<=0:return None
    focal=K.diagonal()[:2]
    return (*((mid*focal)+K[:2,2]),*(np.sqrt(square)*focal))
