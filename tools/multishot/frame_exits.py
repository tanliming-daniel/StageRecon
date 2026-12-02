"""Place persistent actor geometry during observed exits and returns within a cut."""
from collections import defaultdict

import numpy as np


def _proxy(frame, camera):
    """Camera-space solid cylinder and a sphere enclosing the head and eye band."""
    rotation = np.asarray(camera["world_to_camera_rotation"])
    translation = np.asarray(camera["world_to_camera_translation"])
    up = rotation @ np.asarray(frame["proxy_up_world"])
    up /= np.linalg.norm(up)
    top = rotation @ np.asarray(frame["head_anchor_world"]) + translation
    r = frame["render_head_radius"]
    cap = top - 2*r*up
    base = cap - max(.02, frame["render_height"]-2*r)*up
    # The render head has aspect 1.08 and its stripe is at radius 1.012.
    # Its centre lies 1.00 to 1.10 head radii below the original anchor.
    return base, cap, up, frame["render_radius"], top-1.05*r*up, 1.16*r


def _support(solid, normal):
    base, cap, up, radius, center, head_bound = solid
    disk = radius*np.sqrt(max(0., normal@normal - (normal@up)**2))
    return max(max(normal@base, normal@cap) + disk,
               normal@center + head_bound*np.linalg.norm(normal))


def _translate(frame, delta):
    for key in ("head_anchor_world", "proxy_center_world", "position_world",
                "shoulder_world", "pelvis_world"):
        if frame.get(key) is not None:
            frame[key] = (np.asarray(frame[key]) + delta).tolist()
    for key in ("proxy_bbox_3d", "bbox_3d"):
        box = frame.get(key)
        if isinstance(box, dict):
            box = frame[key] = dict(box)
            for name in ("center_world","aabb_min_world","aabb_max_world"):
                if name in box: box[name] = (np.asarray(box[name])+delta).tolist()
    frame["animation_keyframe"] = True


def _place_edge(frame, cam, width, side, extent, weight=1., outside=False):
    """Place the solid's inner edge at (or beyond) the requested pixel plane."""
    K = cam["intrinsics"]
    sign = 1 if side=="left" else -1
    x = extent if side=="left" else width-1-extent
    plane = sign*np.array([1.,K[0][1]/K[0][0],(K[0][2]-x)/K[0][0]])
    geometry = _proxy(frame,cam)
    if _support(geometry,np.array([0.,0.,1.])) <= 0:
        return
    excess = _support(geometry,plane)
    if outside and excess <= 0:return
    direction = np.asarray(cam["world_to_camera_rotation"])[0]
    _translate(frame, -sign*excess*weight*direction)


def _edge_run(boxes, first, step, width, side):
    i=first
    run=[]
    while i in boxes:
        x0,_,x1,_=boxes[i]
        border=x0 if side=="left" else width-1-x1
        if border>max(3,.004*width):break
        run.append(i)
        i+=step
    return run


def _extent(box, width, side):
    return box[2] if side=="left" else width-1-box[0]


def _gap(frames,cams,boxes,before,after,width,side,shot_lo,shot_hi):
    outgoing=_edge_run(boxes,before,-1,width,side)
    incoming=_edge_run(boxes,after,1,width,side)
    if min(len(outgoing),len(incoming))<3:return False
    # A nearby occluder can also interrupt SAM. Require opposite slopes:
    # shrinking to a thin edge strip, then expanding away from that same edge.
    speeds=[]
    for run in (outgoing,incoming):
        window=run[:8]
        spans=[_extent(boxes[i],width,side) for i in window]
        speed=float(np.median(np.diff(spans)))
        if spans[0]>.16*width or speed<.001*width or spans[-1]-spans[0]<.01*width:
            return False
        speeds.append(speed)
    for run,step in ((outgoing,-1),(incoming,1)):
        for i in run:
            _place_edge(frames[i],cams[i],width,side,_extent(boxes[i],width,side))
        last=run[-1]
        # Join the existing observed trajectory on the inside. Correct only a
        # few adjacent observed frames, and never extend across a cut.
        for n in range(1,7):
            i=last+step*n
            if not shot_lo<=i<shot_hi or i not in boxes:break
            w=(1-n/7)**2*(1+2*n/7)
            _place_edge(frames[i],cams[i],width,side,_extent(boxes[i],width,side),weight=w)
    start=np.asarray(frames[before]["head_anchor_world"])
    end=np.asarray(frames[after]["head_anchor_world"])
    for i in range(before+1,after):
        t=(i-before)/(after-before)
        f=frames[i]
        anchor=(1-t)*start+t*end
        _translate(f,anchor-np.asarray(f["head_anchor_world"]))
        clearance=min(.08*width,speeds[0]*(i-before),speeds[1]*(after-i))
        _place_edge(f,cams[i],width,side,-max(2.,clearance),outside=True)
        f["observation_status"]="out_of_frame"
        f["position_source"]="observed_edge_exit_and_return"
    return True


def resolve_frame_exits(actors,cameras,shots,identity,association):
    """Update translations in place. Return detected gaps and held-shot review flags."""
    width=cameras["resolution"]["width"]
    height=cameras["resolution"]["height"]
    cams=cameras["frames"]
    tracks={t["track_id"]:t["frames"] for t in actors["tracks"]}
    observations={t["track_id"]:{f["frame_index"]:f["bbox_xyxy"] for f in t["frames"]
                                 if "bbox_xyxy" in f and f.get("score",1)>=.75}
                  for t in association["tracks"]}
    report={"exits":[],"unobserved_shots_in_frustum":[]}
    start=0
    for shot in shots:
        end=start+shot["hi"]-shot["lo"]+1
        by_actor=defaultdict(dict)
        for entry in identity:
            if entry["shot"]!=shot["key"]:continue
            tid=entry["sequence_id"]
            src=entry.get("sam_id",tid)
            by_actor[tid].update({i:b for i,b in observations.get(src,{}).items() if start<=i<end})
        for tid,frames in tracks.items():
            boxes=by_actor.get(tid,{})
            ordered=sorted(boxes)
            for a,b in zip(ordered,ordered[1:]):
                if b-a<4:continue
                for side in ("left","right"):
                    if _gap(frames,cams,boxes,a,b,width,side,start,end):
                        report["exits"].append(dict(track=tid,shot=shot["key"],side=side,
                                                    first_missing=a+1,last_missing=b-1))
                        break
            if ordered:continue
            # No within-shot boundary evidence. Keep the world hold and report
            # possible visible geometry to review (occlusion is not known here).
            visible=[]
            for i in range(start,end):
                solid=_proxy(frames[i],cams[i])
                k=cams[i]["intrinsics"]
                planes=((0,0,1),(k[0][0],k[0][1],k[0][2]),
                        (-k[0][0],-k[0][1],width-1-k[0][2]),
                        (0,k[1][1],k[1][2]),(0,-k[1][1],height-1-k[1][2]))
                if all(_support(solid,np.asarray(n))>=0 for n in planes):visible.append(i)
            if visible:
                report["unobserved_shots_in_frustum"].append(dict(track=tid,shot=shot["key"],
                         frames=len(visible),first=visible[0],last=visible[-1]))
        start=end
    return report
