"""Stabilize apparent proxy size within a single edge-cropped observation run."""
import itertools
import json
from pathlib import Path

import numpy as np

from crop_geometry import place_head, projected_head


def _estimate_center(rows, radius, y_prior, image_width):
    """Fit horizontal silhouette tangencies, ignoring flanks outside the image."""
    yy, left, right = rows.T
    candidates = np.linspace(y_prior-.48*radius, y_prior+.48*radius, 49)
    best = None
    for cy in candidates:
        norm = (yy-cy)/(1.066*radius)
        valid = (left >= 0) & (np.abs(norm) < .98)
        span = radius*np.sqrt(np.maximum(0.,1-norm**2))
        centers = np.r_[ (left+span)[valid & (left>2)], (right-span)[valid & (right<image_width-3)] ]
        if len(centers) < len(rows)*.65:continue
        cx = np.median(centers)
        # Penalize ignoring real rows and implausible vertical translations.
        cost = np.mean(np.minimum(abs(centers-cx), .20*radius))+.04*abs(cy-y_prior)+.12*radius*(1.-valid.mean())
        if best is None or cost<best[0]:best=(cost,cx,cy)
    return None if best is None else best[1:]


def _edge_loss(rows, ellipse, width):
    x,y,rx,ry=ellipse
    delta=(rows[:,0]-y)/ry
    span=rx*np.sqrt(np.maximum(0.,1.-delta**2))
    errors=[]
    for i,(_,l,r) in enumerate(rows):
        if l<0:continue
        if abs(delta[i])>=1.:
            errors.append(min(rx, (abs(delta[i])-1.)*ry+(r-l)*.5))
            continue
        if l>2:errors.append(abs(l-(x-span[i])))
        if r<width-3:errors.append(abs(r-(x+span[i])))
    return np.median(errors) if errors else np.inf


def stabilize_run(frames, cameras, indices, side, width, profiles):
    """Only change oscillations contradicted by a stable observed silhouette."""
    if len(indices)<9:return None
    current=[projected_head(frames[i],cameras[i]) for i in indices]
    if any(v is None for v in current):return None
    current=np.asarray(current)
    fx=np.asarray([cameras[i]['intrinsics'][0][0] for i in indices])
    zoom=fx/np.median(fx)
    radii=current[:,2]/zoom
    if np.percentile(radii,90)<1.17*np.percentile(radii,10):return None
    # A head which really reaches the frame top cannot have its crown far
    # below the frame. Require multiple independently usable anchor frames.
    top=current[:,1]-current[:,3]
    anchors=top<=.06*current[:,2]
    if anchors.sum()<4 or (~anchors).sum()<2:return None
    size=np.median(radii[anchors])
    center_y=np.median((current[:,1]/zoom)[anchors])
    if not .02*width<size<.32*width:return None
    ys=np.linspace(.04*size,min(center_y+.8*size,1.65*size),16)
    rows=[profiles(i,ys*z) for i,z in zip(indices,zoom)]
    if any(r is None for r in rows):return None
    # Confirm that fitting a common scale is appropriate. Screen translation
    # can be large; removing each profile's offset isolates shape change.
    inner=np.array([r[:,1 if side=='right' else 2] for r in rows])/zoom[:,None]
    if np.any(inner<0):return None
    centered=inner-np.median(inner,axis=1,keepdims=True)
    deviation=np.percentile(np.abs(centered-np.median(centered,axis=0)),90)
    if deviation>.15*size:return None
    widths=[]
    for r,z in zip(rows,zoom):
        whole=r[(r[:,1]>2)&(r[:,2]<width-3)]
        if len(whole)>=len(r)//2:
            widths.append(np.percentile(whole[:,2]-whole[:,1],90)/z)
    if len(widths)>=max(4,len(rows)//6):
        w10,w90=np.percentile(widths,[10,90])
        if w10<=0 or w90/w10>1.20:return None
        size=np.clip(np.median(widths)/2,.77*size,1.22*size)
    ref_y=center_y
    centers=[_estimate_center(r,size*z,ref_y*z,width) for r,z in zip(rows,zoom)]
    if any(v is None for v in centers):return None
    centers=np.asarray(centers)
    smoothed=np.array([np.median(centers[max(0,j-2):j+3],axis=0) for j in range(len(rows))])
    targets=[(x,y,size*z,1.066*size*z) for (x,y),z in zip(smoothed,zoom)]
    old=np.array([_edge_loss(r,v,width) for r,v in zip(rows,current)])
    new=np.array([_edge_loss(r,v,width) for r,v in zip(rows,targets)])
    if not np.isfinite(new).all() or np.mean(new)>.75*np.mean(old):return None
    physical=np.median([frames[i]['render_head_radius'] for i,anchor in zip(indices,anchors) if anchor])
    for i,target in zip(indices,targets):
        place_head(frames[i],cameras[i],target[:3],physical)
    return dict(first=int(indices[0]),last=int(indices[-1]),frames=len(indices),
                previous_radius_p10_p90=[float(v) for v in np.percentile(radii,[10,90])],
                fitted_radius_px=float(size),mean_edge_before_px=float(np.mean(old)),mean_edge_after_px=float(np.mean(new)))


def repair_scale(p,w):
    import cv2
    p,w=Path(p),Path(w)
    read=lambda f:json.loads(f.read_text())
    actors=read(p/'actor_tracks.json')
    cameras=read(p/'camera_track.json')
    width,height=(cameras['resolution'][k] for k in ('width','height'))
    raw={t['track_id']:{r['frame_index']:r for r in t['frames']} for t in read(w/'fullsam/person_tracks.json')['tracks']}
    by_id={t['track_id']:t['frames'] for t in actors['tracks']}
    audit=read(p/'identity.json');start=0;report=[]
    for shot in read(p/'shots.json'):
        stop=start+shot['hi']-shot['lo']+1
        for binding in (a for a in audit if a['shot']==shot['key']):
            tid=binding['sequence_id']
            track=raw.get(binding.get('sam_id',tid),{})
            def side(i):
                row=track.get(i)
                if not row:return None
                l,t,r,b=row['bbox_xyxy']
                if t>2 or b-t<.20*height or r-l>.60*width:return None
                if (l<=2)!=(r>=width-3):return 'left' if l<=2 else 'right'
                return None
            def profiles(i,ys):
                mask=cv2.imread(track[i]['mask'],cv2.IMREAD_GRAYSCALE)
                if mask is None:return None
                lines=[]
                for y in np.clip(np.rint(ys).astype(int),0,mask.shape[0]-1):
                    pixels=np.flatnonzero(mask[y])
                    lines.append([y,pixels[0],pixels[-1]] if len(pixels) else [y,-1,-1])
                return np.asarray(lines,dtype=float)
            for edge,group in itertools.groupby(range(start,stop),key=side):
                if not edge:continue
                result=stabilize_run(by_id[tid],cameras['frames'],list(group),edge,width,profiles)
                if result:report.append(dict(shot=shot['key'],actor=tid,**result))
        start=stop
    for name,value in [('actor_tracks.json',actors),('scale_stability_report.json',report)]:
        tmp=p/(name+'.tmp')
        tmp.write_text(json.dumps(value,allow_nan=False))
        tmp.replace(p/name)
    return report
