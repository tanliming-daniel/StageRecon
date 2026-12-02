"""Evidence and fixed render-only length for a lower body clipped by the image."""
import numpy as np


def attach_lower_evidence(staging, actors, cameras, audit, shots):
    """Append compact mask measurements to the existing furniture evidence."""
    import json
    from pathlib import Path
    import cv2
    from crop_geometry import projected_head
    tracks=[t for t in actors['tracks'] if t.get('furniture_occlusion_samples')]
    if not tracks:return
    manifest=json.loads((Path(staging)/'fullsam/person_tracks.json').read_text())
    masks={t['track_id']:{r['frame_index']:r for r in t['frames']} for t in manifest['tracks']}
    starts=np.cumsum([0]+[s['hi']-s['lo']+1 for s in shots])
    for t in tracks:
        for seg in t['furniture_occlusion_samples']:
            shot=shots[list(starts).index(seg['start'])]
            source=next((r.get('sam_id',r['sequence_id']) for r in audit
                         if r['shot']==shot['key'] and r['sequence_id']==t['track_id']),None)
            if source is None:continue
            rows=[]
            for i in range(seg['start'],seg['end'],3):
                entry=masks[source].get(i)
                if not entry:continue
                head=projected_head(t['frames'][i],cameras['frames'][i])
                if head is None:continue
                mask=cv2.imread(entry['mask'],cv2.IMREAD_GRAYSCALE)
                if mask is None:raise OSError(entry['mask'])
                result=lower_silhouette(mask,head)
                if result is None:continue
                if result['kind']=='possible_foot':
                    h,w=mask.shape
                    x,y=round(result['x']*w),round(result['y']*h)
                    strip=np.s_[y+1:min(h,y+1+max(3,h//50)),max(0,x-w//80):min(w,x+w//80+1)]
                    # A foreground character can cover the lower part as well.
                    occluded=False
                    for other,items in masks.items():
                        if other==source or i not in items:continue
                        other_mask=cv2.imread(items[i]['mask'],cv2.IMREAD_GRAYSCALE)
                        if other_mask is not None and (other_mask[strip]>0).mean()>.6:
                            occluded=True;break
                    if occluded:continue
                rows.append(dict(i=i,**result))
            seg['lower_samples']=rows


def lower_silhouette(mask, head):
    """Sample the head-associated connected component below the torso centre."""
    import cv2
    x,y,rx,ry=head
    h,w=mask.shape
    if not (rx>2 and 0<x<w and 0<y<h):return None
    count,labels,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8))
    box=labels[max(0,int(y-.45*ry)):min(h,int(y+.65*ry)+1),
               max(0,int(x-.55*rx)):min(w,int(x+.55*rx)+1)]
    ids=box[box>0]
    if not len(ids) or len(ids)<.45*box.size:return None
    k=int(np.bincount(ids).argmax())
    left,top,width,height,area=stats[k]
    if height<6.0*ry or area<15*rx*ry:return None
    lower=labels[int(top+.60*height):top+height,left:left+width]==k
    # A single hand touching the border cannot qualify a torso. Require a
    # continuous broad lower section with support close to the torso axis.
    support=[]
    for line in lower[::max(1,h//80)]:
        xx=np.flatnonzero(line)+left
        support.append(np.count_nonzero(abs(xx-x)<1.7*rx))
    if not support or np.percentile(support,15)<.38*rx:return None
    bottom=top+height-1
    strip=labels[max(top,bottom-max(2,h//120)):bottom+1,left:left+width]==k
    xx=np.flatnonzero(np.mean(strip,axis=0)>.65)+left
    if not len(xx):return None
    central=xx[abs(xx-x)<1.7*rx]
    if bottom>=h-2 and len(central)>=.42*rx:
        return dict(kind='clipped',x=float(np.median(central)/w),y=1.)
    if bottom<h-4 and height>8.5*ry:
        # Candidate foot, unless the set geometry or another foreground
        # person actually covers it. The scene pass checks the surface below.
        return dict(kind='possible_foot',x=float(np.median(xx)/w),y=float(bottom/h))
    return None


def fixed_lower_length(frames,cams,segment,make_query,width,height):
    """Only after an accepted shot depth gain. Return a diagnostic and no data edits."""
    rows=segment.get('lower_samples',[])
    clips=[r for r in rows if r['kind']=='clipped']
    if len(clips)<3 or clips[-1]['i']-clips[0]['i']<8:return None
    old_height=float(np.median([frames[r['i']]['render_height'] for r in rows]))
    required=[]
    grounded=[]
    for row in rows:
        i=row['i'];f=frames[i];cam=cams[i]
        R=np.asarray(cam['world_to_camera_rotation']);K=np.asarray(cam['intrinsics'])
        up=R@np.asarray(f['proxy_up_world'])
        a=R@np.asarray(f['head_anchor_world'])+cam['world_to_camera_translation']
        if row['kind']=='clipped':
            slope=(height+2-K[1,2])/K[1,1]
            if abs(up[1]-slope*up[2])>.15:
                length=(a[1]-slope*a[2])/(up[1]-slope*up[2])
                if 0<length<2.2*old_height:required.append(float(length))
        elif row['kind']=='possible_foot':
            q=make_query(cam)
            for dy in (.012,.03):
                hit=q(row['x']*width,min(height-1,(row['y']+dy)*height))
                if not hit:continue
                name=hit[0].name.casefold()
                if ('floor' in name or 'ground' in name or '地面' in name) and hit[2]>.65:
                    grounded.append(i);break
    if not required:return None
    proposed=float(np.percentile(required,90))
    result=dict(physical_height=old_height,bottom_clip_samples=len(required),
                visible_foot_candidates=grounded,requested_length=proposed)
    if grounded or not 1.025*old_height<proposed<1.65*old_height:return result
    result['render_length']=proposed
    for i in range(segment['start'],segment['end']):
        frames[i]['render_lower_extent']=proposed
    return result
