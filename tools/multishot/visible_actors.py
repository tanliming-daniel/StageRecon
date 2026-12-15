"""Reconcile persistent SAM detections and fit supported, fully visible heads in each shot."""
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from cropped_actors import by_frame, head_owner, read, save
from crop_geometry import place_head, projected_head


def has_body(row):
    support = np.array(row.get('support', []))
    return (len(support)>=13 and min(support[5],support[6],support[10])>1
            and np.isfinite(row['xyz']).all() and min(np.asarray(row['xyz'])[:7,2])>0)


def has_face(row):
    s=np.array(row.get('support',[]))
    return len(s)>=5 and s[0]>=0 and (s[:5]>=1).sum()>=3


def full_head(xs,ys,mask,person):
    h,w=mask.shape
    if min(xs.min(),ys.min())<=1 or xs.max()>=w-2 or ys.max()>=h-2:return None
    crown,bottom=np.percentile(ys,[.4,99])
    height=bottom-crown
    if height<14:return None
    spans=[]
    for y in np.linspace(crown+.16*height,crown+.58*height,9).astype(int):
        line=np.flatnonzero(mask[y])
        if len(line)<5:continue
        x=np.median(line)
        runs=np.split(np.flatnonzero(person[y]),np.flatnonzero(np.diff(np.flatnonzero(person[y]))>2)+1)
        run=next((r for r in runs if len(r) and r[0]<=x<=r[-1]),None)
        if run is not None and .72*len(line)<len(run)<1.65*len(line):line=run
        spans.append((line[0],line[-1]))
    if len(spans)<5:return None
    left,right=np.median(spans,axis=0)
    radius=(right-left)/2
    if radius<5 or not .5*radius<height<6*radius:return None
    return np.array([(left+right)/2,crown+1.066*radius,radius])


def observations(people, heads, rows, start, end):
    measured=defaultdict(dict)
    for i in range(start,end):
        masks={t:cv2.imread(r['mask'],0) for t,r in people[i].items()}
        if any(m is None for m in masks.values()):raise OSError('Missing SAM person mask')
        owned=defaultdict(list)
        for hid,r in heads[i].items():
            m=cv2.imread(r['mask'],0)
            if m is None:raise OSError(r['mask'])
            head_owner(m,masks,owned,hid)
        for tid,opts in owned.items():
            candidates=[]
            for xs,ys,m,_ in opts:
                target=full_head(xs,ys,m,masks[tid])
                if target is not None:candidates.append(target)
            if len(candidates)!=1:continue
            t=candidates[0]
            # Reject an isolated accessory far from the estimated facial joints.
            row=rows.get((tid,i))
            if row and has_face(row) and np.linalg.norm(np.median(np.asarray(row['uv'])[:5],axis=0)-t[:2])>1.8*t[2]:continue
            measured[tid][i]=t
    return measured


def segments(ids, max_gap):
    groups=[]
    for i in sorted(ids):
        if not groups or i-groups[-1][-1]>max_gap:groups.append([])
        groups[-1].append(i)
    return groups


def smoothed(targets, ids):
    # Filter only within the current contiguous observation run.
    keys=np.asarray(ids)
    values=np.stack([targets[i] for i in ids])
    filtered=np.stack([np.median(values[np.abs(keys-i)<=2],axis=0) for i in ids])
    for i in range(ids[0],ids[-1]+1):
        yield i,np.array([np.interp(i,keys,filtered[:,j]) for j in range(3)])


def torso_ratio(rows, measured, pframes):
    ratios=[]
    for i,row in rows.items():
        t=measured.get(i)
        if t is None or not has_body(row):continue
        sh=np.asarray(row['uv'])[5:7]
        mask=cv2.imread(pframes[i]['mask'],0)
        x,y=sh.mean(axis=0)
        yy=int(round(y))
        if not 0<=yy<len(mask):continue
        line=np.flatnonzero(mask[yy])
        runs=np.split(line,np.flatnonzero(np.diff(line)>2)+1)
        run=next((r for r in runs if len(r) and r[0]<=x<=r[-1]),None)
        if run is None or run[0]<2 or run[-1]>=mask.shape[1]-2:continue
        ratios.append(np.clip(len(run)/(2*t[2]),1.15,2.25))
    return (float(np.median(ratios)) if ratios else 1.65),len(ratios)


def recovered_rotations(rows,cams,indices):
    # Calibrate SAM 3D Body's rest frame from supported ears and nose, as in
    # omega_body_pose.head_track. Drive each key with the actual MHR rotation.
    keys=[]
    matrices=[]
    for i in sorted(rows):
        row=rows[i]
        if not has_face(row):continue
        face=np.asarray(row['xyz'])
        side=face[3]-face[4]; n=np.linalg.norm(side)
        if n<1.e-4:continue
        side/=n
        front=face[0]-(face[3]+face[4])/2
        front-=side*np.dot(side,front); n=np.linalg.norm(front)
        if n<1.e-4:continue
        front/=n
        basis=np.column_stack((front,side,np.cross(front,side)))
        matrices.append(np.asarray(row['head_rotation']).T@basis)
        keys.append(i)
    if not keys:return {}
    u,_,vt=np.linalg.svd(np.mean(matrices,axis=0))
    u[:,-1]*=np.linalg.det(u@vt)
    rest=u@vt
    matrices=[np.asarray(cams[i]['world_to_camera_rotation']).T @ rows[i]['head_rotation'] @ rest for i in keys]
    result={}
    for i in indices:
        j=int(np.searchsorted(keys,i))
        if j==0 or j==len(keys):result[i]=matrices[0 if j==0 else -1]
        else:
            left,right=matrices[j-1:j+1]
            axis_angle=cv2.Rodrigues(left.T@right)[0]
            phase=(i-keys[j-1])/(keys[j]-keys[j-1])
            result[i]=left@cv2.Rodrigues(axis_angle*phase)[0]
    return result


def metric_size(points, poses, cams, frames, units):
    incumbent=[]
    body=[]
    for i,row in poses.items():
        if i not in points or not has_body(row):continue
        cam=cams[i]
        rpx=points[i][2]
        focal=cam['intrinsics'][0][0]
        depth=float(np.median(np.asarray(row['xyz'])[:5,2]))*units
        size=rpx*depth/focal
        if .065*units<=size<=.175*units:body.append(size)
        if frames is None:continue
        item=frames[i]
        anchor=np.asarray(item['head_anchor_world'])-np.asarray(item['proxy_up_world'])*item['render_head_radius']
        z=(np.asarray(cam['world_to_camera_rotation'])@anchor+cam['world_to_camera_translation'])[2]
        implied=z*rpx/focal
        if .70*depth<z<1.43*depth and .065*units<implied<.175*units:
            incumbent.append(implied)
    if len(incumbent)>=3:return float(np.median(incumbent))
    return float(np.median(body)) if len(body)>=2 else .106*units


def bridge_visible_heads(points, poses, pframes, cams):
    """Fill incomplete head silhouettes only inside uninterrupted person observations."""
    paired=[i for i in points if i in poses and has_face(poses[i])]
    if len(paired)<3:return points
    def estimate(i):
        pose=poses[i]; uv=np.median(np.asarray(pose['uv'])[:5],axis=0)
        depth=np.median(np.asarray(pose['xyz'])[:5,2])
        return uv, cams[i]['intrinsics'][0][0]/depth
    ratios=[points[i][2]/estimate(i)[1] for i in paired]
    radius=float(np.median(ratios))
    good=[i for i,r in zip(paired,ratios) if .65*radius<r<1.45*radius]
    if len(good)<3:return points
    bias=np.median([(points[i][:2]-estimate(i)[0])/points[i][2] for i in good],axis=0)
    result={}
    for run in segments(pframes,1):
        facial={i:poses[i] for i in run if i in poses and has_face(poses[i])}
        if len(facial)<2:
            result.update((i,points[i]) for i in run if i in points)
            continue
        face_keys=np.array(sorted(facial))
        model=[]
        for i in face_keys:
            uv,scale=estimate(i);r=radius*scale
            model.append([*(uv+r*bias),r])
        model=np.array(model)
        predicted=np.stack([np.interp(run,face_keys,model[:,j]) for j in range(3)],axis=1)
        knots={}
        for i,m in zip(run,predicted):
            direct=points.get(i)
            if direct is not None and .59*m[2]<direct[2]<1.60*m[2] and np.linalg.norm(direct[:2]-m[:2])<1.35*m[2]:
                knots[i]=direct
            elif i in facial:
                knots[i]=m
        # Do not connect separate entrances or invent a long unsupported
        # trajectory. A short occluded face can interpolate in its own mask run.
        for ids in segments(knots,23):
            if len(ids)<2:continue
            data=np.stack([knots[i] for i in ids]);frames=range(ids[0],ids[-1]+1)
            coords=np.stack([np.interp(frames,ids,data[:,j]) for j in range(3)],axis=1)
            result.update(zip(frames,coords))
        # At the edge of an observed run, carry a nearby anchor along the
        # observed upper-body displacement until the person actually leaves.
        known=[i for i in run if i in result]
        if not known:continue
        for i in run:
            if i in result:continue
            k=min(known,key=lambda j:abs(j-i))
            if abs(i-k)>6:continue
            box=np.asarray(pframes[i]['bbox_xyxy']);other=np.asarray(pframes[k]['bbox_xyxy'])
            delta=box-other
            result[i]=result[k]+[np.mean(delta[[0,2]]),delta[1],0]
    return result


def make_frame(cam,i,head,depth,radius,height,up,rotation):
    R=np.asarray(cam['world_to_camera_rotation']);T=np.asarray(cam['world_to_camera_translation'])
    anchor=R.T@(np.linalg.solve(cam['intrinsics'],[*head[:2],1])*depth-T)
    center=anchor-.5*height*up
    return dict(frame_index=i,frame_name=cam['frame_name'],head_anchor_world=anchor.tolist(),
                proxy_center_world=center.tolist(),position_world=center.tolist(),proxy_up_world=up.tolist(),
                head_rotation_world=rotation.tolist(),facing_world=rotation[:,0].tolist(),
                animation_keyframe=True, render_head_radius=radius, render_radius=1.65*radius,
                body_height_world=height,render_height=height,observation_status='observed',
                position_source='sam_head_body_recovery',head_update='sam_body')


def recoverable(src, samples, observed, known_sets, body_keys):
    # Prove that the orphan and every incumbent were distinct simultaneous
    # people. An ambiguous non-overlapping fragment cannot create a new role.
    valid=set(samples)&set(observed)
    good=sorted(valid&set(body_keys))
    return (len(valid)>=12 and len(good)>=3 and good[-1]-good[0]>=9
            and all(len(valid&seen)>=4 for seen in known_sets))


def repair_visible(p,w):
    p,w=Path(p),Path(w)
    actors=read(p/'actor_tracks.json')
    cameras=read(p/'camera_track.json')
    cams=cameras['frames']
    shots=read(p/'shots.json'); audit=read(p/'identity.json')
    person_data=read(w/'fullsam/person_tracks.json')
    people=by_frame(person_data)
    targeted={t['track_id'] for t in person_data['tracks'] if t.get('source')=='targeted_sam3'}
    rows={(r['track'],r['frame']):r for r in read(w/'body.json')['rows'] if 'uv' in r}
    heads_path=w/'heads/person_tracks.json'
    if not heads_path.exists():
        return {'skipped':'head_masks_unavailable'}
    heads=by_frame(read(heads_path))
    tracks={t['track_id']:t for t in actors['tracks']}
    raw_map=defaultdict(set)
    for r in audit:raw_map[r.get('sam_id',r['sequence_id'])].add(r['sequence_id'])
    units=cameras['scene_frame']['units_per_meter']
    up=np.array(actors['proxy_convention']['up_world']); up/=np.linalg.norm(up)
    height=actors['proxy_convention']['height_world']
    new_frames=defaultdict(dict)
    report={'recovered':[],'fitted':[],'unresolved_orphans':[]}
    offset=0
    for shot in shots:
        start,end=offset,offset+shot['hi']-shot['lo']+1
        offset=end
        mapping={r.get('sam_id',r['sequence_id']):r['sequence_id'] for r in audit if r['shot']==shot['key']}
        aliases={raw for a in audit if a["shot"]==shot["key"]
                 for raw in a.get("association",{}).get("aliases",[])}
        measured=observations(people,heads,rows,start,end)
        present=defaultdict(dict)
        for i in range(start,end):
            for src,r in people[i].items():
                if r.get('score',0)>=.75:present[src][i]=r
        for src,pframes in sorted(present.items()):
            if src in aliases and src not in mapping:continue
            points=measured.get(src,{})
            poses={i:rows[src,i] for i in pframes if (src,i) in rows}
            supported={i for i,r in poses.items() if has_face(r) and has_body(r)}
            if src in targeted:
                # Directed re-segmentation in profile can lose one shoulder.
                # Require independent head masks and facial support at the same times.
                for i,r in poses.items():
                    if i not in points or not has_face(r) or max(r['support'][5:7])<3:continue
                    if not np.isfinite(r['xyz']).all() or min(np.asarray(r['xyz'])[:7,2])<=0:continue
                    if np.linalg.norm(np.median(np.asarray(r['uv'])[:5],axis=0)-points[i][:2])<1.35*points[i][2]:
                        supported.add(i)
            added=src not in mapping
            if added:
                existing=raw_map.get(src,set())
                if len(existing)>1 or existing&set(mapping.values()):continue
                known=([set(present[other]) for other in mapping] if not existing else [])
                if not recoverable(src,points,pframes,known,supported):
                    report['unresolved_orphans'].append([shot['key'],src]);continue
                # Co-presence only excludes roles actually observed in this
                # shot. For an unseen role also require simultaneous evidence
                # from elsewhere before introducing a distinct sequence ID.
                if not existing:
                    all_raw={i for i,frame in people.items() if src in frame}
                    if any(not any(len(all_raw&{i for i,frame in people.items() if r in frame})>=4
                                       for r,ids in raw_map.items() if old in ids)
                           for old in tracks):continue
                tid=next(iter(existing)) if existing else src
                if not existing and (tid in tracks or tid in new_frames):
                    tid=max([tid,*tracks,*new_frames])+1
                mapping[src]=tid; raw_map[src].add(tid)
                audit.append(dict(shot=shot['key'],local=None,sam_id=src,sequence_id=tid,
                                  source='fullsam_body_recovery'))
                report['recovered'].append(dict(shot=shot['key'],sam_id=src,track_id=tid,
                                         head_frames=len(points),body_keys=len(supported)))
            tid=mapping[src]
            if not points:continue
            is_new=tid not in tracks
            rotations=recovered_rotations(poses,cams,np.arange(start,end)) if is_new else {}
            ratio,torso_keys=torso_ratio(poses,points,pframes)
            size=metric_size(points,poses,cams,None if is_new else tracks[tid]['frames'],units)
            direct=points
            if len(points)>=max(6,.40*len(pframes)):
                points=bridge_visible_heads(points,poses,pframes,cams)
            for ids in segments(points,4):
                if len(ids)<3:continue
                before=[]
                if not is_new:
                    frames=tracks[tid]['frames']
                    for i in ids:
                        if i not in direct:continue
                        old=projected_head(frames[i],cams[i]);truth=direct[i]
                        before.append(max(np.linalg.norm(np.asarray(old[:2])-truth[:2]),abs(old[2]-truth[2]))/truth[2] if old else 10.)
                    gaps=[]
                    for i in ids:
                        if i in direct or i not in poses or not has_face(poses[i]):continue
                        old=projected_head(frames[i],cams[i]);truth=points[i]
                        if old is not None:gaps.append(np.linalg.norm(np.asarray(old[:2])-truth[:2])/truth[2])
                    needs_gap_repair=len(gaps)>=3 and np.median(gaps)>.85
                    if not needs_gap_repair and (not before or np.percentile(before,75)<.24):continue
                    # place_head preserves angular body width when changing
                    # depth. Override it only for a sustained, grossly wrong
                    # upper torso with independent two-shoulder observations.
                    body_ratios=[]
                    for i in ids:
                        if i not in poses or not has_body(poses[i]) or i not in direct:continue
                        prior=projected_head(frames[i],cams[i])
                        if prior is not None and frames[i]['render_head_radius']>0:
                            body_ratios.append(prior[2]*frames[i]['render_radius']/frames[i]['render_head_radius']/points[i][2])
                    wrong_torso=(torso_keys>=4 and len(body_ratios)>=4 and
                                 (np.median(body_ratios)>1.6*ratio or np.median(body_ratios)<.60*ratio))
                else:wrong_torso=True
                fitted=0
                for i,target in smoothed(points,ids):
                    if i not in pframes:continue
                    if is_new:
                        if i not in rotations:continue
                        depth=float(np.median(np.asarray(poses[min(supported,key=lambda k:abs(i-k))]['xyz'])[:5,2]))*units
                        frame=make_frame(cams[i],i,target,depth,size,height,up,rotations[i])
                    else:frame=tracks[tid]['frames'][i]
                    # A fixed physical head scale gives a camera-dependent
                    # depth without inheriting a failed monocular proxy depth.
                    if place_head(frame,cams[i],target,size):
                        if wrong_torso:frame['render_radius']=ratio*frame['render_head_radius']
                        frame['position_source']='visible_head_projection' if i in direct else 'calibrated_face_interpolation'
                        frame['observation_status']='observed' if i in direct else 'interpolated'
                        frame['bbox_xyxy']=pframes[i]['bbox_xyxy']
                        if is_new:new_frames[tid][i]=frame
                        fitted+=1
                report['fitted'].append(dict(shot=shot['key'],track_id=tid,frames=fitted))
            if added and is_new and not any(start<=i<end for i in new_frames.get(tid,{})):
                audit.pop()
                report['recovered'].pop()
                report['unresolved_orphans'].append([shot['key'],src])
                del mapping[src]
                if not new_frames.get(tid):raw_map[src].discard(tid)
    for tid,observed in new_frames.items():
        known=sorted(observed)
        all_frames=[]
        for i,cam in enumerate(cams):
            if i in observed: item=observed[i]
            else:
                anchor=known[max(0,np.searchsorted(known,i)-1)]
                item=dict(observed[anchor],frame_index=i,frame_name=cam['frame_name'],
                          position_source='cross_shot_world_hold',observation_status='hold')
                item.pop('bbox_xyxy',None)
            all_frames.append(item)
        actors['tracks'].append(dict(track_id=tid,first_frame=0,last_frame=len(cams)-1,frame_count=len(cams),
                                     proxy_radius_world=.20,proxy_head_radius_world=.11,frames=all_frames))
    save(p/'actor_tracks.json',actors)
    save(p/'identity.json',audit)
    save(p/'visible_actor_report.json',report)
    return report

if __name__=='__main__':
    print(repair_visible(*sys.argv[1:]))
