import sys,json,copy
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from queue_helpers import read,save
p,w=map(Path,sys.argv[1:])
shots=read(p/'shots.json')
cams=read(p/'camera_track.json')
n=len(cams['frames'])
sam={t['track_id']:{f['frame_index']:f for f in t['frames']} for t in read(w/'fullsam/person_tracks.json')['tracks']}
obs={(r['track'],r['frame']):r for r in read(w/'body.json')['rows'] if 'uv' in r}
def iou(a,b):
    a,b=np.array(a),np.array(b)
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return overlap/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap)
def smooth(keys,values,ids):
    values=np.asarray(values)
    median=[np.median(values[max(0,i-1):i+2],axis=0) for i in range(len(keys))]
    return np.array([np.interp(ids,keys,np.array(median)[:,j]) for j in range(values.shape[1])]).T
tracks=defaultdict(dict); audit=[]; offset=0
for shot in shots:
    bundle=Path(shot['bundle'])
    actors=read(bundle/'actor_tracks.json')
    if offset==0: merged=copy.deepcopy(actors);merged['tracks']=[]
    length=shot['hi']-shot['lo']+1
    locals_=[t for t in actors['tracks'] if t.get('proxy_quality',{}).get('eligible',True)]
    ids=[tid for tid,rows in sam.items() if any(offset<=i<offset+length for i in rows)]
    coverage=np.zeros((len(locals_),len(ids)))
    scores=np.zeros((len(locals_),len(ids)))
    for j,t in enumerate(locals_):
        for k,tid in enumerate(ids):
            observations=[(f,sam[tid][offset+f['frame_index']]) for f in t['frames'] if 'bbox_xyxy' in f and offset+f['frame_index'] in sam[tid]]
            # A sparse, scattered fragment can have almost perfect bbox IoU.
            # Weigh association by support over the entire local track.
            observations=[(f,g) for f,g in observations if g.get('score',1)>=.65 and
                g['area_pixels']>max(240,.035*(g['bbox_xyxy'][2]-g['bbox_xyxy'][0])*(g['bbox_xyxy'][3]-g['bbox_xyxy'][1]))]
            count=sum(f.get('bbox_xyxy') is not None for f in t['frames'])
            if len(observations)<min(3,max(count,1)):continue
            vals=[iou(f['bbox_xyxy'],g['bbox_xyxy']) for f,g in observations]
            coverage[j,k]=sum(x>=.35 for x in vals)/max(1,count)
            scores[j,k]=np.median(vals)*(.4+.6*coverage[j,k])
    matches=dict(zip(*linear_sum_assignment(-scores))) if scores.size else {}
    for j,t in enumerate(locals_):
        k=matches.get(j)
        if k is None or scores[j,k]<.35 or coverage[j,k]<.52 or any(scores[j,other]>scores[j,k]-.08 for other in range(len(ids)) if other!=k):
            raise ValueError(f"Ambiguous identity in {shot['key']}, actor {t['track_id']}, IoU {scores[j].tolist()}")
        tid=ids[k]
        audit.append(dict(shot=shot['key'],local=t['track_id'],sequence_id=tid,iou=round(scores[j,k]/(.4+.6*coverage[j,k]),3),coverage=round(coverage[j,k],3)))
        radius=t.get('proxy_radius_world',actors['proxy_convention']['radius_world'])
        hr=t.get('proxy_head_radius_world',min(.07*actors['proxy_convention']['height_world'],.8*radius))
        up=np.asarray(actors['proxy_convention']['up_world'])
        samples=[];indices=[]
        for i in range(length):
            absolute=offset+i
            r=obs.get((tid,absolute))
            if r is None:continue
            y=r.get('outer_shoulder_y')
            if y is None:y=r.get('shoulder_contour_y')
            if y is None or min(r['support'][5:7]) < -3:continue
            uv=np.asarray(r['uv']); xyz=np.asarray(r['xyz']);K=np.asarray(cams['frames'][absolute]['intrinsics'])
            z=np.mean(xyz[[5,6],2])*cams['scene_frame']['units_per_meter']
            expected=.215*K[0,0]/z
            mask=cv2.imread(sam[tid][absolute]['mask'],0)
            h,ww=mask.shape; x0,y0,bw,bh=r['bbox']
            width=expected
            # Width of the upper silhouette, constrained by metric body depth.
            if y0>1 and y-y0>expected*.6:
                widths=[]
                for yy in np.linspace(y0+.32*(y-y0),y0+.6*(y-y0),7):
                    xx=np.flatnonzero(mask[int(np.clip(yy,0,h-1))])
                    if len(xx) and xx[0]>0 and xx[-1]<ww-1: widths.append(xx[-1]-xx[0]+1)
                if widths:width=float(np.clip(np.median(widths),.65*expected,1.6*expected))
            sx=uv[[5,6],0].mean()
            if not (0<=y<h and 0<=sx<ww and width>2 and z>0):continue
            samples.append([sx,y-.03*width,z,width]);indices.append(i)
        fitted=smooth(indices,samples,np.arange(length)) if samples else None
        for f in t['frames']:
            i=f['frame_index'];absolute=offset+i
            item=copy.deepcopy(f);cam=cams['frames'][absolute]
            R=np.array(cam['world_to_camera_rotation']);T=np.array(cam['world_to_camera_translation']);K=np.array(cam['intrinsics'])
            top=np.asarray(f['head_anchor_world'])
            old_sh=top-2*hr*up
            old_z=(R@old_sh+T)[2]
            if fitted is not None:
                x,y,body_z,px=fitted[i]
                # Keep scene depth for normal shots and seated actors. A gross
                # depth mismatch in a cropped close-up can use metric body depth.
                clipped_closeup=px>.12*cams['resolution']['width'] and not t.get('seat_contact')
                z=body_z if old_z<=.1 or (clipped_closeup and not .60<old_z/body_z<1.65) else old_z
                sh=R.T@(np.linalg.solve(K,[x,y,1])*z-T)
                new_hr=.5*px*z/K[0,0]
                new_rad=radius*z/max(.1,old_z)
            else:
                new_hr=hr;new_rad=radius;sh=old_sh+.06*hr*up
            # The importer seats the head above a cap two head radii below the anchor.
            item.update(head_anchor_world=(sh+2*new_hr*up).tolist(),animation_keyframe=True,frame_index=absolute,frame_name=cam['frame_name'],render_radius=float(new_rad),render_head_radius=float(new_hr),render_height=float(f.get('body_height_world',actors['proxy_convention']['height_world'])))
            tracks[tid][absolute]=item
    offset+=length
from fragment_identity import reconcile
tracks,report=reconcile(tracks,sam,shots,w/'frames',audit)
save(p/'identity_check.json',report)
for tid,frames in sorted(tracks.items()):
    known=sorted(frames)
    # Missing an entire shot: freeze the closest preceding world pose, or the first known pose.
    last=frames[known[0]]
    all_frames=[]
    for i in range(n):
        if i in frames:last=frames[i]
        item=dict(last,frame_index=i,frame_name=cams['frames'][i]['frame_name'])
        if i not in frames:item.update(observation_status='hold',position_source='cross_shot_world_hold')
        all_frames.append(item)
    merged['tracks'].append(dict(track_id=tid,first_frame=0,last_frame=n-1,frame_count=n,proxy_radius_world=.20,proxy_head_radius_world=.11,frames=all_frames))
save(p/'identity.json',audit);save(p/'actor_tracks.json',merged)
