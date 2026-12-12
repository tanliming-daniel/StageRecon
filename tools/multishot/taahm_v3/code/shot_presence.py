"""Use cut-local SAM evidence for visibility, retaining canonical IDs across cuts."""
from collections import defaultdict
import numpy as np
from crop_geometry import projected_head, place_head
from frame_exits import _translate


def plan(actors,cameras,shots,identity,association,review=None):
    review=review or {}
    ids={t['track_id'] for t in actors['tracks']}
    alias={int(a):int(b) for a,b in review.get('alias',{}).items()}
    assert all(a in ids and b in ids and b not in alias for a,b in alias.items())
    raw=defaultdict(set)
    linked=defaultdict(set)
    for e in identity:
        t=e['sequence_id']
        raw[t].add(e.get('sam_id',t))
        linked[e['shot'],t].add(e.get('sam_id',t))
    sam={t['track_id']:{f['frame_index']:f for f in t['frames'] if f.get('score',1)>=.75}
         for t in association['tracks']}
    w,h=[cameras['resolution'][k] for k in ('width','height')]
    result=[]
    for shot in shots:
        lo=shot['lo']-shots[0]['lo'];hi=shot['hi']-shots[0]['lo']+1
        owners={alias.get(t,t) for t in ids if linked[shot['key'],t]}
        assert len(owners)==sum(bool(linked[shot['key'],t]) for t in ids),'simultaneously observed actors cannot merge'
        for t in sorted(ids):
            src=linked[shot['key'],t]
            cid=alias.get(t,t)
            rec=dict(tid=t,id=cid,start=lo,end=hi,shot=shot['key'])
            result.append(rec)
            if not src and cid in owners:
                rec['drop']='other_view_of_same_actor'
                continue
            rows={i:f for j in (src or raw[t]) for i,f in sam.get(j,{}).items() if lo<=i<hi}
            if not rows:
                rec['drop']='no_current_observation'
                continue
            idx=sorted(rows)
            b=np.asarray([rows[i]['bbox_xyxy'] for i in idx])
            area=np.median([rows[i].get('area_pixels',1e10) for i in idx])/w/h
            height=np.median(b[:,3]-b[:,1])/h
            width=np.median(b[:,2]-b[:,0])/w
            left=np.mean(b[:,0]<=4)>.62
            right=np.mean(b[:,2]>=w-5)>.62
            override=review.get('shots',{}).get(str(shot['lo'])+'/'+str(t),{})
            if override.get('drop') or (height<.24 and area<.012) or (len(idx)<3 and hi-lo>=12):
                rec['drop']='fragment_or_background'
                continue
            if not src:
                # Recover only sustained partial bodies with an observable image edge.
                if not (left!=right and area>=.02 and height>=.36 and len(idx)>=6 and width<.36):
                    rec['drop']='insufficient_local_support'
                    continue
                rec['edge']='left' if left else 'right'
                rec['sam_id']=max(sorted(raw[t]),key=lambda j:sum(i in sam.get(j,{}) for i in idx))
                owners.add(cid)
            elif (left!=right and area<.052 and width<.16 and np.median(b[:,1])>.33*h
                  and height>.32 and len(idx)>=6):
                rec['edge']='left' if left else 'right'
            if 'edge' in rec:
                rec['boxes']=[[i,*rows[i]['bbox_xyxy']] for i in idx]
            # Never bridge a cut with a stale observation. Short intra-shot
            # dropouts and bounded occlusions keep their motion interpolation.
            if (idx[0]-lo>=8 and not override.get('keep_in')) or 'edge' in rec:
                rec['first']=idx[0]
            if (hi-1-idx[-1]>=8 and not override.get('keep_out')) or 'edge' in rec:
                rec['last']=idx[-1]
            if (src and not left and not right and area>.16 and len(idx)>=10
                    and np.median(b[:,1])>.006*h and np.std(b[:,1])<.065*h):
                rec['top']=float(np.median(b[:,1]))
    return dict(version=2,rows=result,alias=alias)


def _edge(fs,cams,row,w,h):
    arr=np.array(row['boxes'])
    side=row['edge']
    left=side=='left'
    low,high=int(arr[0,0]),int(arr[-1,0])
    spans=arr[:,3] if left else w-1-arr[:,1]
    ref=float(np.median(spans))
    top=float(np.median(arr[:,2]))
    # A full-height back at the frame edge and an isolated shoulder require
    # different caps. Keep the head outside the frame for shoulder-only crops.
    radius=float(np.clip(ref*.48,.068*w,.125*w))
    shoulder=top>.28*h
    cap=top+(.06*h if shoulder else 1.87*radius)
    center_y=cap-1.03*radius
    for i in range(low,high+1):
        f=fs[i];cam=cams[i]
        if np.min(abs(arr[:,0]-i))>4:
            f['render_absent']='unsupported_edge_gap'
            continue
        span=float(np.median(spans[abs(arr[:,0]-i)<=4]))
        span=min(span,max(1.4*ref,.08*w))
        offset=span-1.65*radius
        if shoulder:offset=min(offset,-1.05*radius)
        x=offset if left else w-1-offset
        f.pop('visible_shoulder_edge',None)
        if not place_head(f,cam,(x,center_y,radius),f['render_head_radius']):
            f['render_absent']='invalid_edge_depth'
            continue
        f['render_radius']=1.65*f['render_head_radius']
        f['position_source']='current_shot_edge_support'
        f['observation_status']='observed'
        f.pop('render_absent',None)


def apply(actors,cameras,policy):
    tracks={t['track_id']:t for t in actors['tracks']}
    cams=cameras['frames']
    w,h=[cameras['resolution'][k] for k in ('width','height')]
    groups=defaultdict(list)
    for rec in policy['rows']:
        groups[rec['id'],rec['start'],rec['end']].append(rec)
    kept=set()
    for (cid,l,r),choices in groups.items():
        live=[x for x in choices if not x.get('drop')]
        assert len(live)<=1
        dest=tracks[cid]['frames']
        if not live:
            for i in range(l,r):dest[i]['render_absent']=choices[0]['drop']
            continue
        kept.add(cid)
        row=live[0]
        if cid!=row['tid']:dest[l:r]=tracks[row['tid']]['frames'][l:r]
        if 'edge' in row:_edge(dest,cams,row,w,h)
        if 'top' in row:
            errors=[]
            for i in range(l,r,3):
                head=projected_head(dest[i],cams[i])
                if head:errors.append(head[1]-head[3]-row['top'])
            if errors and .095*h<np.median(errors)<.26*h and np.std(errors)<.06*h:
                dy=-float(np.median(errors))
                for i in range(l,r):
                    f=dest[i];cam=cams[i]
                    R=np.array(cam['world_to_camera_rotation'])
                    z=(R@f['head_anchor_world']+cam['world_to_camera_translation'])[2]
                    if z>.10:_translate(f,R[1]*dy*z/cam['intrinsics'][1][1])
        for i in range(l,r):
            if i<row.get('first',l) or i>row.get('last',r-1):
                dest[i]['render_absent']='outside_observed_interval'
    actors['tracks']=[t for t in actors['tracks'] if t['track_id'] in kept]
    return kept


def identity_rows(identity,policy):
    out=[]
    for r in policy['rows']:
        if r.get('drop'):continue
        entries=[x for x in identity if x['shot']==r['shot'] and x['sequence_id']==r['tid']]
        if not entries:
            entries=[dict(shot=r['shot'],sam_id=r['sam_id'],local=None,source='current_shot_edge_support')]
        for x in entries:
            row=dict(x,sequence_id=r['id'])
            if r['id']!=r['tid']:row['previous_id']=r['tid']
            out.append(row)
    return out
