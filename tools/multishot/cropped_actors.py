"""Refine partially visible proxies after identity reconciliation and before export."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from crop_geometry import corner_arc, place_head, projected_head


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def by_frame(data):
    result = defaultdict(dict)
    for track in data['tracks']:
        for row in track['frames']:
            result[row['frame_index']][track['track_id']] = row
    return result


def masks(path):
    data = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if data is None:
        raise OSError(f'Missing mask {path}')
    return data


def head_owner(head, people, occupied, head_id):
    ys,xs = np.nonzero(head)
    if len(xs) < 64:
        return None
    scores = sorted(((np.mean(person[ys,xs]>0), tid) for tid,person in people.items()), reverse=True)
    if not scores or scores[0][0]<.78 or len(scores)>1 and scores[0][0]-scores[1][0]<.12:
        return None
    owner = scores[0][1]
    occupied[owner].append((xs,ys,head,head_id))


def outline_error(ellipse, outline, width):
    if ellipse is None:return width
    x,y,rx,ry=ellipse
    errors=[]
    for row,left,right in outline:
        d=(row-y)/max(1.,ry)
        if abs(d)>1:
            errors.append(min(width,abs(row-y)-ry+(right-left)*.5))
            continue
        span=rx*np.sqrt(1-d*d)
        if left>2:errors.append(abs(left-(x-span)))
        if right<width-3:errors.append(abs(right-(x+span)))
    return np.mean(errors) if errors else width


def head_shape(xs,ys,head):
    h,w=head.shape
    left,right=xs.min()<=1,xs.max()>=w-2
    top,bottom=ys.min()<=1,ys.max()>=h-2
    if bottom or left and right:
        return None
    low,high=np.percentile(ys,[.4,99.6])
    height=high-low
    if height<14:
        return None
    side='left' if left else 'right' if right else ''
    lines=[]
    for y in np.linspace(low+1,high-2,24).astype(int):
        xx=np.flatnonzero(head[y])
        if len(xx)>3:
            lines.append((int(y),int(w-1-xx[0] if right else xx[-1])))
    if len(lines)<12:return None
    if top and side:
        return ('corner_'+side,dict(lines=lines,jaw=high))
    if not top and not side:
        return ('full',None)
    if side:
        radius=height/(2*1.066)
        inner=np.percentile([x for y,x in lines if low+.2*height<=y<=low+.8*height],85)
        cx=inner-radius
        return ('side_'+side,(w-1-cx if right else cx,(low+high)/2,radius))
    # A top-only crop still exposes the horizontal diameter unless only a
    # very thin chin fragment is in frame.
    lo,hi=np.percentile(xs,[.3,99.7])
    if high<.45*(hi-lo):return None
    radius=(hi-lo)/2
    return ('top',((lo+hi)/2,high-1.066*radius,radius))


def targets(kind, series, width):
    if kind.startswith('corner'):
        jaw=np.array([s['jaw'] for s in series])
        ref=np.median(jaw)
        # A detached neck fragment can lengthen just a few masks. Use the
        # consensus for a stable camera; track a sustained scale change locally.
        stable=np.median(abs(jaw-ref))<.055*ref
        height=[ref if stable else np.median(jaw[max(0,j-2):j+3]) for j in range(len(jaw))]
        shapes=[corner_arc(s['lines'],h) for s,h in zip(series,height)]
        radii=np.array([r[0] if r else np.nan for r in shapes])
        if np.isfinite(radii).sum()<max(3,.6*len(series)):return {}
        out={}
        for j,s in enumerate(series):
            local=radii[max(0,j-3):j+4]
            if not np.isfinite(local).any():continue
            r=np.nanmedian(radii) if stable else np.nanmedian(local)
            fit=corner_arc(s['lines'],height[j],r)
            if fit:
                r,x,y=fit
                out[j]=(width-1-x if kind.endswith('right') else x,y,r)
    else:
        out=dict(enumerate(series))
    return {j:np.median([out[k] for k in (j-1,j,j+1) if k in out],axis=0) for j in out}


def shoulder_rows(mask, box, level):
    h,w=mask.shape
    left,_,right,_=box
    if right-left>.25*w or (left<=2)==(right>=w-3):return None
    side='left' if left<=2 else 'right'
    lines=[]
    for y in np.rint(level+np.linspace(.02,.13,7)*h).astype(int):
        if not 0<=y<h:continue
        row=mask[y] if side=='left' else mask[y,::-1]
        xx=np.flatnonzero(row)
        if len(xx)<4 or xx[0]>2:continue
        # Follow the connected sleeve, not a separate raised hand.
        chunk=np.split(xx,np.flatnonzero(np.diff(xx)>2)+1)[0]
        if len(chunk)<4:continue
        edge=chunk[-1] if side=='left' else w-1-chunk[-1]
        lines.append([float(y)/h,float(edge)/w])
    return dict(side=side,rows=lines) if len(lines)>=4 else None


def refine(p, w, people_file, heads_file, extractor=None):
    actors=read(p/'actor_tracks.json')
    cameras=read(p/'camera_track.json')
    width,height=(cameras['resolution'][k] for k in ('width','height'))
    tracks={t['track_id']:t['frames'] for t in actors['tracks']}
    shots=read(p/'shots.json')
    audit=read(p/'identity.json')
    people=by_frame(read(people_file))
    body=read(w/'body.json')['rows']
    report=Counter()
    def near_edge(row):
        x,y,X,_=row['bbox_xyxy']
        return x<=2 or X>=width-3 or y<=2
    if not any(near_edge(r) for frame in people.values() for r in frame.values()):
        return actors,{'trigger_frames':0}
    if not heads_file.exists():
        subprocess.run([*extractor,'--frames-dir',str(w/'frames'),'--output-dir',str(heads_file.parent),
                        '--prompt','human head','--prob-threshold','0.5'],check=True)
    heads=by_frame(read(heads_file))
    reference=defaultdict(list)
    runs=[]
    for shot,start in zip(shots,itertools.accumulate([0]+[s['hi']-s['lo']+1 for s in shots])):
        end=start+shot['hi']-shot['lo']+1
        mapping={r.get('sam_id',r['sequence_id']):r['sequence_id'] for r in audit if r['shot']==shot['key']}
        shoulders={}
        for src in mapping:
            rows=[r for r in body if start<=r['frame']<end and r['track']==src and 'uv' in r]
            one=[]
            for r in rows:
                supported=np.asarray(r['support'][5:7])>0
                if supported.sum()==1:one.append((r['frame'],np.asarray(r['uv'][5:7])[supported][0,1]))
            if len(one)>=max(2,.65*len(rows)):shoulders[src]=np.asarray(sorted(one))
        measured=defaultdict(list)
        full_frames=defaultdict(set)
        votes=defaultdict(Counter)
        previous={}
        poses={(r['track'],r['frame']):r for r in body if 'uv' in r and start<=r['frame']<end}
        for i in range(start,end):
            detected={tid:masks(row['mask']) for tid,row in people[i].items()}
            occupied=defaultdict(list)
            for hid,row in heads[i].items():head_owner(masks(row['mask']),detected,occupied,hid)
            for src,tid in mapping.items():
                if src not in detected:continue
                item=tracks[tid][i]
                if src in shoulders:
                    keys=shoulders[src]
                    if np.min(abs(keys[:,0]-i))<=6:
                        edge=shoulder_rows(detected[src],people[i][src]['bbox_xyxy'],np.interp(i,keys[:,0],keys[:,1]))
                        if edge:
                            item['visible_shoulder_edge']=edge
                            report['shoulder_frames']+=1
                options=occupied[src]
                if not options:continue
                if len(options)>1:
                    pose=poses.get((src,i),{})
                    joints=[(int(x),int(y)) for (x,y),score in zip(pose.get('uv',[])[:5],pose.get('support',[])[:5])
                            if score>0 and 0<=x<width and 0<=y<height]
                    history=previous.get(src)
                    ranked=[]
                    for j,(_,_,mask,hid) in enumerate(options):
                        continuity=0.
                        if history and i-history[0]<=2:
                            now=mask[::6,::6]>0
                            continuity=np.count_nonzero(now & history[1])/max(1,np.count_nonzero(now | history[1]))
                        face=np.mean([mask[y,x]>0 for x,y in joints]) if joints else 0.
                        score=continuity+.35*face+.025*min(3,votes[src][hid])
                        ranked.append((score,j))
                    first,second=sorted(ranked,reverse=True)[:2]
                    if first[0]<.3 or first[0]-second[0]<.08:continue
                    options=[options[first[1]]]
                xs,ys,mask,hid=options[0]
                votes[src][hid]+=1
                shape=head_shape(xs,ys,mask)
                if not shape:continue
                previous[src]=(i,mask[::6,::6]>0)
                kind,obs=shape
                if kind=='full':
                    full_frames[tid].add(i)
                    if item.get('shoulder_observed') and item.get('observation_status')=='observed':
                        reference[tid].append(item['render_head_radius'])
                else:
                    outline=[]
                    for y in np.linspace(*np.percentile(ys,[4,72]),12).astype(int):
                        line=np.flatnonzero(mask[y])
                        if len(line)>3:outline.append((y,line[0],line[-1]))
                    if len(outline)>=6:measured[tid].append((i,kind,obs,outline))
        for tid,rows in measured.items():
            bridged=[]
            for row in rows:
                if bridged:
                    prev=bridged[-1]
                    if prev[1]==row[1] and 1<row[0]-prev[0]<=3:
                        owner=next(src for src,actor in mapping.items() if actor==tid)
                        for gap in range(prev[0]+1,row[0]):
                            if owner in people[gap] and near_edge(people[gap][owner]) and gap not in full_frames[tid]:
                                near=prev if gap-prev[0]<=row[0]-gap else row
                                bridged.append((gap,*near[1:]))
                bridged.append(row)
            for _,group in itertools.groupby(enumerate(bridged),key=lambda pair:(pair[1][0]-pair[0],pair[1][1])):
                segment=[r for _,r in group]
                if len(segment)>=3:runs.append((tid,segment,start,end))
                else:report['short_observations']+=len(segment)
    for tid,segment,start,end in runs:
        kind=segment[0][1]
        prior=reference[tid]
        size=float(np.median(prior)) if len(prior)>=3 else None
        solved=targets(kind,[r[2] for r in segment],width)
        if not solved:report['unresolved_frames']+=len(segment);continue
        old_errors=[]
        new_errors=[]
        for j,(x,y,radius) in solved.items():
            i,_,_,outline=segment[j]
            old_errors.append(outline_error(projected_head(tracks[tid][i],cameras['frames'][i]),outline,width))
            new_errors.append(outline_error((x,y,radius,1.066*radius),outline,width))
        old_err,new_err=np.median(old_errors),np.median(new_errors)
        min_gain=max(.004*width,.08*np.median([v[2] for v in solved.values()]))
        if old_err-new_err<min_gain or new_err>.8*old_err:
            report['kept_previous_fit']+=len(segment)
            continue
        for j,target in solved.items():
            i=segment[j][0]
            item=tracks[tid][i]
            cam=cameras['frames'][i]
            # Rejoin the ordinary track within the same shot as the actor
            # enters or exits. Camera cuts are allowed to change projection.
            ease=min(1.,(j+1)/7 if segment[0][0]>start else 1.,
                     (len(segment)-j)/7 if segment[-1][0]<end-1 else 1.)
            weight=ease*ease*(3-2*ease)
            prior_size=size
            if weight<1.:
                old=projected_head(item,cam)
                if old is not None:
                    target=weight*np.asarray(target)+(1-weight)*np.asarray(old[:3])
                    if size is not None:
                        prior_size=weight*size+(1-weight)*item['render_head_radius']
            if place_head(item,cam,target,prior_size):
                report[kind]+=1
                if size is None:report['kept_existing_depth']+=1
        report['unresolved_frames']+=len(segment)-len(solved)
    return actors,dict(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('package',type=Path)
    parser.add_argument('staging',type=Path)
    parser.add_argument('--sam',required=True)
    parser.add_argument('--extractor',required=True)
    args=parser.parse_args()
    p,w=args.package,args.staging
    actors,report=refine(p,w,w/'fullsam/person_tracks.json',w/'heads/person_tracks.json',[args.sam,args.extractor])
    save(p/'actor_tracks.json',actors)
    save(p/'crop_fit_report.json',report)
