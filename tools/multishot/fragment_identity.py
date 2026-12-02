"""Resolve disjoint SAM fragments within one continuous sequence, before pose padding."""
from itertools import combinations
import cv2
import numpy as np

MIN_SCORE = .88
MIN_MARGIN = .06

def descriptor(frame, mask, box):
    x,y,right,bottom=map(int,box)
    width,height=right-x+1,bottom-y+1
    # Central garment region from the lower chest down. Exclude mask edges,
    # background, and skin from profiles in tight close-ups.
    if min(width,height)<28:return None
    ys=slice(y+int(.57*height),y+int(.91*height))
    xs=slice(x+int(.17*width),x+int(.83*width))
    roi=frame[ys,xs]
    inside=mask[ys,xs]>0
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    skin=(hsv[:,:,0]<19)&(hsv[:,:,1]>38)&(hsv[:,:,2]>80)
    inside &= ~skin
    if inside.sum()<max(150,.12*inside.size):return None
    lab=cv2.cvtColor(roi,cv2.COLOR_BGR2LAB)[inside].astype('float32')
    # Smooth chroma bins to tolerate exposure and mild white-balance changes.
    chrom=np.histogram2d(lab[:,1],lab[:,2],bins=32,range=((0,256),(0,256)))[0]
    chrom=cv2.GaussianBlur(chrom,(3,3),.65);chrom/=chrom.sum()
    lum=np.histogram(lab[:,0],bins=16,range=(0,256))[0].astype(float)
    lum=np.convolve(lum,[.2,.6,.2],mode='same');lum/=lum.sum()
    return np.sqrt(chrom).ravel(),np.sqrt(lum),np.median(lab,axis=0)

def similarity(a,b):
    delta=np.linalg.norm(a[2][1:]-b[2][1:])
    return float(.48*(a[0]@b[0])+.30*(a[1]@b[1])+.22*np.exp(-delta/16))

def inspect(tracks,sam,shots,images):
    cuts=np.cumsum([0]+[s['hi']-s['lo']+1 for s in shots])
    views={}
    for tid,poses in tracks.items():
        views[tid]=[]
        for start,end in zip(cuts,cuts[1:]):
            seen=sorted(set(poses)&set(sam.get(tid,{}))&set(range(start,end)))
            if len(seen)<3:continue
            features=[]
            for j in np.linspace(0,len(seen)-1,min(9,len(seen)),dtype=int):
                row=sam[tid][seen[j]]
                if row.get('score',0)<.75:continue
                img=cv2.imread(str(images/row['frame_name']))
                mask=cv2.imread(row['mask'],0)
                if img is None or mask is None:continue
                desc=descriptor(img,mask,row['bbox_xyxy'])
                if desc is not None:features.append(desc)
            if len(features)>=3:views[tid].append(features)
    scores={};audit=[]
    for a,b in combinations(sorted(tracks),2):
        if set(sam.get(a,{}))&set(sam.get(b,{})):
            audit.append(dict(pair=[a,b],reason='simultaneous_observations'));continue
        if tracks[a].keys() & tracks[b].keys():
            audit.append(dict(pair=[a,b],reason='overlapping_shot_poses'));continue
        candidates=[np.median([similarity(x,y) for x in left for y in right])
                    for left in views[a] for right in views[b]]
        if not candidates:continue
        scores[a,b]=float(max(candidates))
        audit.append(dict(pair=[a,b],score=scores[a,b]))
    groups={tid:{tid} for tid in tracks}
    for (a,b),score in sorted(scores.items(),key=lambda e:-e[1]):
        if score<MIN_SCORE:break
        ga=next(k for k,v in groups.items() if a in v)
        gb=next(k for k,v in groups.items() if b in v)
        if ga==gb:continue
        others=[s for pair,s in scores.items() if pair!=(a,b) and (a in pair or b in pair)]
        if others and score-max(others)<MIN_MARGIN:continue
        if all(scores.get(tuple(sorted((u,v))),0)>=MIN_SCORE for u in groups[ga] for v in groups[gb]):
            groups[min(ga,gb)].update(groups.pop(max(ga,gb)))
    mapping={i:k for k,g in groups.items() for i in g}
    return mapping,dict(method='masked_garment_v1',threshold=MIN_SCORE,margin=MIN_MARGIN,
                        mapping=mapping,comparisons=audit)
def reconcile(tracks,sam,shots,images,audit):
    mapping,report=inspect(tracks,sam,shots,images)
    merged={}
    for source,frames in tracks.items():
        dest=merged.setdefault(mapping[source],{})
        assert not (dest.keys() & frames.keys())
        dest.update(frames)
    for record in audit:
        raw=record['sequence_id']
        record['sam_id']=raw
        record['sequence_id']=mapping[raw]
    return merged,report
