"""Check actual decoded output for blank frames and sustained head coverage loss."""
import json,cv2,numpy as np,colorsys
from crop_geometry import projected_head
from stable import runs
def check(w):
    read=lambda name:json.loads((w/name).read_bytes())
    a=read('motion_actor_tracks.json');c=read('camera_track.json')
    report=read('quality.json')
    cap=cv2.VideoCapture(str(w/'preview.mp4'));cv2.setNumThreads(1)
    palette=[(.9,.2,.18),(.18,.65,.95),(.2,.82,.34),(.96,.62,.12),(.65,.30,.92),(.15,.82,.76),(.96,.33,.64),(.42,.30,.12),(.67,.88,.12),(.22,.26,.90)]
    failures={};blank=[];checked=0;misses=0
    for i,cam in enumerate(c['frames']):
        ok,im=cap.read()
        if not ok:raise ValueError(('decode',i))
        if im[::8,::8].astype(float).std((0,1)).max()<6:blank.append(i)
        scale=im.shape[1]/c['resolution']['width']
        for t in a['tracks']:
            tid=t['track_id'];f=t['frames'][i]
            if f.get('render_absent') or f.get('mask_fill',1)<.16:continue
            p=projected_head(f,cam)
            if not p:continue
            x,y,r,_=np.array(p)*scale
            if not (r*.45<x<im.shape[1]-.45*r and r*.45<y<im.shape[0]-.45*r):continue
            rgb=palette[tid] if tid<len(palette) else colorsys.hsv_to_rgb(tid*.61803398875%1,.85,.58)
            hue=colorsys.rgb_to_hsv(*rgb)[0]*180
            roi=im[int(y-.42*r):int(y+.42*r),int(x-.42*r):int(x+.42*r)]
            if not roi.size:continue
            hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV).astype(float)
            diff=abs(hsv[:,:,0]-hue)
            found=(np.minimum(diff,180-diff)<13)&(hsv[:,:,1]>28)
            checked+=1
            if found.mean()<.20:
                failures.setdefault(tid,[]).append(i);misses+=1
    cap.release()
    flags=[]
    for tid,ids in failures.items():
        for lo,hi,_ in report['geometry']['cutaways']:
            for s in runs([i for i in ids if lo<=i<hi]):
                if len(s)>=4:flags.append([tid,s[0],s[-1]])
    report['pixels']=dict(checked=checked,misses=misses,blank=blank,review=flags)
    report['needs_review']=bool(blank or flags or report['review'] or report['geometry']['review'])
    (w/'quality.json').write_text(json.dumps(report))
