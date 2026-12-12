"""Cut-local render corrections. Never change source detections or character IDs."""
import numpy as np
from frame_exits import _translate


def projection(f, cam):
    r = np.asarray(cam['world_to_camera_rotation'])
    k = np.asarray(cam['intrinsics'])
    up = np.asarray(f['proxy_up_world'], float)
    up /= np.linalg.norm(up)
    cap = np.asarray(f['head_anchor_world']) - 2*f['render_head_radius']*up
    q = r @ cap + cam['world_to_camera_translation']
    if q[2] <= .10:
        return None
    x,y = (k @ q)[:2]/q[2]
    scale = k[1,1]/q[2]
    return np.array([x,y,scale*f['render_head_radius'],scale*f['render_radius'],q[2]])


def tail_exit(fs, start, end, width, height):
    # Only consider a terminal gap inside one shot. Reject fragmentary evidence.
    ids = [i for i in range(start,end) if fs[i].get('bbox_xyxy') is not None]
    if len(ids)<6 or end-ids[-1]-1 < 5:
        return
    last = ids[-1]
    ids = [i for i in ids if i>last-16]
    if len(ids)<6 or ids[-3]<last-4:
        return
    boxes = np.asarray([fs[i]['bbox_xyxy'] for i in ids], float)
    wh = np.maximum(1,boxes[:,2:]-boxes[:,:2])
    size = wh[:,0]*wh[:,1]
    ref = np.percentile(size[:-3],75)
    if ref<.005*width*height:
        return
    center = (boxes[:,2:]+boxes[:,:2])*.5
    move = np.median(center[-3:],axis=0)-np.median(center[:3],axis=0)
    side = 0 if move[0]<0 else 2
    edge = boxes[-3:,side] if side==0 else width-1-boxes[-3:,side]
    thin = np.median(size[-2:])/ref
    stride = abs(move[0])/width
    # An outward edge crossing, or a moving silhouette narrowing behind a door.
    if max(edge)<.015*width and stride>.018 and thin<.75:
        return last+1,'frame_edge'
    if stride>.035 and thin<.42 and size[-1]<ref*.36:
        return last+1,'occlusion_exit'
    if (end-last-1>=10 and stride>.075 and thin<.67
            and np.median(wh[-3:,1])<.8*np.max(wh[:,1])):
        return last+1,'moving_exit'


def smooth(v, threshold, half):
    # Remove short excursions before filtering. Restrict changes to neighborhoods
    # of detected discontinuities, preserving ordinary continuous movement.
    n=len(v)
    jumps=np.flatnonzero(np.abs(np.diff(v))>threshold)
    if n<5 or not len(jumps):
        return v.copy()
    x=np.arange(n)
    ramp=np.zeros(n)
    for j in jumps:
        a=max(0,j-2*half)
        b=min(n,j+2*half+2)
        ramp[a:b]=np.maximum(ramp[a:b],np.clip(2-abs(x[a:b]-j-.5)/half,0,1))
    baseline=np.array([np.median(v[max(0,i-half):i+half+1]) for i in x])
    bad=abs(v-baseline)>threshold*1.25
    # Include short ramps back from a spike.
    good=~bad
    if np.count_nonzero(good)<2:
        return v.copy()
    clean=np.interp(x,x[good],v[good])
    kernel=np.arange(-half,half+1)
    weights=np.exp(-.5*(kernel/(half*.44))**2)
    out=np.convolve(np.pad(clean,half,mode='edge'),weights/weights.sum(),mode='valid')
    return v+ramp*(out-v)


def stabilize(fs, cams, ids, height):
    if len(ids)<5:
        return
    a=np.array([projection(fs[i],cams[i]) for i in ids])
    # Work in screen space so switching from SAM head fits to 3D fallback
    # cannot introduce a sudden offset. Preserve camera depth and head orientation.
    x,y,r,b,z=a.T
    unit=height/540
    lim=max(6*unit,min(15*unit,.14*np.median(r)))
    sy=smooth(y,lim,8)
    sx=smooth(x,max(24*unit,lim*2.5),6)
    sr=np.exp(smooth(np.log(r),.09,7))
    sb=np.exp(smooth(np.log(b),.10,7))
    for j,i in enumerate(ids):
        f=fs[i]
        dy,dx=sy[j]-y[j],sx[j]-x[j]
        if max(abs(dy),abs(dx),abs(sr[j]-r[j]),abs(sb[j]-b[j]))<.01*unit:
            continue
        cam=cams[i]
        k=np.asarray(cam['intrinsics'])
        rot=np.asarray(cam['world_to_camera_rotation'])
        up=np.array(f['proxy_up_world'],float)
        up/=np.linalg.norm(up)
        dr=(sr[j]-r[j])*z[j]/k[1,1]
        delta=rot.T@np.linalg.solve(k,[dx*z[j],dy*z[j],0])+2*dr*up
        _translate(f,delta)
        f['render_head_radius']+=float(dr)
        f['render_radius']*=float(sb[j]/b[j])
        f['shoulder_adjustment_px']=float(dy)


def refine(actors,cameras,shots):
    w,h=(cameras['resolution'][k] for k in ('width','height'))
    cams=cameras['frames']
    report=[]
    for track in actors['tracks']:
        fs=track['frames']
        start=0
        exited=False
        for shot in shots:
            end=start+shot['hi']-shot['lo']+1
            tail=tail_exit(fs,start,end,w,h)
            if exited and not any(fs[i].get('bbox_xyxy') is not None for i in range(start,end)):
                tail=(start,'prior_exit')
            exited=bool(tail)
            if tail:
                for i in range(tail[0],end):
                    fs[i]['render_absent']=tail[1]
                report.append(dict(track=track['track_id'],first=shot['lo']+tail[0]-start,
                                   last=shot['hi'],reason=tail[1]))
            ids=[]
            for i in range(start,end+1):
                if i<end:
                    f=fs[i]
                    if (f.get('bbox_xyxy') is not None and not f.get('render_absent')
                            and f.get('observation_status')!='out_of_frame'
                            and projection(f,cams[i]) is not None):
                        ids.append(i)
                        continue
                stabilize(fs,cams,ids,h)
                ids=[]
            start=end
        assert start==len(cams)==len(fs)
    return report
