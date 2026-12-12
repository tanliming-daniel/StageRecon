"""Final cut-local solver for already exported TAAHM sequences."""
from collections import defaultdict
import itertools
import numpy as np
from crop_geometry import projected_head,place_head

def runs(ids,gap=1):
    part=[]
    for i in ids:
        if part and i-part[-1]>gap:
            yield part
            part=[]
        part.append(i)
    if part:yield part

def smooth(x,n=2):
    x=np.array(x,float)
    for _ in range(n):
        x=(np.vstack((x[:1],x[:-1]))+2*x+np.vstack((x[1:],x[-1:])))*.25
    return x

def valid(b,w,h):
    x,y,r,d,a,q=b
    return q>=.65 and a>=max(.00085*w*h,.035*(r-x)*(d-y)) and d-y>.095*h

def continuity(fs,cams,ids,rows,w,h):
    # Filled and extrapolated poses can contain stale boxes. Gate against
    # the actual per-frame observation, including cropped entries and exits.
    pts=[];good=[];boxes=[]
    for i in ids:
        f=fs[i];p=projected_head(f,cams[i])
        if not p:continue
        x,y,r,ry=p;b=rows.get(i)
        if not b:continue
        x0,y0,x1,y1=b[:4]
        plausible=(.006*w<r<.245*w and x0-.85*r<x<x1+.85*r and
                   y0-1.45*ry<y<y1+.15*ry and (y0<6 or y-y0<max(2.65*ry,.17*h)))
        if f['position_source']=='cross_shot_world_hold':plausible=False
        if plausible:good.append(i)
        boxes.append(b[:4]);pts.append((i,x,y,r))
    if not pts:return False
    b=np.array(boxes);pi=np.asarray(pts)
    # For a cropped foreground actor the last good pose may itself be missing.
    left=np.mean(b[:,0]<6)>.7;right=np.mean(b[:,2]>w-7)>.7
    edge=left!=right
    foreground=edge and np.median(b[:,1])<.045*h and np.median(b[:,3])>.92*h
    if len(good)<max(2,len(pts)*.25) and not edge:
        if not good:
            if len(pts)<3:return False
            edge=True
            left=np.median(b[:,0])<w-np.median(b[:,2])
    frames=np.array(ids)
    allboxes=np.array([np.interp(frames,pi[:,0],col) for col in b.T]).T
    if not good or (foreground and len(good)<.35*len(ids)):
        span=allboxes[:,2] if left else w-1-allboxes[:,0]
        rr=float(np.clip(np.median(span)*.33,.068*w,.15*w))
        x=span-1.65*rr
        if not left:x=w-1-x
        if not (left and np.mean(b[:,0]<6)>.7 or right):
            rr=float(np.clip(np.median(pi[:,3]),.015*w,.105*w))
            x=(allboxes[:,0]+allboxes[:,2])*.5
        y=allboxes[:,1]+(.57 if foreground else 1.01)*rr
        target=np.column_stack([x,y,np.full(len(x),rr),np.full(len(x),1.65),np.full(len(x),.11)])
    else:
        samples=[]
        for i in good:
            f=fs[i];x,y,r,_=projected_head(f,cams[i]);hr=f['render_head_radius']
            samples.append([x,y,r,f['render_radius']/hr,hr])
        a=np.array(samples)
        # Reject short fit-mode excursions. Interpolate in screen space and
        # smooth physical size separately to prevent depth-order flicker.
        target=np.array([np.interp(frames,good,col) for col in a.T]).T
        ref=np.median(target,axis=0)
        if foreground and (np.ptp(target[:,2])>.48*ref[2] or np.ptp(pi[:,3])>.7*ref[2]):
            rr=np.clip(ref[2],.07*w,.157*w)
            span=allboxes[:,2] if left else w-1-allboxes[:,0]
            target[:,0]=span-1.65*rr if left else w-1-span+1.65*rr
            if np.median(span)>.43*w:target[:,0]=.5*(target[:,0]+ref[0])
            target[:,1]=allboxes[:,1]+np.clip(ref[1],-.2*rr,.8*rr)
            target[:,2:]=[rr,1.65,.11]
        # Limit a collapsing or exploding body radius independently of head motion.
        target[:,3]=np.clip(target[:,3],.80 if edge else 1.10,2.65)
        if ref[4]<.055 or ref[4]>.205:target[:,4]=.11
        elif np.ptp(target[:,4])>.24*ref[4]:target[:,4]=ref[4]
        # Carry real motion through a missing fit instead of freezing in place.
        for j,i in enumerate(ids):
            if i in good or i not in rows:continue
            k=min(good,key=lambda k:abs(k-i));bi=rows[i];bk=rows[k]
            if bi[0]<=4 and bk[0]<=4:
                target[j,0]=target[k-ids[0],0]+bi[2]-bk[2]
            elif bi[2]>=w-5 and bk[2]>=w-5:
                target[j,0]=target[k-ids[0],0]+bi[0]-bk[0]
    # If the pose freezes mid-pan, follow observed silhouette motion. Avoid
    # extrapolating a future centre backwards through a frame-edge entrance.
    for j,(x0,y0,x1,y1) in enumerate(allboxes):
        x,y,rr=target[j,:3]
        if (x1-x0<1.55*rr and (x0<5 or x1>=w-5) and not foreground and
                (j<6 or j>=len(ids)-6) and np.median(allboxes[:,2]-allboxes[:,0])>2.5*rr):
            target[j,0]=x1-rr*target[j,3] if x0<5 else x0+rr*target[j,3]
        elif x<x0-.6*rr or x>x1+.6*rr:
            mid=(x0+x1)/2
            if x1>=w-5:mid=max(mid,x0+1.45*rr)
            elif x0<5:mid=min(mid,x1-1.45*rr)
            target[j,0]=mid
            if y0>3:target[j,1]=y0+1.04*rr
    if len(ids)>=4:
        padded=np.pad(target,((2,2),(0,0)),mode='edge')
        med=np.median(np.stack([padded[i:i+len(ids)] for i in range(5)]),axis=0)
        bad=np.abs(target-med)>np.maximum([.018*w,.018*h,2,.1,.006],np.abs(med)*[0,0,.09,0,0])
        target=np.where(bad,med,target)
        target=smooth(target,3)
        target[:,2:]=smooth(target[:,2:],3)
        # Bound remaining discontinuities over a few frames, in both directions.
        limit=np.array([.049*w,.048*h,.015*w,.095,.006])
        for seq,step in ((range(1,len(ids)),1),(range(len(ids)-2,-1,-1),-1)):
            for j in seq:
                excess=target[j]-target[j-step]
                if np.any(abs(excess)>limit):
                    target[j]=target[j-step]+np.clip(excess,-limit,limit)
        target=smooth(target,1)
    # Regularize visible body length too; the original shoulder-only smoother
    # left the lower tip free to jump at every seated/standing transition.
    lengths=np.array([[fs[i].get('render_lower_extent',fs[i]['render_height'])/fs[i]['render_head_radius']] for i in ids])
    lengths=smooth(np.clip(lengths,.62*np.median(lengths),1.5*np.median(lengths)),4)
    for j,i in enumerate(ids):
        fs[i]['render_lower_extent']=float(lengths[j,0]*target[j,4])
    for i,(x,y,r,ratio,hr) in zip(ids,target):
        f=fs[i]
        if not place_head(f,cams[i],(x,y,r),hr):
            f['render_absent']='invalid_projection';continue
        f['render_radius']=float(hr*ratio)
        f['animation_keyframe']=True
    return True

def join_fragments(views,tracks,cams,w,h,log):
    # Join only successive masks that hand off the same silhouette in one cut.
    # Preserve source intervals for audit and avoid double assignment.
    kept=[]
    for v in sorted(views,key=lambda v:(v['l'],min(v['rows']))):
        hit=None
        for u in kept:
            if u['l']!=v['l']:continue
            last=max(u['rows']);first=min(v['rows'])
            if not 1<=first-last<=3:continue
            b,c=[np.array(x[:4]) for x in (u['rows'][last],v['rows'][first])]
            overlap=np.prod(np.maximum(0,np.minimum(b[2:],c[2:])-np.maximum(b[:2],c[:2])))
            if overlap/max(1,np.prod(b[2:]-b[:2])+np.prod(c[2:]-c[:2])-overlap)<.72:continue
            if u['desc'] is not None and v['desc'] is not None and np.linalg.norm(np.subtract(u['desc'][1:3],v['desc'][1:3]))>14:continue
            hit=u;break
        if hit is None:
            kept.append(v);continue
        u=hit
        start,stop=min(u['rows']),max(v['rows'])+1
        first=min(v['rows']);last=max(u['rows'])
        dest,src=(u,v) if len(u['rows'])>=len(v['rows']) else (v,u)
        fs=tracks[dest['old']]['frames']
        old=tracks[src['old']]['frames']
        ratio=float(np.median([fs[i]['render_radius']/fs[i]['render_head_radius'] for i in dest['rows']]))
        a,b=(first,stop) if dest is u else (start,last+1)
        fs[a:b]=old[a:b]
        for f in fs[a:b]:
            f['render_radius']=ratio*f['render_head_radius']
        for i in range(last+1,first):
            fs[i]=dict(fs[last],frame_index=i,frame_name=cams[i]['frame_name'])
        # Blend a few frames at the seam; no interpolation through a cut.
        rows={**u['rows'],**v['rows']}
        for seg in runs([i for i in range(start,stop) if not fs[i].get('render_absent')]):
            continuity(fs,cams,seg,rows,w,h)
        parts=[]
        for part in (u,v):
            parts.extend(part['entry'].get('sources',[dict(sam_id=part['entry']['sam_id'],first=min(part['rows']),last=max(part['rows']),local=part['entry'].get('local'))]))
        dest['rows']=rows;dest['entry']=dict(dest['entry'],sources=parts)
        log['joined'].append([v['l'],src['old'],dest['old']])
        kept[kept.index(u)]=dest
    return kept

def assign(views,log):
    # A view is one observed track in one shot. Match one-to-one, allowing
    # a SAM id to be re-used for a different person in a reverse shot.
    groups=[];used=set();nxt=max([v['old'] for v in views]+[-1])+1
    for l,batch in itertools.groupby(views,key=lambda v:v['l']):
        batch=list(batch);pairs=[]
        for j,v in enumerate(batch):
            for k,g in enumerate(groups):
                costs=[]
                for u in g:
                    same=v['old']==u['old']
                    if v['desc'] is None or u['desc'] is None:
                        if same:costs.append((.32,True))
                        continue
                    delta=abs(np.array(v['desc'])-u['desc'])
                    chroma=np.linalg.norm(delta[1:3])
                    d=chroma+.24*delta[0]+.25*np.linalg.norm(delta[4:])
                    dist=np.linalg.norm(v['world']-u['world'])
                    if same:
                        if not ((chroma>27 or (delta[0]>88 and chroma>13) or
                            (chroma>12 and dist>1.45 and d>15.5 and min(v['area'],u['area'])>.13))
                            and min(v['area'],u['area'])>.048):
                            costs.append((min(.48,d/55),True))
                    elif (d<11 and (dist<1.15 or chroma<5 and delta[0]<15 or
                          max(np.linalg.norm(v['desc'][1:3]),np.linalg.norm(u['desc'][1:3]))>22)
                          and min(v['area'],u['area'])>.028):
                        costs.append((.22+d/30+min(dist,3)*.04+(.13 if u['r']<l else 0),False))
                if costs:pairs.append((*min(costs),j,k))
        taken=set();bound={}
        for cost,same,j,k in sorted(pairs):
            if j in bound or k in taken:continue
            if not same and any(c<cost+.09 and (jj==j or kk==k) and (jj,kk)!=(j,k)
                    for c,_,jj,kk in pairs):continue
            bound[j]=k;taken.add(k)
        for j,v in enumerate(batch):
            if j in bound:
                group=groups[bound[j]];cid=group[0]['id'];group.append(v)
            else:
                cid=v['old']
                if cid in used:cid=nxt;nxt+=1
                used.add(cid);groups.append([v])
            v['id']=cid
            if cid!=v['old']:log.append([l,v['old'],cid])
    return groups

def solve(a,c,shots,identity,evidence):
    assert evidence['shots']==[s['key'] for s in shots]
    w,h=[c['resolution'][k] for k in ('width','height')]
    cams=c['frames'];tracks={t['track_id']:t for t in a['tracks']}
    views=[];log=dict(changes=[],joined=[],removed=[],gaps=[],review=[])
    for s in shots:
        l=s['lo']-shots[0]['lo'];r=l+s['hi']-s['lo']+1
        for row in identity:
            if row['shot']!=s['key']:continue
            tid=row['sequence_id'];sid=str(row.get('sam_id',tid));fs=tracks[tid]['frames']
            rows={int(i):b for i,b in evidence['sam'].get(sid,{}).items()
                  if l<=int(i)<r and valid(b,w,h)}
            ids=sorted(rows)
            keep=set()
            for seg in runs(ids,6):
                if len(seg)<min(3,r-l):continue
                keep.update(range(seg[0],seg[-1]+1))
            for i in range(l,r):
                if i not in keep or fs[i].get('observation_status')=='out_of_frame':
                    fs[i]['render_absent']='insufficient_mask_support'
            active=[i for i in range(l,r) if not fs[i].get('render_absent')]
            if len(active)<min(3,r-l):
                log['removed'].append([l,tid]);continue
            if r-l-len(active)>=4:log['gaps'].append([l,tid,r-l-len(active)])
            for seg in runs(active):
                if not continuity(fs,cams,seg,rows,w,h):log['review'].append([l,tid,'poor_position'])
            for i in active:
                if i in rows:
                    x,y,x1,y1,area,_=rows[i]
                    fs[i]['mask_fill']=area/max(1,(x1-x)*(y1-y))
                    fs[i]['silhouette_bottom']=y1
            desc=evidence['features'].get(str(l)+'/'+sid)
            views.append(dict(l=l,r=r,old=tid,rows=rows,desc=desc,entry=row,area=np.median([b[4] for b in rows.values()])/w/h,
                world=np.median([fs[i]['head_anchor_world'] for i in active],axis=0)))
    views=join_fragments(views,tracks,cams,w,h,log)
    groups=assign(views,log['changes'])
    result=[];resolved=[]
    for g in groups:
        cid=g[0]['id'];src=tracks[g[0]['old']]
        fs=[dict(f,render_absent='other_shot') for f in src['frames']]
        for v in g:
            l,r=v['l'],v['r'];fs[l:r]=tracks[v['old']]['frames'][l:r]
            item=dict(v['entry'],sequence_id=cid)
            if cid!=v['old']:item['previous_id']=v['old']
            resolved.append(item)
        for v in g:
            for seg in runs([i for i in range(v['l'],v['r']) if not fs[i].get('render_absent') and 'head_rotation_world' in fs[i]]):
                if len(seg)<4:continue
                R=np.array([fs[i]['head_rotation_world'] for i in seg])
                diff=np.linalg.norm(np.diff(R,axis=0),axis=(1,2))
                if max(diff)<.38:continue
                avg=smooth(R.reshape(len(seg),9),4).reshape(R.shape)
                u,_,vt=np.linalg.svd(avg)
                for i,rot in zip(seg,u@vt):
                    if np.linalg.det(rot)>0:fs[i]['head_rotation_world']=rot.tolist()
        result.append(dict(src,frames=fs,track_id=cid))
    if tracks and not result:raise ValueError('no supported actors after validation')
    a['tracks']=result
    return resolved,log
