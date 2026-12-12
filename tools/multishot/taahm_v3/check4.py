from pathlib import Path
import numpy as np, json, itertools, sys, multiprocessing as mp
sys.path.insert(0,'v3/code')
from stable import solve
from shot_motion import refine
from shot_presence import apply,identity_rows
from crop_geometry import projected_head
read=lambda f:json.loads(f.read_bytes())
def scan(p):
 p=p.parent
 a=read(p/'actor_tracks.json'); c=read(p/'camera_track.json');shots=read(p/'shots.json')
 sam={t['track_id']:{f['frame_index']:f for f in t['frames']} for t in read(p/'association_input.json')['tracks']}
 w,h=c['resolution'].values() if len(c['resolution'])==2 else (1280,720)
 policy=a['visibility_plan'];refine(a,c,shots);apply(a,c,policy);ids=identity_rows(read(p/'identity.json'),policy)
 newids,report=solve(a,c,shots,ids,read(Path('v3/evidence')/('_'.join(p.parts)+'.json')))
 report.update(p=str(p),ids=newids)
 (Path('v3/check4')/('_'.join(p.parts)+'.json')).write_text(json.dumps(report))
 ids=newids
 out=[]
 for s in shots:
  l=s['lo']-shots[0]['lo'];r=l+s['hi']-s['lo']+1
  for t in a['tracks']:
   tid=t['track_id'];fs=t['frames']
   valid=[i for i in range(l,r) if not fs[i].get('render_absent')]
   if not valid:continue
   src=[u['sam_id'] for v in ids if v['shot']==s['key'] and v['sequence_id']==tid for u in v.get('sources',[v])]
   rows={i:row for sid in src for i,row in sam.get(sid,{}).items() if l<=i<r}
   prev=None;metrics=[];projs=[]
   for i in valid:
    f=fs[i];cam=c['frames'][i];head=projected_head(f,cam)
    if head is None:continue
    x,y,rx,ry=head
    z=(np.array(cam['world_to_camera_rotation'])@f['head_anchor_world']+cam['world_to_camera_translation'])[2]
    rot=np.array(f.get('head_rotation_world',np.eye(3)))
    v=np.array([x,y,rx,rx*f['render_radius']/f['render_head_radius'],rx*f.get('render_lower_extent',f['render_height'])/f['render_head_radius']])
    box=rows.get(i,{}).get('bbox_xyxy')
    err=max(box[0]-x,x-box[2],box[1]-y,0) if box else 0
    vals=[0]*6
    if prev and i==prev[0]+1:
     d=abs(v-prev[1])
     vals=[*d[:4],abs(min(h,v[1]+v[4])-min(h,prev[1][1]+prev[1][4])),np.degrees(np.arccos(np.clip((np.trace(rot.T@prev[2])-1)/2,-1,1)))]
    metrics.append([i,*vals,err,abs(z-prev[3]) if prev else 0,rx])
    projs.append([x,y,rx,z]);prev=i,v,rot,z
   if not metrics:continue
   m=np.array(metrics)
   out.append(dict(p=str(p),l=l,r=r,t=tid,src=src,n=len(valid),miss=len(set(valid)-rows.keys()),peak=m.max(0).round(2).tolist(),at=m[m.argmax(0),0].astype(int).tolist(),med=np.median(projs,axis=0).round(2).tolist(),furn=len(t.get('furniture_occlusion_samples',[]))))
 return out
if __name__=='__main__':
 with mp.Pool(7) as pool:allrows=sum(pool.map(scan,sorted(Path('.').glob('S*/*/exported.json'),key=lambda p:not str(p).startswith(('S10E16/00016378','S10E20/00001490')))),[])
 Path('v3/final4.json').write_text(json.dumps(allrows))
 print(len(allrows),sum(x['furn']>0 for x in allrows))
 for i in range(1,9):
  print(i,[(x['p'],x['t'],x['peak'][i],x['at'][i]) for x in sorted(allrows,key=lambda x:-x['peak'][i])[:6]])
