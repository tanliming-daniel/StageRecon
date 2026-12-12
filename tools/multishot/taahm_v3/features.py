"""Extract small shot-local measurements from existing export and SAM observations."""
import cv2, numpy as np, json, tarfile, tempfile, sys, multiprocessing as mp
from collections import defaultdict
from pathlib import Path
cv2.setNumThreads(1)
def read(p):return json.loads(p.read_bytes())
def feature(im,b):
 x,y,r,d=b[:4];w=r-x;h=d-y
 if w<35 or h<70:return
 # Avoid the face, hands and frame edges, keep shirt and jacket.
 a=im[int(y+.43*h):int(y+.83*h),int(x+w*.20):int(x+w*.8)]
 if not a.size:return
 lab=cv2.cvtColor(cv2.resize(a,(32,32)),cv2.COLOR_BGR2LAB).reshape(-1,3).astype(float)
 lab[:,1:]-=128
 return np.median(lab,axis=0).round(1).tolist()+np.std(lab,axis=0).round(1).tolist()
def extract(p):
 p=p.parent;out=Path('v3/evidence')/('_'.join(p.parts[-2:])+'.json')
 shots=read(p/'shots.json');a=read(p/'association_input.json');src=read(p/'identity.json')
 sam={t['track_id']:{f['frame_index']:[*f['bbox_xyxy'],f['area_pixels'],round(f.get('score',1),3)] for f in t['frames']} for t in a['tracks']}
 keys=defaultdict(list);desc=defaultdict(list)
 for s in shots:
  l=s['lo']-shots[0]['lo'];r=l+s['hi']-s['lo']+1
  for tid,rows in sam.items():
   ids=[i for i,b in rows.items() if l<=i<r and b[5]>=.65 and b[4]>max(1500,.1*(b[2]-b[0])*(b[3]-b[1]))]
   if len(ids)<3:continue
   for i in np.linspace(0,len(ids)-1,min(7,len(ids)),dtype=int):
    keys[ids[i]].append((str(l)+'/'+str(tid),rows[ids[i]]))
 archive=p.parents[1]/'dispatch'/read(p/'exported.json')['package']
 with tarfile.open(archive) as tar,tempfile.NamedTemporaryFile(suffix='.mkv') as tmp:
  tmp.write(tar.extractfile('gt.mkv').read());tmp.flush()
  cap=cv2.VideoCapture(tmp.name);i=0
  while cap.grab():
   if i in keys:
    ok,im=cap.retrieve();assert ok
    for key,b in keys[i]:
     v=feature(im,b)
     if v:desc[key].append(v)
   i+=1
  cap.release()
  assert i==shots[-1]['hi']-shots[0]['lo']+1
 data=dict(sam=sam,features={k:np.median(v,axis=0).tolist() for k,v in desc.items()},shots=[s['key'] for s in shots])
 out.with_suffix('.tmp').write_text(json.dumps(data,separators=(',',':')))
 out.with_suffix('.tmp').replace(out)
 return str(out)
if __name__=='__main__':
 paths=sorted(Path('.').glob('S*/*/exported.json'))
 paths.sort(key=lambda p:not any(str(p).startswith(a) for a in sys.argv[1:]))
 with mp.Pool(5) as pool:
  for result in pool.imap_unordered(extract,paths,chunksize=1):print(result,flush=True)
