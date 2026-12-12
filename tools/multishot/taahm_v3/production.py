import os,sys,json,time,hashlib,fcntl,traceback
from pathlib import Path
D=Path(__file__).resolve().parent;M=D.parent;repo=M.parents[3]
os.chdir(repo)
sys.path.insert(0,str(D/'code'))
from farm_worker import render
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def run(pkg):
 ep,interval=pkg.stem.split('_',1);p=D/'final'/ep/interval
 p.mkdir(exist_ok=True,parents=True)
 with open(p/'render.lock','a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if (p/'verified.json').exists() or (p/'error.log').exists():return
  try:
   print('START',pkg.stem,time.ctime(),flush=True)
   render(pkg,p,'local','/root/userdata/300workspace/blender-5.1.1-linux-x64/blender',M.parent/'TAAHM_living_refined.blend')
   lo,hi=map(int,interval.split('_'));m=read(p/'complete.json');assert m['frames']==hi-lo+1
   vis=read(p/'visibility_check.json');assert len(vis)==m['frames'] and all(len(r)==len(set(r)) for r in vis)
   ids=read(p/'identity.json')
   for s in read(p/'shots.json'):
    roles=[k['sequence_id'] for k in ids if k['shot']==s['key']]
    assert len(roles)==len(set(roles))
    assert all(set(r)<=set(roles) for r in vis[s['lo']-lo:s['hi']-lo+1])
   m.update(needs_review=read(p/'quality.json')['needs_review'],source=sha(pkg),sha={n:sha(p/n) for n in ('shots.json','identity.json','comparison.mp4','preview.mp4','visibility_check.json','complete.json','quality.json')})
   (p/'verified.tmp').write_text(json.dumps(m));(p/'verified.tmp').replace(p/'verified.json')
   print('OK',pkg.stem,time.ctime(),flush=True)
  except Exception:
   (p/'error.log').write_text(traceback.format_exc());traceback.print_exc()
if __name__=='__main__':
 originals=sorted((M/'dispatch').glob('S10E*.tar'))
 recovered=sorted((D/'recovery/dispatch').glob('S10E*.tar'))
 for pkg in recovered+originals:
  if (D/'stop').exists():break
  if not any(pkg.stem.startswith(prefix) for prefix in sys.argv[1:]):continue
  if not (D/'evidence'/(pkg.stem+'.json')).exists():continue
  run(pkg)
