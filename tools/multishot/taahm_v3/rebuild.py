"""Regenerate only packages with locally verified one-to-one assignments."""
import os,sys,json,gc,subprocess as sp,tarfile,traceback,fcntl,time
from pathlib import Path
from fractions import Fraction
D=Path(__file__).resolve().parent;M=D.parent;repo=M.parents[3];os.chdir(M)
lock=open(D/'rebuild.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path[:0]=[str(D/'code'),str(repo/'tools'),str(repo.parent/'sam3')]
from features import extract,read
def save(p,v):p.write_text(json.dumps(v))
lock_time=time.time()
while not (D/'recovery.json').exists():
    if (D/'stop').exists() or time.time()-lock_time>600:sys.exit(1)
    time.sleep(3)
import torch,sam3,extract_person_tracks_sam3 as tracker
torch.cuda.set_per_process_memory_fraction(.32)
if torch.cuda.mem_get_info()[0]<28*1024**3:raise RuntimeError('Insufficient spare memory')
model=sam3.build_sam3_predictor(checkpoint_path=str(repo.parent/'ckpt/sam3/sam3.pt'),version='sam3',compile=False,async_loading_frames=False)
sam3.build_sam3_predictor=lambda *args,**kw:model
def rebuild(k):
    ep,span=k.split('_',1);p=D/'recovery'/ep/span;w=p/'staging'
    if (p/'ready.json').exists():return
    print('START',k,flush=True)
    if not (w/'heads/person_tracks.json').is_file():
        sys.argv=[tracker.__file__,'--frames-dir',str(w/'frames'),'--output-dir',str(w/'heads'),'--prompt','human head','--prob-threshold','0.5']
        try:tracker.main()
        finally:gc.collect();torch.cuda.empty_cache()
    for script in ('assemble.py','cropped_actors.py','repair_proxy_tracks.py'):
        args=['/opt/conda/bin/python',str(D/'code'/script),str(p),str(w)]
        if script!='assemble.py':args+=['--sam',sys.executable,'--extractor',tracker.__file__]
        sp.run(args,check=True,cwd=repo)
    shots=read(p/'shots.json');n=shots[-1]['hi']-shots[0]['lo']+1
    assert n==len(read(p/'camera_track.json')['frames'])
    fps=Fraction(read(Path(shots[0]['bundle'])/'render_job.json')['timeline']['fps']).limit_denominator(100000)
    save(p/'timeline.json',dict(frames=n,fps=str(fps)))
    dest=D/'recovery/dispatch';dest.mkdir(exist_ok=True);archive=dest/(k+'.tar')
    with tarfile.open(archive.with_suffix('.part'),'w',dereference=True) as tar:
        for name in ('camera_track.json','actor_tracks.json','shots.json','timeline.json','identity.json'):
            tar.add(p/name,arcname=name)
        tar.add(w/'gt.mkv',arcname='gt.mkv')
    archive.with_suffix('.part').replace(archive)
    save(p/'exported.json',dict(package=archive.name,frames=n))
    extract(p/'exported.json')
    save(p/'ready.json',dict(frames=n))
    print('READY',k,flush=True)
error_count=0
for k,status in read(D/'recovery.json').items():
    if (D/'stop').exists():break
    if status!='accepted':continue
    try:rebuild(k);error_count=0
    except Exception:
        traceback.print_exc();error_count+=1
        if error_count>=2:break
print('EXIT',flush=True)
