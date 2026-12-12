"""Run the v3 batch on H100 only. Restartable. Does not touch legacy results."""
import concurrent.futures as futures
import fcntl, subprocess,os,time,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def report():
    planned=read(D.parent/'plan.json')['groups']
    data=read(D/'recovery.json')
    verified=[];review=[];errors=[];waiting=[];ready=[];frames=0
    for shots in planned:
        ep=shots[0]['ep'];span=f"{shots[0]['lo']:08d}_{shots[-1]['hi']:08d}"
        key=ep+'_'+span
        p=D/'final'/ep/span
        if (p/'verified.json').is_file():
            v=read(p/'verified.json');frames+=v['frames']
            (review if v['needs_review'] else verified).append(key)
        elif (p/'error.log').exists():errors.append(key)
        elif data.get(key)=='accepted' and not (D/'recovery'/ep/span/'ready.json').is_file():
            waiting.append(key)
        elif key not in data or data[key]=='accepted':ready.append(key)
    groups=dict(passed=verified,review=review,errors=errors,waiting_on_heads=waiting,queued_or_running=ready,
                unresolved=[k for k,v in data.items() if v!='accepted'])
    assert sum(map(len,groups.values()))==len(planned)
    meta=dict(counts={k:len(v) for k,v in groups.items()},frames=frames,updated=time.time(),groups=groups)
    tmp=D/('status-'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(meta,indent=1));tmp.replace(D/'status.json')
    print(meta['counts'],frames,flush=True)
    return meta
def run(k):
    with (D/'logs'/(k+'.log')).open('a') as log:
        return subprocess.run([sys.executable,'-u',str(D/'production.py'),k],stdout=log,stderr=subprocess.STDOUT).returncode
if __name__=='__main__':
    if '--report' in sys.argv:report();sys.exit()
    lock=open(D/'batch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',LP_NUM_THREADS='4',OPENCV_FFMPEG_THREADS='2',PYTHONUTF8='1')
    n=int(sys.argv[1]);assert 1<=n<=10
    (D/'logs').mkdir(exist_ok=True)
    jobs={};failures=0
    with futures.ThreadPoolExecutor(n) as pool:
        while not (D/'stop').exists():
            for k in list(jobs):
                if jobs[k].done():
                    if jobs.pop(k).result()!=0:failures+=1
            state=report();counts=state['counts']
            if failures>=3 or counts['errors']>=6:break
            if not counts['queued_or_running'] and not jobs:
                if not counts['waiting_on_heads']:break
                with open(D/'rebuild.lock','a') as rebuild:
                    try:fcntl.flock(rebuild,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                    except BlockingIOError:pass
            for k in state['groups']['queued_or_running']:
                if len(jobs)>=n:break
                if k in jobs:continue
                ep,span=k.split('_',1)
                lockfile=D/'final'/ep/span/'render.lock'
                if lockfile.exists():
                    with lockfile.open('a') as claim:
                        try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                jobs[k]=pool.submit(run,k)
            if jobs:futures.wait(list(jobs.values()),timeout=45,return_when=futures.FIRST_COMPLETED)
            else:time.sleep(30)
    report()
