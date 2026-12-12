"""Re-evaluate rejected associations in isolation. Never weaken ambiguity checks."""
from pathlib import Path
import os,sys,json,subprocess as sp,shutil,collections,traceback
D=Path(__file__).resolve().parent;M=D.parent
def read(p):return json.loads(p.read_bytes())
def screen(f):
    p=f.parent;key=read(f)['key']
    out=D/'recovery'/p.parent.name/p.name;out.mkdir(parents=True,exist_ok=True)
    for name in ('camera_track.json','shots.json','association_input.json'):
        shutil.copy2(p/name,out/name)
    w=out/'staging';w.mkdir(exist_ok=True)
    for name in ['fullsam','frames','gt.mkv','body.json','masks']:
        link=w/name
        if not link.exists():link.symlink_to(p/'staging'/name)
    r=sp.run([sys.executable,str(D/'code/assemble.py'),str(out),str(w)],capture_output=True,text=True)
    return key,(r.stderr.strip().splitlines()[-1] if r.returncode else 'accepted')
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:
        rows=dict(pool.map(screen,sorted(M.glob('S*/*/failed.json'))))
    print(collections.Counter(v.split(':')[0] for v in rows.values()))
    (D/'recovery.json').write_text(json.dumps(rows,indent=1))
