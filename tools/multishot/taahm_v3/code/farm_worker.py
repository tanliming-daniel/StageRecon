"""Consume ready archives. Each process owns one Vulkan device."""
import argparse,fcntl,json,subprocess as sp,tarfile,tempfile,time,traceback
from pathlib import Path
def run(*args):
    sp.run(list(map(str,args)),check=True)
def count(path):
    return int(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(path)]))
def render(archive,p,gpu,blender,scene,policy=None):
    with tempfile.TemporaryDirectory(dir=p) as tmp:
        w=Path(tmp)
        with tarfile.open(archive) as t:
            for name in ('actor_tracks.json','camera_track.json','shots.json','timeline.json','gt.mkv','identity.json'):
                member=t.getmember(name)
                if not member.isfile():raise ValueError(name)
                with t.extractfile(member) as src,(w/name).open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)
        t=json.loads((w/'timeline.json').read_text());fps=t['fps'];n=t['frames']
        override=Path(policy) if policy is not None else Path(archive).with_suffix('.visibility.json')
        if policy is not None or override.is_file():
            (w/'visibility.json').write_bytes(override.read_bytes())
        evidence=Path(__file__).resolve().parents[1]/'evidence'/(archive.stem+'.json')
        (w/'evidence.json').write_bytes(evidence.read_bytes())
        run(blender,'-b',scene,'-t','3','--python-exit-code','2','-P',Path(__file__).with_name('render.py'),'--',w,w)
        cmd=['ffmpeg','-y','-loglevel','error','-threads','2','-framerate',fps,'-start_number','1','-i',w/'solid/%06d.jpg']
        enc=['-c:v','libx264','-threads','3','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart']
        run(*cmd,*enc,w/'preview.mp4')
        # Explicitly index both sides by decoded frame, including across concat boundaries.
        run(*cmd,'-threads','2','-i',w/'gt.mkv','-filter_complex_threads','2','-filter_complex',f'[1:v]settb=1/({fps}),setpts=N,scale=960:540,setsar=1[l];[0:v]settb=1/({fps}),setpts=N,setsar=1[r];[l][r]hstack=shortest=1[v]','-map','[v]','-map','1:a?',*enc,'-c:a','aac',w/'comparison.mp4')
        for name in ['preview.mp4','comparison.mp4']:
            assert count(w/name)==n
        if (w/'resolved_identity.json').is_file():
            (w/'resolved_identity.json').replace(w/'identity.json')
        from pixels import check
        check(w)
        (w/'quality.json').replace(p/'quality.json')
        (w/'visibility_check.json').replace(p/'visibility_check.json')
        for name in ['preview.mp4','comparison.mp4','identity.json','shots.json']:(w/name).replace(p/name)
        (w/'complete.json').write_text(json.dumps(dict(frames=n,gpu=gpu,fps=fps)))
        (w/'complete.json').replace(p/'complete.json')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('root','gpu','blender'):parser.add_argument('--'+arg,required=True)
    a=parser.parse_args();root=Path(a.root).resolve()
    while True:
        for archive in sorted((root/'inbox').glob('*.tar')):
            ep,interval=archive.stem.split('_',1);p=root/ep/interval;p.mkdir(parents=True,exist_ok=True)
            with (p/'render.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if (p/'complete.json').exists() or (p/'error.log').exists():continue
                try:
                    print('START',p,flush=True);render(archive,p,a.gpu,a.blender,root/'base.blend');print('OK',p,flush=True)
                except Exception:(p/'error.log').write_text(traceback.format_exc())
        time.sleep(4)
