from contextlib import contextmanager
import tarfile
import os,json,re,sys,subprocess as sp,tempfile,fcntl,traceback,shutil
from pathlib import Path
from collections import Counter
from fractions import Fraction
CODE=Path(__file__).resolve().parent
D=Path(os.environ['MULTISHOT_OUTPUT']).resolve()
BASE=D.parent
B=BASE/'bundles_frame_map_v1'
REPO=Path('/root/userdata/300workspace/StageRecon')
ROOT=REPO/'data/clips/Seinfeld_jerry_living_room_S09_OmniShotCut_v1_5'
SAM='/root/userdata/300workspace/sm3r/bin/python'
BODY='/root/userdata/300workspace/flowhmr/.venv/bin/python'
BLENDER='/root/userdata/300workspace/blender-5.1.1-linux-x64/blender'
def read(p): return json.loads(p.read_text())
def save(p,v):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=1))
    temp.replace(p)
def run(*args):
    sp.run([str(x) for x in args],check=True,cwd=REPO)
def count(p):
    return int(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(p)]))
def plan():
    entries=[]
    for key,meta in read(B/'batch_manifest.json')['clips'].items():
        if meta['status']!='completed' or key.startswith('S09E17/'):continue
        lo,hi=map(int,re.search(r'_f(\d+)-f(\d+)',key).groups())
        entries.append(dict(ep=key.split('/')[0],lo=lo,hi=hi,key=key,bundle=meta['output_dir']))
    runs=[]
    for row in sorted(entries,key=lambda r:(r['ep'],r['lo'])):
        if not runs or runs[-1][-1]['ep']!=row['ep'] or runs[-1][-1]['hi']+1!=row['lo']:runs.append([])
        runs[-1].append(row)
    groups=[]; singles=[]
    for rows in runs:
        if len(rows)==1:singles+=rows;continue
        while rows:
            size=2 if len(rows) in (2,4) else 3
            g,rows=rows[:size],rows[size:]
            groups.append(g)
    save(D/'plan.json',dict(groups=groups,singletons=singles,eligible=len(entries)))
    return groups
@contextmanager
def staging(p):
    w=p/'staging'
    w.mkdir(exist_ok=True)
    yield w
    shutil.rmtree(w)
def process(g,p):
    fps=None; cameras=[]; cuts=[]
    for s in g:
        b=Path(s['bundle']); c=read(b/'camera_track.json')
        t=read(b/'render_job.json')['timeline'];n=s['hi']-s['lo']+1
        assert c['frame_mapping_version']==1 and n==len(c['frames'])==t['frame_count']
        if fps is None:fps=Fraction(t['fps']).limit_denominator(100000); base=c.copy()
        assert abs(float(fps)-t['fps'])<.0001 and base['scene_frame']==c['scene_frame']
        cuts.append(len(cameras))
        for f in c['frames']:
            f['frame_index']=len(cameras);f['frame_name']=f"{len(cameras):06d}.jpg";cameras.append(f)
    n=len(cameras)
    base['frames']=cameras
    save(p/'camera_track.json',base);save(p/'shots.json',g)
    with staging(p) as temp:
        w=Path(temp); frames=w/'frames';frames.mkdir(exist_ok=True)
        listing=w/'gt.list';listing.write_text(''.join("file '"+str(ROOT/s['key'])+"'\n" for s in g))
        gt=w/'gt.mkv'
        if not gt.exists():run('ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',listing,'-c','copy',gt)
        assert count(gt)==n
        if len(list(frames.glob('*.jpg')))!=n:run('ffmpeg','-y','-loglevel','error','-i',gt,'-map','0:v:0','-vsync','0','-q:v','3','-start_number','0',frames/'%06d.jpg')
        assert len(list(frames.glob('*.jpg')))==n
        if not (w/'fullsam/person_tracks.json').exists():run(SAM,REPO/'tools/extract_person_tracks_sam3.py','--frames-dir',frames,'--output-dir',w/'fullsam')
        sam=read(w/'fullsam/person_tracks.json')
        assert sam['emitted_frame_count']==n
        save(p/'association_input.json',dict(tracks=[dict(track_id=t['track_id'],frames=[{k:v for k,v in f.items() if k!='mask'} for f in t['frames']]) for t in sam['tracks']]))
        # Sample within each camera cut, including both ends and short-lived tracks.
        keys={k for a,b in zip(cuts,cuts[1:]+[n]) for k in [*range(a,b,5),b-1]}
        for t in sam['tracks']:
            for a,b in zip(cuts,cuts[1:]+[n]):
                rows=[f for f in t['frames'] if a<=f['frame_index']<b]
                if rows: keys.update([rows[0]['frame_index'],rows[-1]['frame_index']])
            t['frames']=[f for f in t['frames'] if f['frame_index'] in keys]
        (w/'masks').mkdir(exist_ok=True);save(w/'masks/person_tracks.json',sam)
        if not (w/'body.json').exists():run(BODY,REPO/'tools/measure_actor_body.py','--input-dir',w,'--camera',p/'camera_track.json','--output',w/'body.json')
        run(BODY,CODE/'assemble.py',p,w)
        run(SAM,CODE/'cropped_actors.py',p,w,'--sam',SAM,'--extractor',REPO/'tools/extract_person_tracks_sam3.py')
        run(BODY,CODE/'repair_proxy_tracks.py',p,w,'--sam',SAM,'--extractor',REPO/'tools/extract_person_tracks_sam3.py')
        if os.environ.get('MULTISHOT_EXPORT'):
            save(p/'timeline.json',dict(frames=n,fps=str(fps)))
            dest=D/'dispatch';dest.mkdir(exist_ok=True)
            archive=dest/(p.parent.name+'_'+p.name+'.tar')
            with tarfile.open(archive.with_suffix('.part'),'w') as out:
                for name in ('camera_track.json','actor_tracks.json','shots.json','timeline.json','identity.json'):
                    out.add(p/name,arcname=name)
                out.add(gt,arcname='gt.mkv')
            archive.with_suffix('.part').replace(archive)
            save(p/'exported.json',dict(package=archive.name,frames=n))
            return
        if len(list((w/'solid').glob('*.jpg')))!=n:
            run(BLENDER,'-b',BASE/'room_shell_v2_lounge_clearance.blend','-t','4','--python-exit-code','2','-P',CODE/'render.py','--',p,w)
        run('ffmpeg','-y','-loglevel','error','-framerate',fps,'-start_number','1','-i',w/'solid/%06d.jpg','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',w/'preview.mp4')
        assert count(w/'preview.mp4')==n
        run('ffmpeg','-y','-loglevel','error','-framerate',fps,'-start_number','0','-i',frames/'%06d.jpg','-framerate',fps,'-start_number','1','-i',w/'solid/%06d.jpg','-i',gt,'-filter_complex','[0:v]scale=960:540,setsar=1[l];[1:v]setsar=1[r];[l][r]hstack=shortest=1[v]','-map','[v]','-map','2:a?','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',w/'comparison.mp4')
        assert count(w/'comparison.mp4')==n
        for f in ('preview.mp4','comparison.mp4'):(w/f).replace(p/f)
        (p/'last_error.json').unlink(missing_ok=True)
        save(p/'complete.json',dict(frames=n,shots=len(g),fps=str(fps)))
if __name__=='__main__':
    shard=int(os.environ.get('MULTISHOT_SHARD','0')); shards=int(os.environ.get('MULTISHOT_SHARDS','1'))
    lock=(D/f'queue_{shard}_of_{shards}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    groups=read(D/'plan.json')['groups'] if shards>1 else plan();print('Planned',len(groups),'groups',flush=True)
    if '--plan' in sys.argv:sys.exit()
    for index,g in enumerate(groups):
        if index%shards!=shard:continue
        p=D/g[0]['ep']/f"{g[0]['lo']:08d}_{g[-1]['hi']:08d}"
        if (p/'exported.json').exists() or (p/'last_error.json').exists() and not (p/'complete.json').exists():continue
        if (p/'complete.json').exists():
            if (p/'TEXTURE.mp4').is_file() and not (p/'preview.mp4').exists():
                (p/'TEXTURE.mp4').rename(p/'preview.mp4')
            if (p/'comparison.mp4').is_file() and (p/'preview.mp4').is_file():
                (p/'OBJECT.mp4').unlink(missing_ok=True)
                (p/'sequence.blend').unlink(missing_ok=True)
                continue
        p.mkdir(parents=True,exist_ok=True)
        print('START',p,flush=True)
        try:
            with (p/'worker.log').open('w') as f:
                old=os.dup(1);olderr=os.dup(2);os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
                try:process(g,p)
                finally:os.dup2(old,1);os.dup2(olderr,2);os.close(old);os.close(olderr)
            print('OK',p,flush=True)
        except Exception as e:
            save(p/'last_error.json',dict(error=str(e),trace=traceback.format_exc()))
            print('REVIEW',p,str(e),flush=True)
            if not list(D.glob('*/*/complete.json')):raise
