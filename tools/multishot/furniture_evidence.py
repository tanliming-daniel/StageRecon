"""Collect lower-silhouette samples for newly recovered people with no reliable set depth."""
import json
from pathlib import Path

import cv2
import numpy as np

from crop_geometry import projected_head


def attach_furniture_evidence(package, staging, actors, cameras, shots):
    path=Path(package)/'visible_actor_report.json'
    if not path.exists():return
    recovered=json.loads(path.read_text()).get('recovered',[])
    if not recovered:return
    manifest=json.loads((Path(staging)/'fullsam/person_tracks.json').read_text())
    masks={t['track_id']:{r['frame_index']:r for r in t['frames']} for t in manifest['tracks']}
    tracks={t['track_id']:t for t in actors['tracks']}
    start=0
    for shot in shots:
        end=start+shot['hi']-shot['lo']+1
        for a in [a for a in recovered if a['shot']==shot['key']]:
            track=tracks[a['track_id']]
            samples=[]
            for i in range(start,end,5):
                frame=track['frames'][i]
                if frame.get('observation_status')!='observed':continue
                row=masks.get(a['sam_id'],{}).get(i)
                if not row:continue
                cam=cameras['frames'][i]
                head=projected_head(frame,cam)
                if head is None:continue
                x,y,rx,ry=head
                mask=cv2.imread(row['mask'],cv2.IMREAD_GRAYSCALE)
                if mask is None:raise OSError(row['mask'])
                h,w=mask.shape
                columns=[]
                for col in np.rint(x+np.linspace(-.65,.65,5)*rx).astype(int):
                    if not 0<=col<w:continue
                    on=np.flatnonzero(mask[:,col])
                    if len(on)<5:continue
                    bottom=float(on[-1])
                    length=(bottom-y)/max(1.,ry)
                    if bottom<h*.965 and 2.5<length<13:columns.append((col/w,bottom/h))
                if len(columns)>=3 and np.ptp([p[1] for p in columns])<.13:
                    samples.append(dict(frame=i,points=columns))
            if samples:
                track.setdefault('furniture_occlusion_samples',[]).append(dict(start=start,end=end,samples=samples))
        start=end
