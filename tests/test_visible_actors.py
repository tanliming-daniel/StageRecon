import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'multishot'))
from visible_actors import repair_visible, recoverable, bridge_visible_heads
from crop_geometry import projected_head


class VisibleActorTest(unittest.TestCase):
    def test_face_fallback_stays_inside_observed_person_runs(self):
        times=list(range(30))+list(range(40,62))
        people={i:{'bbox_xyxy':[i,5,i+40,120]} for i in times}
        direct={i:np.array([30.+i,35.,12.]) for i in times if not 10<=i<=19}
        poses={i:{'xyz':[[0.,0.,4.]]*10,'uv':[[i+30,38]]*10,'support':[4]*16}
               for i in times if i%3==0}
        cameras=[{'intrinsics':[[500.,0,160],[0,500.,90],[0,0,1]]}]*62
        dense=bridge_visible_heads(direct,poses,people,cameras)
        np.testing.assert_allclose(dense[16],[46,35,12])
        self.assertFalse(any(i in dense for i in range(30,40)))

    def test_fragment_cannot_spawn_duplicate(self):
        valid=set(range(18))
        self.assertFalse(recoverable(3,valid,valid,[set(range(20,32))],range(0,18,3)))
        self.assertFalse(recoverable(3,valid,valid,[valid],[]))
        self.assertTrue(recoverable(3,valid,valid,[valid],range(0,18,3)))

    def test_confirmed_orphan_keeps_one_object_across_missing_shot(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for n in ('fullsam','heads'):(d/n).mkdir()
            def save(name,data):(d/name).write_text(json.dumps(data))
            cam={'intrinsics':[[400,0,120],[0,400,75],[0,0,1]],'world_to_camera_rotation':np.eye(3).tolist(),
                 'world_to_camera_translation':[0,0,0]}
            cams=[dict(cam,frame_name=f'{i}.jpg') for i in range(24)]
            save('camera_track.json',dict(frames=cams,scene_frame=dict(units_per_meter=1)))
            save('shots.json',[dict(key='a',lo=100,hi=117),dict(key='b',lo=118,hi=123)])
            save('identity.json',[dict(shot=s,local=0,sequence_id=0,sam_id=0) for s in ('a','b')])
            common=dict(proxy_up_world=[0,-1,0],head_anchor_world=[0.,-.2,4.],
                        position_world=[0,0,4],proxy_center_world=[0,0,4],render_radius=.2,
                        render_head_radius=.1,render_height=1.7,head_rotation_world=np.eye(3).tolist())
            save('actor_tracks.json',dict(proxy_convention={'height_world':1.7,'up_world':[0.,-1.,0.]},
                 tracks=[dict(track_id=0,frames=[dict(common,frame_index=i) for i in range(24)])]))
            sam=[];heads=[];body=[]
            for tid,x,last in [(0,65,24),(2,165,18)]:
                head=np.zeros((150,240),np.uint8);cv2.ellipse(head,(x,35),(14,16),0,0,360,255,-1)
                mask=head.copy();cv2.rectangle(mask,(x-23,50),(x+23,140),255,-1)
                a,b=d/f'p{tid}.png',d/f'h{tid}.png'
                cv2.imwrite(str(a),mask);cv2.imwrite(str(b),head)
                def track(path):return dict(track_id=tid,frames=[dict(frame_index=i,mask=str(path),score=.95,
                                                 bbox_xyxy=[x-24,19,x+24,140]) for i in range(last)])
                sam.append(track(a));heads.append(track(b))
                for i in range(0,last,4):
                    xyz=[[0.,0.,3.9],[0,0,4],[0,0,4],[.06,0,4],[-.06,0,4]]+[[0.,.15,4.]]*5
                    uv=[[x,35]]*5+[[x-20,57],[x+20,57]]+[[x,100]]*3
                    body.append(dict(frame=i,track=tid,xyz=xyz,uv=uv,support=[4]*16,head_rotation=np.eye(3).tolist()))
            save('fullsam/person_tracks.json',dict(tracks=sam));save('heads/person_tracks.json',dict(tracks=heads))
            save('body.json',dict(rows=body))
            report=repair_visible(d,d)
            self.assertEqual([r['track_id'] for r in report['recovered']],[2])
            tr=json.loads((d/'actor_tracks.json').read_text())['tracks'][-1]
            self.assertEqual(len(tr['frames']),24)
            self.assertAlmostEqual(projected_head(tr['frames'][5],cam)[0],165,delta=2)
            self.assertEqual(tr['frames'][23]['head_anchor_world'],tr['frames'][17]['head_anchor_world'])
            self.assertEqual(tr['frames'][23]['observation_status'],'hold')

if __name__=='__main__':unittest.main()
