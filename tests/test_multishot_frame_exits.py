from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'multishot'))
from frame_exits import resolve_frame_exits


def scene(right=False, interior=False):
    n=18
    tracks={'tracks':[{'track_id':4,'frames':[dict(head_anchor_world=[0.,0.,3.],proxy_up_world=[0.,-1.,0.],
                render_head_radius=.15,render_radius=.22,render_height=1.7) for i in range(n)]}]}
    cam=dict(world_to_camera_rotation=[[1,0,0],[0,1,0],[0,0,1]],world_to_camera_translation=[0,0,0],intrinsics=[[500,0,320],[0,500,180],[0,0,1]])
    cameras=dict(resolution=dict(width=640,height=360),frames=[cam]*n)
    boxes=[]
    for i,w in [(0,120),(1,90),(2,60),(3,30),(4,9),(13,12),(14,36),(15,60),(16,90),(17,120)]:
        x=60 if interior else 0
        a,b=(640-1-w-x,640-1-x) if right else (x,x+w)
        boxes.append(dict(frame_index=i,bbox_xyxy=[a,0,b,359],score=.9))
    return (tracks,cameras,[dict(key='a',lo=100,hi=117)],
            [dict(shot='a',sam_id=9,sequence_id=4)],dict(tracks=[dict(track_id=9,frames=boxes)]))


class FrameExitTests(unittest.TestCase):
    def test_source_id_and_mirrored_exit(self):
        for right in (False,True):
            args=scene(right=right)
            report=resolve_frame_exits(*args)
            self.assertEqual(len(report['exits']),1)
            self.assertEqual(report['exits'][0]['side'],'right' if right else 'left')
            for f in args[0]['tracks'][0]['frames'][5:13]:
                self.assertEqual(f['observation_status'],'out_of_frame')
                self.assertEqual(f['render_radius'],.22)
                self.assertGreater(f['head_anchor_world'][0]*(1 if right else -1),1.)

    def test_occlusion_and_cut_keep_world_pose(self):
        interior=scene(interior=True)
        self.assertEqual(resolve_frame_exits(*interior)['exits'],[])
        actors,cams,shots,ids,boxes=scene()
        report=resolve_frame_exits(actors,cams,[dict(key='a',lo=0,hi=8),dict(key='b',lo=9,hi=17)],
                                   ids+[dict(shot='b',sam_id=9,sequence_id=4)],boxes)
        self.assertEqual(report['exits'],[])
        self.assertEqual(actors['tracks'][0]['frames'][7]['head_anchor_world'],[0.,0.,3.])
