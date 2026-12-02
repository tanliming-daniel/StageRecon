from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'multishot'))
from proxy_lower_extent import fixed_lower_length, lower_silhouette


class LowerExtentTests(unittest.TestCase):
    def test_disconnected_border_fragment_is_not_torso(self):
        mask=np.zeros((160,160),np.uint8)
        mask[10:105,40:85]=255
        mask[110:,40:70]=255
        head=(65.,22.,9.,9.)
        self.assertEqual(lower_silhouette(mask,head)['kind'],'possible_foot')
        mask[90:,40:85]=255
        self.assertEqual(lower_silhouette(mask,head)['kind'],'clipped')

    def test_clipped_bottom_extends_render_only_unless_feet_have_support(self):
        camera={'world_to_camera_rotation':np.eye(3),'world_to_camera_translation':[0,0,0],
                'intrinsics':[[500,0,320],[0,500,180],[0,0,1]]}
        cams=[camera]*16
        rows=[dict(i=i,kind='clipped',x=.5,y=1.) for i in [0,4,8,12]]
        for ground in (False,True):
            frames=[dict(render_height=1.7,render_radius=.22,head_anchor_world=[0,-1.,3.],
                         proxy_up_world=[0,-1.,0]) for i in range(16)]
            samples=rows+([dict(i=15,kind='possible_foot',x=.5,y=.75)] if ground else [])
            result=fixed_lower_length(frames,cams,dict(start=0,end=16,lower_samples=samples),
                         lambda camera:lambda x,y:(SimpleNamespace(name='Floor mesh'),3.,1.),640,360)
            self.assertTrue(all(f['render_height']==1.7 and f['render_radius']==.22 for f in frames))
            if ground:
                self.assertNotIn('render_lower_extent',frames[0])
            else:
                self.assertGreater(result['render_length'],1.7)
                self.assertEqual(len({f['render_lower_extent'] for f in frames}),1)
