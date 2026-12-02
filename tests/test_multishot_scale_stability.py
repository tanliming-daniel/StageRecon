import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'multishot'))
from crop_geometry import place_head, projected_head
from stable_crop_scale import stabilize_run


class CropScaleTests(unittest.TestCase):
    def test_stable_contour_with_intermittent_shrunken_pose(self):
        width=640
        cam=dict(intrinsics=[[750,0,320],[0,750,240],[0,0,1]],world_to_camera_rotation=np.eye(3),
                 world_to_camera_translation=[0,0,0])
        template=dict(head_anchor_world=[0,0,3.],head_rotation_world=np.eye(3).tolist(),
                      proxy_up_world=[0,-1.,0],render_head_radius=.1,render_radius=.18)
        for side in ('left','right'):
            items=[]
            for i in range(21):
                frame=copy.deepcopy(template)
                x=607+i*.45 if side=='right' else width-1-607-i*.45
                bad=i in (4,5,6,7,11,12,13,14,18,19)
                place_head(frame,cam,(x,75 if bad else 17,26 if bad else 50),.1)
                items.append(frame)
            def profile(i,ys):
                x=607+i*.45 if side=='right' else width-1-607-i*.45
                half=50*np.sqrt(np.maximum(0.,1.-((ys-17)/(1.066*50))**2))
                return np.column_stack([ys,np.maximum(0,x-half),np.minimum(width-1,x+half)])
            cameras=[cam]*len(items)
            indices=list(range(len(items)))
            report=stabilize_run(items,cameras,indices,side,width,profile)
            self.assertIsNotNone(report)
            widths=np.asarray([projected_head(f,cam)[2] for f in items])
            self.assertLess(np.ptp(widths),.1)
            self.assertAlmostEqual(np.median(widths),50.,places=4)
            self.assertIsNone(stabilize_run(items,cameras,indices,side,width,profile))

if __name__=='__main__':
    unittest.main()
