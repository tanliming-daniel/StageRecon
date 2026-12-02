import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'multishot'))
from cropped_actors import head_shape, targets
from crop_geometry import place_head, projected_head


class CropGeometryTest(unittest.TestCase):
    def test_corner_mirror_and_resolution(self):
        for scale in (1,2):
            y,x=np.mgrid[:180*scale,:300*scale]/scale
            left=((x+20)**2+((y-10)/1.066)**2<80**2).astype(np.uint8)
            fits=[]
            for mask in (left,left[:,::-1]):
                yy,xx=np.nonzero(mask)
                kind,evidence=head_shape(xx,yy,mask)
                fit=targets(kind,[evidence]*5,mask.shape[1])[2]
                fits.append(fit)
            self.assertAlmostEqual(fits[0][0]+fits[1][0],mask.shape[1]-1,places=4)
            np.testing.assert_allclose(fits[0][1:],fits[1][1:])
            self.assertLess(abs(fits[0][2]/scale-80),12)

    def test_no_reference_keeps_depth_and_rotation(self):
        frame=dict(head_anchor_world=[0.,0.,3.],proxy_up_world=[0.,-1.,0.],
                   render_head_radius=.12,render_radius=.2,head_rotation_world=np.eye(3).tolist())
        cam=dict(world_to_camera_rotation=np.eye(3),world_to_camera_translation=[0.,0.,0.],
                 intrinsics=[[1500.,0.,512.],[0.,1480.,320.],[0.,0.,1.]])
        self.assertTrue(place_head(frame,cam,(-12.,20.,68.),None))
        x,y,rx,ry=projected_head(frame,cam)
        np.testing.assert_allclose([x,y,rx],[-12.,20.,68.],atol=1.e-6)
        self.assertAlmostEqual(frame['head_anchor_world'][2],3.,places=6)
        self.assertEqual(frame['head_rotation_world'],np.eye(3).tolist())

if __name__=='__main__':unittest.main()
