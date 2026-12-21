from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from cardiacscan.common import transform
from cardiacscan.visual.section import cut_cells


class CrossSection(TestCase):
    def setUp(self):
        self.grid = np.stack(np.meshgrid([0.,.2,1.],[-1.,0.,.5,1.],[0.,2.,3.],indexing='ij'),axis=-1)

    def area(self,nodes,pose):
        vertices = cut_cells(nodes,pose)
        np.testing.assert_array_equal(vertices[:,1],0.)
        np.testing.assert_array_equal(vertices[:,3].reshape(-1,3),np.tile([1.,0.,0.],(len(vertices)//3,1)))
        tri = vertices.reshape(-1,3,4)[:,:,:3]
        return np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()/2

    def test_on_boundary_and_between_layers(self):
        for y in (0.,.17,-.63):
            p = np.eye(4)
            p[1,3] = y
            self.assertAlmostEqual(self.area(self.grid,p),3.,places=5)

    def test_real_deformation_and_pose(self):
        p = np.eye(4)
        p[:3,:3] = Rotation.from_euler('xyz',[.2,.3,.5]).as_matrix()
        p[:3,3] = [.2,-.1,.6]
        deformed = self.grid.copy()
        deformed[...,2] *= .9
        deformed[...,1] += .25
        self.assertAlmostEqual(self.area(transform(p,deformed),p),2.7,places=5)

    def test_outside_does_not_use_a_fabricated_slice(self):
        p = np.eye(4)
        p[1,3] = 2.
        with self.assertRaises(ValueError):
            cut_cells(self.grid,p)
