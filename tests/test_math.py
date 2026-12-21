from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from cardiacscan.common import ROOT, load, transform, unit
from cardiacscan.isc import invalid_sides, Reading, Window, update
from cardiacscan.paths import basis, connect, fit_lanes, fit_slice, frames
from cardiacscan.pose import fit_camera
from cardiacscan.renal_plan import kidney_roi


class Geometry(TestCase):
    def setUp(self):
        self.cfg = load(ROOT/'config.yaml')
        self.xy = np.array([22.,-7.])
        self.eye = np.eye(4)

    def test_camera_handedness_and_reprojection(self):
        p = np.array([[-1,2,10],[1,2,10],[-1,-2,10],[1,-2,10]],float)
        camera = fit_camera(p,670.)
        self.assertAlmostEqual(np.linalg.det(camera[:3,:3]),1)
        self.assertAlmostEqual(camera[2,3],680.)
        np.testing.assert_allclose(transform(np.linalg.inv(camera),p)[:,2],670.)
        with self.assertRaises(ValueError):
            fit_camera(p[[1,0,2,3]],670.)

    def test_reject_degenerate_geometry(self):
        for p in (np.zeros((4,3)),np.full((4,3),np.nan),np.eye(3)):
            with self.assertRaises(ValueError):
                fit_camera(p,670.)
        with self.assertRaises(ValueError):
            unit(np.zeros(3))

    def test_last_lane_through_center(self):
        for task,direction in [('long',[1,0,0]),('transverse',[0,-1,0])]:
            frame,w,h = kidney_roi(self.xy,task,self.cfg['kidney'])
            np.testing.assert_allclose(transform(frame,np.array([w/2,h,0.])),[*self.xy,0])
            np.testing.assert_allclose(frame[:3,0],direction,atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(frame[:3,:3]),1)
        with self.assertRaises(ValueError):
            kidney_roi(self.xy,'other',self.cfg['kidney'])

    def test_rational_basis_partition(self):
        t = np.linspace(0,1,211)
        a = basis(t,20,3,np.linspace(.1,3,20))
        self.assertGreaterEqual(a.min(),0)
        np.testing.assert_allclose(a.sum(1),1.)
        np.testing.assert_array_equal([a[0,0],a[-1,-1]],[1,1])

    def test_fit_exact_quadratic(self):
        x = np.linspace(0,40,201)
        p = np.c_[x,np.ones(len(x)),100.-.01*x*x]
        curve,info = fit_slice(p,40.,1.,self.eye,self.cfg['path'])
        self.assertLess(info['rmse_mm'],.01)
        np.testing.assert_allclose(curve[:,2],100.-.01*curve[:,0]**2,atol=1e-5)
        with self.assertRaises(ValueError):
            fit_slice(p[:10],40.,1.,self.eye,self.cfg['path'])
        with self.assertRaises(ValueError):
            fit_slice(np.zeros_like(p),40.,1.,self.eye,self.cfg['path'])

    def test_alternating_translation_keeps_probe_orientation(self):
        cfg = dict(self.cfg['path'],neighbors=25,samples=300)
        x,y = np.meshgrid(np.linspace(0,40,81),np.arange(0,22,1.))
        xyz = np.c_[x.ravel(),y.ravel(),np.full(x.size,100.)]
        lanes,_ = fit_lanes(xyz,(self.eye,40.,21.),np.array([20,10,450]),cfg)
        p,raw,r,ids = connect(lanes,cfg)
        for poses in (raw,r):
            np.testing.assert_allclose(np.linalg.det(poses),1.)
            np.testing.assert_allclose(poses[:,:,2],np.tile([0,0,-1.],(len(p),1)),atol=1e-9)
            self.assertTrue((poses[:,0,1]>.9999).all())
        self.assertGreater(np.diff(p[ids==1,0]).min(),0)
        self.assertLess(np.diff(p[ids==2,0]).max(),0)
        self.assertLessEqual(np.linalg.norm(np.diff(p,axis=0),axis=1).max(),cfg['step_mm']+1e-7)

    def test_probe_axis_sign(self):
        r = frames(np.array([[1.,0,0]]),np.array([[0.,0,1]]))[0]
        beam = r @ Rotation.from_euler('x',1.,degrees=True).as_matrix()[:,2]
        self.assertLess(beam @ r[:,1],0)


class ServoMath(TestCase):
    def setUp(self):
        cfg = load(ROOT/'config.yaml')
        self.w = Window(cfg['isc'])
        self.ctrl = cfg['control']

    def values(self,lo,hi):
        return np.where((self.w.indices>=lo)&(self.w.indices<hi),130,10).astype('uint8')

    def test_sector_integration_and_mirror(self):
        self.assertEqual(len(self.w.count),24)
        first = self.w.read(self.values(4,23))
        last = self.w.read(self.values(1,20))
        self.assertEqual((first.left,first.right),(4,1))
        self.assertAlmostEqual(first.phi,-3*self.w.alpha/2)
        self.assertAlmostEqual(first.phi,-last.phi)
        self.assertEqual(self.w.read(self.values(2,22)).phi,0.)

    def test_no_turn_for_uncoupled_dark_uniform_or_sparse_data(self):
        a = self.values(3,22)
        for p in (np.zeros_like(a),a//7,np.full_like(a,80)):
            self.assertIsNone(self.w.read(p).phi)
        denied = self.w.read(a,.69)
        self.assertIsNone(denied.phi)
        self.assertEqual(update(.35,denied,self.ctrl),.35)
        self.assertIsNone(self.w.read(a,valid=self.w.indices!=5).phi)
        self.assertEqual(self.w.read(a,valid=np.zeros_like(a,bool)).gray,0)

    def test_mask_excludes_missing_pixels_from_gray(self):
        px = self.values(2,21)
        mask = np.arange(len(px))%4!=0
        px[~mask] = 255
        observed = self.w.read(px,valid=mask,min_sector=.6)
        self.assertAlmostEqual(observed.gray,float(px[mask].mean()/255))
        self.assertIsNotNone(observed.phi)
        self.assertIsNone(self.w.read(px,valid=mask,min_sector=.9).phi)

    def test_saturation_slew_and_invalid_types(self):
        ctrl = self.ctrl
        large = Reading(.2,80.,0,8,1.)
        self.assertAlmostEqual(update(0.,large,ctrl),ctrl['slew_deg_s']/ctrl['update_hz'])
        self.assertAlmostEqual(update(ctrl['max_steer_deg'],large,ctrl),ctrl['max_steer_deg'])
        with self.assertRaises(ValueError):
            self.w.read(self.values(1,6).astype(float))
        with self.assertRaises(ValueError):
            self.w.read(self.values(1,6),valid=np.ones(3,bool))

    def test_invalid_counts_with_broken_runs(self):
        zones = np.array([0,1,0,0,1,1,0,1,1,0],bool)
        self.assertEqual(invalid_sides(zones,'central'),(2,1))
        self.assertEqual(invalid_sides(zones,'edge'),(1,1))
        self.assertEqual(invalid_sides(zones,'halves'),(3,2))
        with self.assertRaises(ValueError):
            invalid_sides(zones,'unknown')
