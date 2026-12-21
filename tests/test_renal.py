from types import SimpleNamespace
from unittest import TestCase, skipUnless
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
from scipy.spatial.transform import Rotation

from cardiacscan.common import ROOT, load, setup, simulator, transform
from cardiacscan.plant import Phantom, Clock
from cardiacscan.registration import rigid_fit, apply_residual
from cardiacscan.kidney import Kidney


class Registration(TestCase):
    def test_rigid_fit_recovers_3d_placement_from_four_points(self):
        p = np.array([[-1,2,1],[1,2,1],[-1,-2,0],[1,-2,0]],float)
        t = np.eye(4)
        t[:3,:3] = Rotation.from_euler('xyz',[10,20,30],degrees=True).as_matrix()
        t[:3,3] = [22.,4.,-79.]
        np.testing.assert_allclose(rigid_fit(p,transform(t,p)),t,atol=1e-10)
        with self.assertRaises(ValueError):
            rigid_fit(np.zeros_like(p),p)
        with self.assertRaises(ValueError):
            rigid_fit(p[:3],p)

    def test_translation_changes_positions_only(self):
        xyz = np.arange(15,dtype=float).reshape(5,3)
        pose = np.tile(np.eye(3),(len(xyz),1,1))
        t = np.eye(4)
        t[2,3] = 1.5
        with TemporaryDirectory() as tmp:
            a,b = Path(tmp)/'a.npz',Path(tmp)/'b.npz'
            with a.open('wb') as stream:
                np.savez(stream,xyz=xyz,raw=pose,cmd=pose,task='long')
            apply_residual(a,b,t)
            with np.load(b,allow_pickle=False) as result:
                np.testing.assert_allclose(result['xyz'],xyz+[0.,0.,1.5])
                np.testing.assert_array_equal(result['raw'],pose)
                self.assertEqual(str(result['task']),'long')


@skipUnless(os.environ.get('TANG_INTEGRATION')=='1','需本机工程与 USForce 数据')
class TissueAndImage(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = setup()
        cls.sim = simulator(cls.cfg)

    def test_real_volume_deformation_and_supported_sector(self):
        body = Phantom(self.sim,self.cfg['control'],False)
        image = Kidney(self.cfg,body,'transverse')
        loc = self.sim.CENTER
        tip = np.r_[loc,self.sim.surface(*loc)-.005]
        body.surface.contact(tip,.005)
        # 声窗 -Y 对应横轴图表 +Y。
        r = np.diag([1.,-1.,-1.])
        m = (tip+body.shift)*1000
        self.assertIsNone(image.scan(m,r,False).phi)
        self.assertEqual(image.scan(m,r,False).gray,0.)
        result = image.scan(m,r,True)
        self.assertGreater(result.coverage,.5)
        self.assertGreater(result.gray,0.)
        direct,minimum,padded = image.score()
        self.assertLessEqual(direct,result.coverage)
        self.assertLessEqual(minimum,result.coverage)
        self.assertAlmostEqual(padded,result.gray*result.coverage)
        self.assertIs(body.surface,image.tissue.solid)
        sample = np.array([[*loc,.11],[loc[0]+.008,loc[1],.1]])
        back,valid = image.tissue.to_material(image.tissue.to_current(sample))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(sample,back,atol=1e-5)

    def test_route_units_and_orientation(self):
        for task in ('long','transverse'):
            with np.load(ROOT/'results/renal'/(task+'.npz'),allow_pickle=False) as a:
                p,arc = a['xyz'],a['arc']
                self.assertEqual(str(a['task']),task)
                self.assertEqual(set(a['lane']),set(range(9)))
                self.assertTrue((np.diff(arc)>0).all())
                np.testing.assert_allclose(np.diff(arc),np.linalg.norm(np.diff(p,axis=0),axis=1))
                for key in ('cmd','raw'):
                    np.testing.assert_allclose(np.linalg.det(a[key]),1.,atol=1e-7)
                    self.assertTrue(np.all(a[key][:,2,2]<0))


@skipUnless(os.environ.get('TANG_LMR_TESTS')=='1','需 WSL 真机控制依赖')
class RobotCode(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = setup()

    def test_real_implementation_is_used_and_hardware_blocked(self):
        from tools.vision_recon.phantom_contact_follow import ContactServoSession
        from cardiacscan.live import session_class
        cls = session_class()
        self.assertIs(cls.__base__,ContactServoSession)
        self.assertIs(cls.preflight_contact,ContactServoSession.preflight_contact)
        with self.assertRaises(TypeError):
            cls.step(SimpleNamespace(),object(),object(),None)

    def test_field_profile_mode_selection(self):
        from tools.vision_recon.phantom_contact_follow import ContactLimits
        profile = load(self.cfg['lmr']/'records/phantom_follow_profile_001.yaml')
        limits = ContactLimits.from_profile(profile)
        self.assertTrue(limits.uses_vision_after_contact(scan=True))
        self.assertFalse(limits.uses_vision_after_contact(scan=False))

    def test_frozen_profile_fails_without_explicit_negative_control(self):
        from unittest.mock import patch
        from cardiacscan.live import build
        profile = load(self.cfg['lmr']/'records/phantom_follow_profile_001.yaml')
        profile['contact']['vision_after_contact'] = False
        with patch('cardiacscan.live.load',return_value=profile):
            with self.assertRaisesRegex(ValueError,'冻结连续扫查'):
                build(self.cfg,None,Clock(),SimpleNamespace(frozen=False))
        self.assertFalse(profile['contact']['vision_after_contact'])

    def test_time_patch_removed_even_on_error(self):
        from tools.vision_recon import phantom_contact_follow as real
        clock = Clock()
        original = real.time
        with self.assertRaises(RuntimeError):
            with clock.installed():
                self.assertIs(real.time,clock)
                raise RuntimeError('测试')
        self.assertIs(real.time,original)
