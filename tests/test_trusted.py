import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates

from cardiacscan.common import ROOT,load,setup,transform,save
from cardiacscan.trusted.hd import generate,path,read,signature
from cardiacscan.trusted.source import ACOUSTIC,Rest,extension
from cardiacscan.trusted.suite import scenarios
from cardiacscan.visual.recording import Recording


class Coordinates(TestCase):
    def test_acoustic_convention(self):
        np.testing.assert_allclose(ACOUSTIC.T@ACOUSTIC,np.eye(4))
        np.testing.assert_equal(np.linalg.det(ACOUSTIC),1.)
        np.testing.assert_equal(ACOUSTIC[:3,0],[0.,1.,0.])
        np.testing.assert_equal(ACOUSTIC[:3,2],[0.,0.,1.])

    def test_nonuniform_coordinates_match_tracking_interpolator(self):
        x,y,z = np.meshgrid([0.,.5,2.],[-2.,1.,3.],[0.,4.],indexing='ij')
        grid = np.stack([x,y,z+.2*x-.3*y],axis=-1)
        rest = Rest(grid)
        xy = np.array([[0.,1.],[.25,2.],[1.,-.5],[1.,2.],[2.,3.]])
        uv = rest.coords(xy)
        self.assertEqual(uv.shape,xy.shape)
        np.testing.assert_allclose(map_coordinates(grid[:,:,-1,2],uv.T,order=1),rest.surface(*xy.T))

    def test_high_res_cache_binds_pose_and_case(self):
        data = {k:np.zeros(1) for k in ('index','acoustic','u_m','bmode','support')}
        stamp = signature(data,'first')
        self.assertNotEqual(stamp,signature(data,'second'))
        for key in data:
            self.assertNotEqual(stamp,signature(dict(data,**{key:np.ones(1)}),'first'))

    def test_streaming_accepts_only_matching_frames(self):
        pkt = {k:np.zeros(1) for k in ('acoustic','u_m','bmode','support')}
        pkt['index'] = 4
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dst = path(folder,pkt['index'])
            dst.parent.mkdir()
            with self.assertRaises(TimeoutError):
                read(folder,pkt,'A',timeout=.001)
            image = np.ones((20,20),np.uint8)
            with dst.open('wb') as f:
                np.savez_compressed(f,digest=signature(pkt,'A'),image=image)
            with self.assertRaises(ValueError):
                read(folder,pkt,'B',timeout=.01)
            np.testing.assert_array_equal(read(folder,pkt,'A',timeout=.01),image)

    def test_missing_sensor_chunk_cannot_publish_index(self):
        options = SimpleNamespace(prefill_from=None,stride=2,timeout=0,detail=None)
        src = SimpleNamespace(case='755L',identity='a',size=448,cache=lambda *_:0.)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(capture_frames=5,trusted={'case':'755L','prepared':{'native.npy':'a'}})
            save(root/'summary.json',meta)
            frame = dict(index=np.array([1,2]),tick=np.array([3,5]),fem_force_n=np.ones(2))
            with patch('cardiacscan.trusted.hd.blocks',return_value=[(frame,True)]):
                with self.assertRaisesRegex(ValueError,'末帧'):
                    generate(src,root,options)
            self.assertFalse((root/'native_hd/index.json').exists())

    def test_native_display_aspect_and_raw_frame_unchanged(self):
        dummy = SimpleNamespace(native=True,beam={'depth_mm':145.,'width_mm':156.8},hd=False,window=[45,175])
        self.assertEqual(Recording.image_box(dummy,0,0,562),(0,21,562,520))
        pixels = np.array([[0,45,110,175,250]],np.uint8)
        view = Recording.display(dummy,dict(bmode=pixels),1.)
        np.testing.assert_array_equal(view,[[0,0,127,255,255]])
        np.testing.assert_array_equal(pixels,[[0,45,110,175,250]])

    def test_sweep_conditions_change_one_factor(self):
        cfg = load(ROOT/'config.yaml')
        full = dict(scenarios(cfg,'full',['long'],[]))
        self.assertEqual(full['full_long_isc'],full['full_long_base']+['--isc'])
        short = dict(scenarios(cfg,'short',['long'],[]))
        self.assertEqual(short['fixed_long'],short['adaptive_long']+['--fixed-force'])
        self.assertNotIn('--frozen',short['adaptive_long'])
        self.assertIn('--frozen',short['frozen_long'])


@skipUnless(os.environ.get('TANG_INTEGRATION')=='1','需 Renal3D89 和 TRUSTED')
class NativeIntegration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = setup()

    def make(self,active=False):
        from cardiacscan.trusted.mechanics import MovingFEM
        return MovingFEM(self.cfg,active)

    def test_extension_isolated_even_on_error(self):
        old,cwd = sys.path[:],Path.cwd()
        marker = object()
        with patch.dict(sys.modules,{'contact':marker}):
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                with extension(self.cfg) as api:
                    self.assertIsNot(api.contact,marker)
                    raise RuntimeError('interrupt')
            self.assertIs(sys.modules['contact'],marker)
        self.assertEqual(old,sys.path)
        self.assertEqual(cwd,Path.cwd())

    def test_force_free_approach_and_unloading(self):
        b = self.make()
        dt = 1/b.cfg['force_hz']
        p = b.surface.tissue.chart @ ACOUSTIC.T
        for d,expected in [(-2.,False),(.15,True),(8.,True),(-2.,False)]:
            p[:3,3] = b.origin-[0.,0.,d*.001]
            f = b.reaction(p,0.,dt)
            self.assertEqual(f[2]>0.,expected)
            self.assertEqual(bool(np.any(b.surface.state.u)),expected)
        self.assertEqual(b.surface.stats['air'],2)
        self.assertEqual(b.surface.stats['shallow'],1)
        self.assertEqual(b.surface.stats['valid'],1)
        p[:3,3] = b.origin-[0.,0.,.016]
        with self.assertRaisesRegex(ValueError,'depth'):
            b.reaction(p,0.,dt)
        with self.assertRaisesRegex(ValueError,'步长'):
            b.reaction(p,0.,2*dt)

    def test_pose_and_six_axis_moment_use_same_frame(self):
        b = self.make(active=True)
        t = b.cfg['start_motion_s']+b.cfg['motion_period_s']/4
        p = b.surface.tissue.chart.copy()
        p[:3,3] -= [0.,0.,.009]
        probe = p @ ACOUSTIC.T
        probe[:3,3] += b.shift
        probe = b.motion(t) @ probe
        np.testing.assert_allclose(b.local(probe,t),p,atol=1e-12)
        force = b.reaction(probe,t,1/b.cfg['force_hz'])
        flange = probe.copy()
        flange[:3,3] -= .285*probe[:3,2]
        reading = b.measure(flange,probe[:3,3],force)
        R = flange[:3,:3]@b.sensor.rotation.T
        np.testing.assert_allclose(R@reading[:3],force,atol=1e-10)
        lever = (.285-b.sensor_reference)*flange[:3,2]
        np.testing.assert_allclose(R@reading[3:],np.cross(lever,force)+b.moment,atol=1e-10)
        self.assertGreater(np.linalg.norm(b.moment),0.)
        self.assertTrue(np.all(abs(b.surface.state.top())[:,:,:2].max(axis=(0,1))>0.))

    def test_reshaping_and_stale_field(self):
        b = self.make()
        p = b.surface.tissue.chart @ ACOUSTIC.T
        p[:3,3] = b.origin-[0,0,.008]
        b.reaction(p,0.,.005)
        snap = b.surface.state
        p[:3,3] = b.origin+[0,0,.01]
        b.reaction(p,.005,.005)
        self.assertFalse(b.surface.state.u.any())
        self.assertGreater(abs(snap.u).max(),0.)
        self.assertEqual(snap.u.shape,(25,21,9,3))

    def test_native_not_coupled_and_no_labels_in_reading(self):
        from cardiacscan.trusted.imaging import NativeEcho
        b = self.make()
        e = NativeEcho(self.cfg,b,'long','755L')
        p = b.surface.tissue.chart @ ACOUSTIC.T
        p[:3,3] = b.origin-[0,0,.009]
        b.reaction(p,0.,.005)
        pos,r = p[:3,3]*1000,p[:3,:3]
        self.assertIsNone(e.scan(pos,r,False).phi)
        self.assertFalse(e.frame[0].any())
        a = e.scan(pos,r,True)
        self.assertGreater(a.coverage,.8)
        self.assertIsNotNone(a.phi)
        original = e.volume.slice
        def erase_mask(*args):
            out = original(*args)
            out['seg'].fill(0)
            return out
        with patch.object(e.volume,'slice',side_effect=erase_mask):
            self.assertEqual(e.scan(pos,r,True),a)
            self.assertFalse(e.score()[-2])
        np.testing.assert_allclose(e.packet()['acoustic'][:3,:3],np.diag([1.,-1.,-1.]))

    def test_calibrated_solver_equivalence(self):
        from cardiacscan.trusted.accel import BIN
        from cardiacscan.trusted.equivalence import validate,samples
        check = validate(self.cfg,'755L',samples(self.cfg,6),fast=BIN.is_file())
        self.assertEqual(check['max_abs_error']['gray'],0.)

    def test_deformed_surface_uv_and_probe_parts(self):
        from cardiacscan.visual.native import probe_shapes,volume_bytes
        from cardiacscan.trusted.source import reference
        grid = reference(self.cfg).grid
        store = np.frombuffer(volume_bytes(grid),dtype='f').reshape(*grid.shape[:3][::-1],3)
        np.testing.assert_allclose(store.transpose(2,1,0,3),grid,atol=1e-7)
        with extension(self.cfg) as api:
            parts = probe_shapes(api.probe.build_parts,.22)
        self.assertEqual(len(parts),5)
        self.assertTrue(all(s.parent=='acoustic' for s in parts))
        glass = parts[0].mesh
        np.testing.assert_allclose(np.ptp(glass[:,:2],axis=0),[.065,.034],atol=1e-6)
        self.assertAlmostEqual(glass[:,2].max(),0.)
        self.assertTrue(np.isfinite(glass).all())
