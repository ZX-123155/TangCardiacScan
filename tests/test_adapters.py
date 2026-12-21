from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from cardiacscan.common import ROOT, load, transform
from cardiacscan.evaluate import timing, verify_servo
from cardiacscan.holdout import describe, retain
from cardiacscan.loop import record
from cardiacscan.plant import Clock, MemoryArm, Phantom, Watch


class NumericalAdapters(TestCase):
    def setUp(self):
        self.ctrl = load(ROOT/'config.yaml')['control']
        self.clock = Clock()

    def test_feedback_not_desired_probe(self):
        origin = SimpleNamespace(point=np.zeros(3),normal=np.array([0.,0.,1.]))
        body = SimpleNamespace(reference_truth=lambda t:np.eye(4))
        session = SimpleNamespace(contact_goal=np.eye(4),scan_motion=None,
                  scan_route=SimpleNamespace(target_at=lambda a,t:origin),
                  scan_pose_monitor=SimpleNamespace(compensating=False),
                  watch=SimpleNamespace(steering=0.,obs=SimpleNamespace(frame=SimpleNamespace(timestamp=99.95))))
        values = dict(contact_phase='follow',normal_force_n=9.8,actual_gap_m=-.004,
                      rtde_stamp_s=100.,vision_stamp_s=99.95,force_received_estimated_monotonic_s=100.)
        actual = np.diag([1.,-1.,-1.,1.])
        actual[:3,3] = [.003,.004,-.004]
        row = record(self.clock,session,values,body,actual,SimpleNamespace(index=0,hz=200))
        self.assertAlmostEqual(row[6],5.)
        self.assertAlmostEqual(row[7],0.)
        np.testing.assert_allclose(row[14:17],actual[:3,3])

    def test_in_memory_feedback_only(self):
        model = SimpleNamespace(fk=lambda q:np.eye(4),check_q=lambda q:None)
        arm = MemoryArm(model,self.clock,np.zeros(6))
        with self.assertRaises(ValueError):
            arm.servoJ(np.zeros(6),0,0,.1,0,0)
        with self.assertRaises(ValueError):
            arm.servoJ(np.full(6,np.nan),0,0,.008,0,0)
        arm.servoJ(np.full(6,.008),0,0,.008,0,0)
        np.testing.assert_allclose(arm.getActualQd(),1.)
        self.assertEqual(arm.sent,1)

    def test_pose_cache_has_fresh_exposure_only_at_depth_rate(self):
        body = SimpleNamespace(cfg=self.ctrl,binding=np.eye(4),motion=lambda t:np.eye(4),tracker=None)
        target = SimpleNamespace(probe=np.eye(4))
        scan = SimpleNamespace(target_at=lambda arc,transform:target)
        w = Watch(body,self.clock,scan,np.eye(4),{})
        stamps = []
        for tick in range(1,126):
            self.clock.tick = tick
            obs = w.follow_preview_snapshot()[0]
            self.assertIs(obs,w.follow_preview_snapshot()[0])
            stamps.append(obs.frame.timestamp)
            self.assertGreaterEqual(self.clock.monotonic()-stamps[-1],.032-1e-10)
        # 包含开始前已曝光的一帧，首、尾曝光间隔正好一秒。
        exposures = np.unique(stamps)
        self.assertEqual(len(exposures)-1,self.ctrl['depth_hz'])
        np.testing.assert_allclose(np.diff(exposures),1/self.ctrl['depth_hz'])

    def test_motion_rotates_around_phantom_center(self):
        model = SimpleNamespace(CONFIG=dict(block_top_m=.14),CENTER=np.array([.4,-.25]),
                SRI=dict(reference_z_m=0.),SoftKidney=lambda cfg:SimpleNamespace(cfg=cfg),FlangeSensor=object)
        p = Phantom(model,self.ctrl,True)
        t = self.ctrl['start_motion_s']
        np.testing.assert_array_equal(p.motion(t),np.eye(4))
        moved = p.motion(t+self.ctrl['motion_period_s']/4)
        np.testing.assert_allclose((transform(moved,p.origin)-p.origin)*1000,[6.5,0,.45],atol=1e-10)

    def test_ground_truth_removes_registration_but_preserves_motion(self):
        model = SimpleNamespace(CONFIG=dict(block_top_m=.14),CENTER=np.array([.4,-.25]),
                SRI=dict(reference_z_m=0.),SoftKidney=lambda cfg:SimpleNamespace(cfg=cfg),FlangeSensor=object)
        err = np.eye(4)
        err[:2,:2] = [[0.,-1.],[1.,0.]]
        err[:3,3] = [.25,-.5,1.]
        p = Phantom(model,self.ctrl,True,err)
        xyz = np.array([400.,-250.,140.])
        plan = transform(err,xyz)*.001+p.shift
        for t in (0.,51.):
            actual = transform(p.reference_truth(t),plan)
            np.testing.assert_allclose(actual,transform(p.motion(t),xyz*.001+p.shift),atol=1e-12)

    def test_three_clocks_and_frozen_reference(self):
        t = np.arange(20)/125+100
        s = dict(rtde_s=t,rgbd_s=t-.05,reference_s=np.full(20,98.),
                 force_s=t-.002,force_source_s=t-.002)
        mask = np.ones(20,bool)
        result = timing(s,mask)
        self.assertEqual(result['reference_frames'],1)
        self.assertAlmostEqual(result['triple_span_ms']['max'],50.)
        self.assertGreater(result['reference_age_ms']['max'],2000.)
        s['rgbd_s'][3] = t[3]+.02
        with self.assertRaises(ValueError):
            timing(s,mask)

    def test_reject_missing_tick_or_release_clearance(self):
        s = dict(tick=np.arange(1,8),rtde_s=np.arange(7)/125,interval_s=np.full(7,.008),arc_mm=np.arange(7))
        report = dict(steps=7,released=True,reached=True,last_gap_mm=40,length_mm=6,options={'frozen':False})
        verify_servo(s,report)
        with self.assertRaises(ValueError):
            verify_servo(s,dict(report,last_gap_mm=39.99))
        with self.assertRaises(ValueError):
            verify_servo(s,dict(report,options={'frozen':True}))
        with self.assertRaises(ValueError):
            verify_servo(dict(s,tick=np.arange(2,9)),report)


class HoldoutChecks(TestCase):
    def test_held_rows_do_not_contribute_to_volume(self):
        rows = np.ones(16,dtype=[('us','u1',(2,2)),('pose','f4',6),('stage','i1')])
        rows['us'][5:10] = 123
        selected = retain(rows,np.r_[0:3,12:16])
        np.testing.assert_array_equal(rows['pose'],selected['pose'])
        self.assertEqual(selected['us'][3:12].sum(),0)
        self.assertEqual(selected['stage'][3:12].sum(),0)
        self.assertEqual(int(rows['us'][7,0,0]),123)

    def test_sign_zero_and_invalid_are_separate(self):
        a = describe([dict(actual=x,pred=y) for x,y in
                      [(0,0),(1,2),(2,-1),(0,2),(None,0),(None,None)]])
        self.assertEqual((a['total'],a['paired'],a['same_direction'],a['opposite'],a['zero_disagreement']),
                         (6,4,2,1,1))
        self.assertAlmostEqual(a['angle_mae_deg'],1.5)
