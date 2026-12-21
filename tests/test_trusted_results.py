"""TRUSTED 数据和消融实验的可证伪检查。"""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from cardiacscan.common import ROOT,load
from cardiacscan.media_audit import check_native
from cardiacscan.trusted.results import streak,check_reference
from cardiacscan.trusted.gate import first
from cardiacscan.trusted.source import ACOUSTIC
from cardiacscan.trusted.suite import scenarios


class TrialDesign(TestCase):
    def setUp(self):
        self.cfg = load(ROOT/'config.yaml')

    def group(self,name):
        return dict(scenarios(self.cfg,name,['long','transverse'],['263L','755L']))

    def test_full_fixed_keeps_steering(self):
        full,fixed = self.group('full'),self.group('full_fixed')
        for axis in ['long','transverse']:
            opts = full['full_'+axis+'_isc']
            self.assertIn('--isc',opts)
            self.assertEqual(opts+['--fixed-force'],fixed['full_'+axis+'_fixed'])

    def test_motion_threshold_runs_keep_online_control(self):
        trials = self.group('motion')
        self.assertEqual(len(trials),6)
        for axis in ['long','transverse']:
            static = trials['static_'+axis]
            self.assertNotIn('--motion',static)
            self.assertNotIn('--frozen',static)
            self.assertNotIn('--isc',static)
            self.assertIn('--force-trace',static)
            for key in ['small','yaw']:
                self.assertEqual(trials[key+'_'+axis],static+['--motion-case',key])

    def test_case_baseline_only_removes_steering(self):
        a,b = self.group('cases_base'),self.group('cases')
        self.assertEqual(len(a),4)
        for name,args in b.items():
            self.assertEqual(a[name]+['--isc'],args)

    def test_stable_segments_use_actual_ticks(self):
        flags = [1,1,0,1,1,1,1,0,1,1,1]
        ticks = np.ceil(np.arange(1,len(flags)+1)*2.5)
        observed = streak(flags,ticks,3)
        self.assertEqual(observed['count'],9)
        self.assertEqual(observed['longest'],4)
        self.assertEqual(observed['segments'],2)
        self.assertEqual(observed['first_s'],ticks[5]/125)
        self.assertEqual(observed['example_index'],4)
        self.assertTrue(observed['held'])

    def test_intermittent_or_absent_is_never_a_hold(self):
        for x in ([0,0,0],[0,1,0],[1,0,1]):
            r = streak(x,np.arange(3),2)
            self.assertIsNone(r['first_s'])
            self.assertFalse(r['held'])

    def test_camera_update_counts_are_insufficient(self):
        s = dict(stage=np.ones(3),rgbd_s=np.array([.1,.1,.2]),reference_s=np.array([.0,.0,.1]))
        with self.assertRaises(AssertionError):
            check_reference(s,False)
        self.assertEqual(check_reference(dict(s,reference_s=s['rgbd_s']),False)['matches'],3)
        self.assertEqual(check_reference(dict(s,reference_s=np.zeros(3)),True)['matches'],0)

    def test_gate_requires_distinct_exposures_and_strict_deadband(self):
        rows = [dict(exposure_s=i/30,filtered=dict(compensating=i==3,shift_mm=5.1,
                                                  angle_deg=0.,frames=i)) for i in range(1,4)]
        self.assertEqual(first(rows,'filtered',5.,5.,3),rows)
        for key,bad in [('frames',1),('shift_mm',5.)]:
            variation = [rows[0],dict(rows[1],filtered=dict(rows[1]['filtered'],**{key:bad})),rows[2]]
            with self.assertRaises(ValueError):
                first(variation,'filtered',5.,5.,3)
        with self.assertRaises(ValueError):
            first([rows[0],dict(rows[1],exposure_s=1/30),rows[2]],'filtered',5.,5.,3)
        with self.assertRaises(ValueError):
            first(rows[:2],'filtered',5.,5.,3)

    def test_native_checks_reject_different_pose_force_or_echo(self):
        rec = SimpleNamespace(info={'config':{'phantom_shift_mm':[0,0,0],'force_hz':200}})
        eye = np.eye(4)[None]
        block = dict(tick=np.array([3]),probe=eye,acoustic=ACOUSTIC[None],motion=eye,
                     u_m=np.zeros((1,2,2,2,3)),min_j=np.ones(1),bmode=np.zeros((1,3,3)),
                     fem_force_n=np.zeros(1),depth_mm=np.zeros(1))
        data = np.zeros((4,8))
        self.assertEqual(check_native(block,rec,data),0.)
        for key in ('motion','fem_force_n','bmode','depth_mm','u_m'):
            with self.subTest(key=key),self.assertRaises((AssertionError,ValueError)):
                check_native(dict(block,**{key:block[key]+1}),rec,data)
