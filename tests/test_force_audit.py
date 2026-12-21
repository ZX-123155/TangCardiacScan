from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from cardiacscan.force_audit import trace_check, window, common_ticks
from cardiacscan.loop import trace_writer
from cardiacscan.suite import cases


class ForceTrace(TestCase):
    def run_check(self, values, beta=60., frozen=False, arc=0.,source=3):
        control = dict(nominal_n=10.,minimum_n=4.,beta_per_m=beta,timed=False)
        s = dict(tick=np.array([1,2]),target_n=np.array([10.,values[-1]]),force_n=np.array([9.,9.5]))
        s.update(arc_mm=np.array([0.,arc]),reference_s=np.ones(2))
        with TemporaryDirectory() as temp:
            dest = Path(temp)/'trace.csv'
            with dest.open('w',newline='',encoding='utf8') as f:
                writer = trace_writer(f)
                writer.writerow([1,1,None,None,None,10.,9.])
                writer.writerow([2,source,*values,9.5])
            return trace_check(dest,control,s,np.ones(2,bool),frozen=frozen,force_hz=200)

    def test_frozen_has_parameters_but_no_scan_or_blending(self):
        item = self.run_check([None,None,None,10.],frozen=True)
        self.assertEqual(item['adapted_ticks'],0)
        with self.assertRaises(ValueError):
            self.run_check([None,None,None,10.],frozen=True,arc=.1)
        with self.assertRaises(ValueError):
            self.run_check([None,None,None,10.])

    def test_rejects_monotonic_but_wrong_sensor_index(self):
        for source in (2,4,np.nan):
            with self.subTest(index=source),self.assertRaises(ValueError):
                self.run_check([None,None,None,10.],None,source=source)

    def test_exact_exponential_blend(self):
        alpha = 1-np.exp(-.06)
        item = self.run_check([.001,alpha,4.,10.-6*alpha])
        self.assertEqual(item['adapted_ticks'],1)
        self.assertAlmostEqual(item['maximum_input_mm'],1.)
        self.assertLess(item['max_formula_error_n'],1e-12)

    def test_rejects_target_not_matching_weight(self):
        with self.assertRaises(ValueError):
            self.run_check([.001,1-np.exp(-.06),4.,10.])

    def test_fixed_has_no_blend(self):
        self.assertEqual(self.run_check([None,None,None,10.],None)['adapted_ticks'],0)

    def test_own_target_and_nominal_errors_are_separate(self):
        s = dict(tick=np.array([1.,2.]), target_n=np.array([10.,9.]),force_n=np.array([10.,9.]),
                 truth_lateral_mm=np.array([1.,1.]))
        item = window(s,np.ones(2,bool),10.)
        self.assertEqual(item['mae_to_target_n'],0.)
        self.assertEqual(item['mae_to_nominal_n'],.5)

    def test_pairs_only_overlapping_follow_ticks(self):
        def servo(first,arc):
            return dict(stage=np.ones(3),tick=np.arange(first,first+3),target_n=np.array([9.7,9.8,10.]),
                        force_n=np.array([9.,10.,11.]),arc_mm=np.asarray(arc),truth_lateral_mm=np.ones(3))
        a = servo(1,[0.,1.,2.])
        b = servo(2,[1.,2.1,3.])
        paired = common_ticks(a,b,10.,.1)
        self.assertEqual(paired['ticks'],2)
        self.assertEqual(paired['adaptive']['force_max_n'],11.)
        self.assertEqual(paired['fixed']['force_max_n'],10.)
        self.assertEqual(paired['target_drop_ticks'],1)
        self.assertAlmostEqual(paired['max_arc_delta_mm'],.1)
        with self.assertRaises(ValueError):
            common_ticks(a,servo(4,[2.,3.,4.]),10.,.1)

    def test_force_is_only_toggled_factor(self):
        options = dict(cases('force',None))
        for axis in ('long','transverse'):
            self.assertEqual(options['adaptive_'+axis]+['--fixed-force'],options['fixed_'+axis])
