from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from cardiacscan.force_audit import trace_check, window
from cardiacscan.loop import trace_writer
from cardiacscan.suite import cases


class ForceTrace(TestCase):
    def run_check(self, values, beta=60.):
        control = dict(nominal_n=10.,minimum_n=4.,beta_per_m=beta)
        s = dict(tick=np.array([1,2]),target_n=np.array([10.,values[-1]]),force_n=np.array([9.,9.5]))
        with TemporaryDirectory() as temp:
            dest = Path(temp)/'trace.csv'
            with dest.open('w',newline='',encoding='utf8') as f:
                writer = trace_writer(f)
                writer.writerow([1,1,None,None,None,10.,9.])
                writer.writerow([2,3,*values,9.5])
            return trace_check(dest,control,s,np.ones(2,bool))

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

    def test_force_is_only_toggled_factor(self):
        options = dict(cases('force',None))
        for axis in ('long','transverse'):
            self.assertEqual(options['adaptive_'+axis]+['--fixed-force'],options['fixed_'+axis])
