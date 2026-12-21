from unittest import TestCase

import numpy as np

from cardiacscan.holdout import diagnose
from cardiacscan.paired import closest, stats
from cardiacscan.suite import cases


class MatchedPositions(TestCase):
    def test_tie_uses_earlier_and_repeated_end_stays_in_bounds(self):
        axis = np.array([0., .25, .5, .75, 1., 1.])
        query = np.array([0., .375, .55, .92, 1.])
        np.testing.assert_array_equal(closest(axis, query), [0, 1, 2, 4, 4])

    def test_reject_nonmonotone_axis(self):
        with self.assertRaises(ValueError):
            closest(np.array([0., .5, .4]), np.array([.3]))

    def test_gain_and_loss_are_distinct(self):
        a = dict(phi_deg=np.array([0., np.nan, np.nan, 2.]), gray=np.array([.2]*4),
                 box_coverage=np.array([.7]*4))
        b = dict(a, phi_deg=np.array([np.nan, 2., np.nan, 0.]), steering_deg=np.array([2., 1., -2., 0.]))
        r = stats(a, b, np.ones(4, bool), 2.)
        self.assertEqual([r[k] for k in ('before', 'after', 'gained', 'lost', 'both', 'neither')],
                         [2, 2, 1, 1, 1, 1])
        self.assertEqual(r['saturated_invalid'], 2)
        self.assertEqual(r['delta_gray_mean'], 0.)

    def test_masked_reference_is_not_substituted_for_original(self):
        rows = [dict(actual=a,pred=p,masked_actual=m,coverage=c) for a,p,m,c in
                [(1.,-2.,1.,1.),(-2.,2.,2.,.75),(0.,1.,0.,1.),(None,-1.,None,.9)]]
        result = diagnose(rows, 1.)
        self.assertEqual(result['opposite'], 2)
        self.assertEqual(result['unchanged_sign_after_mask'], 1)
        self.assertEqual(result['opposite_after_mask'], 1)
        self.assertEqual(result['near_one_increment'], 1)
        self.assertEqual(result['coverage_ge_999'], 1)

    def test_rules_keep_all_other_moving_conditions(self):
        reference = dict(cases('moving', None))
        for rule in ('central', 'halves'):
            for name, args in cases(rule, None):
                key = 'moving_'+name.split('_')[1]+'_isc'
                self.assertEqual(args, reference[key]+['--rule',rule])
