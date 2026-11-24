import copy
import math
import unittest
import numpy as np
from models.fixture_strength import fit_strength, predict_rates, forecast
from models.fixture_venue import fit_joint_venue, joint_venue_rates
from evaluate_joint_venue import grid_at_rates


class JointVenueTests(unittest.TestCase):
    def test_zero_contrasts_reproduce_baseline_and_same_grid(self):
        model={'baseline':.2,'home_advantage':.15,'attack':{'a':.1},
               'defence':{'b':-.1},'rho':-.03}
        rates=predict_rates(model,'A','B')
        self.assertEqual(joint_venue_rates(model,'A','B'),rates)
        np.testing.assert_allclose(grid_at_rates(model,'A','B',rates,(1.6,1.1),(.5,.25,.25),.5,.5),
                                   forecast(model,'A','B',(1.6,1.1),(.5,.25,.25),.5,.5),atol=1e-15)

    def test_attack_and_concession_contrasts_reverse_at_away_venue(self):
        model={'baseline':0.,'home_advantage':0.,'attack':{},'defence':{},
               'venue_attack':{'a':.1},'venue_concede':{'a':.2}}
        h,a=joint_venue_rates(model,'A','B')
        self.assertAlmostEqual(h,math.exp(.1));self.assertAlmostEqual(a,math.exp(.2))
        h,a=joint_venue_rates(model,'B','A')
        self.assertAlmostEqual(h,math.exp(-.2));self.assertAlmostEqual(a,math.exp(-.1))

    def test_joint_fit_is_deterministic_bounded_and_does_not_mutate(self):
        matches=[{'season':0,'gw':i+1,'home':'a' if i%2 else 'b','away':'b' if i%2 else 'a',
                  'hg':2 if i%3 else 0,'ag':1,'date':f'2025-09-{i//2+1:02d}T12:00:00Z'}
                 for i in range(40)]
        original=copy.deepcopy(matches)
        baseline=fit_strength(matches)
        before=copy.deepcopy(baseline)
        a=fit_joint_venue(matches,baseline,36)
        b=fit_joint_venue(matches,baseline,36)
        self.assertEqual(a,b)
        self.assertEqual(matches,original);self.assertEqual(baseline,before)
        self.assertTrue(all(abs(v)<=.20000001 for k in ('venue_attack','venue_concede') for v in a[k].values()))
        self.assertEqual(a['training_matches'],40)
