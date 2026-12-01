import copy
import unittest
import numpy as np
from models.fixture_process import residual_factor,process_rate_factors
from models.fixture_strength import fit_strength,predict_rates


class ProcessTests(unittest.TestCase):
    def test_empty_or_future_observations_are_neutral(self):
        future={'gw':12,'home':'a','away':'b','home_xg':100,'away_xg':0,
                'home_expected':1.,'away_expected':1.}
        self.assertEqual(process_rate_factors([], 'A','B',12)[0],(1.,1.))
        self.assertEqual(process_rate_factors([future], 'A','B',12)[0],(1.,1.))

    def test_factor_bounds_and_no_mutation(self):
        rows=[{'gw':g,'home':'a','away':'b','home_xg':100.,'away_xg':0.,
               'home_expected':1.,'away_expected':1.} for g in range(1,12)]
        before=copy.deepcopy(rows)
        factors,_=process_rate_factors(rows,'A','B',12)
        self.assertTrue(all(.85<=v<=1.15 for v in factors))
        self.assertEqual(before,rows)
        rows.append({'gw':13,'home':'a','away':'b','home_xg':0.,'away_xg':100.,
                     'home_expected':1.,'away_expected':1.})
        self.assertEqual(factors,process_rate_factors(rows,'A','B',12)[0])

    def test_season_weight_default_is_exactly_neutral(self):
        matches=[{'season':int(i>=30),'gw':i+1,'home':'a' if i%2 else 'b',
                  'away':'b' if i%2 else 'a','hg':i%3,'ag':1,
                  'date':f'2025-09-{i//2+1:02d}T12:00:00Z'} for i in range(40)]
        before=copy.deepcopy(matches)
        a=fit_strength(matches);b=fit_strength(matches,current_season_weight=1.)
        np.testing.assert_array_equal(predict_rates(a,'A','B'),predict_rates(b,'A','B'))
        self.assertEqual(before,matches)
        for bad in (0,float('nan'),4):
            with self.assertRaises(ValueError):fit_strength(matches,current_season_weight=bad)


class DefenderRecencyTests(unittest.TestCase):
    def test_one_spike_cannot_create_a_recency_premium(self):
        from generate_predictions import robust_recent_attack_rate
        rows=[dict(round=g,minutes=90,expected_goals=(.8 if g==12 else 0.)) for g in range(8,13)]
        original=copy.deepcopy(rows)
        rate,authority=robust_recent_attack_rate(rows,'expected_goals',.08,.27,13)
        self.assertAlmostEqual(rate,.08)
        self.assertEqual(authority,0.)
        self.assertEqual(rows,original)

    def test_repeated_process_keeps_more_authority_than_one_haul(self):
        from generate_predictions import robust_recent_attack_rate
        rows=[dict(round=g,minutes=90,expected_goals=.2) for g in range(8,13)]
        rate,authority=robust_recent_attack_rate(rows,'expected_goals',.05,.2,13)
        self.assertGreater(authority,.7)
        self.assertGreater(rate,.15)
        weak,_=robust_recent_attack_rate(rows,'expected_goals',.2,.05,13)
        self.assertEqual(weak,.05)

    def test_future_observations_and_player_identity_cannot_change_authority(self):
        from generate_predictions import robust_recent_attack_rate
        rows=[dict(round=g,minutes=90,expected_goals=(.6 if g==12 else .01)) for g in range(8,13)]
        expected=robust_recent_attack_rate(rows,'expected_goals',.1,.25,13)
        self.assertEqual(expected,robust_recent_attack_rate(rows+[dict(round=13,minutes=90,expected_goals=10.)],
                         'expected_goals',.1,.25,13))
        self.assertEqual(expected,robust_recent_attack_rate([{**r,'web_name':'Other'} for r in rows],
                         'expected_goals',.1,.25,13))
