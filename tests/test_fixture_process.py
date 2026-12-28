import copy
import unittest
import numpy as np
from models.fixture_process import residual_factor,process_rate_factors
from models.fixture_strength import fit_strength,predict_rates


class ProcessTests(unittest.TestCase):
    def test_market_freshness_requires_a_new_known_result(self):
        from models.fixture_outcomes import market_evidence_freshness
        rows=[dict(home='a',away='c',date='2026-12-06T12:00:00Z'),
              dict(home='b',away='d',date='2026-12-10T12:00:00Z')]
        f=lambda timestamp,cutoff:market_evidence_freshness(rows,'A','B',timestamp,cutoff)
        self.assertEqual(f(None,'2026-12-08T12:00:00Z'),1.)
        self.assertEqual(f('2026-12-05T12:00:00Z','2026-12-08T12:00:00Z'),.5)
        self.assertEqual(f('2026-12-06T14:00:00Z','2026-12-06T14:30:00Z'),1.)
        self.assertEqual(f('2026-12-06T16:00:00Z','2026-12-08T12:00:00Z'),1.)

    def test_neutral_freshness_leaves_the_complete_grid_unchanged(self):
        from models.fixture_strength import forecast
        base=dict(baseline=.2,home_advantage=.1,attack={},defence={},rho=0.)
        expected=forecast(base,'a','b',[1.8,1.1],[50.,25.,25.],.5,.5)
        np.testing.assert_array_equal(expected,forecast({**base,'post_market_results':True},
            'a','b',[1.8,1.1],[50.,25.,25.],.5,.5,market_freshness=1.))
        changed=forecast({**base,'post_market_results':True},'a','b',
                        [1.8,1.1],[50.,25.,25.],.5,.5,market_freshness=.5)
        self.assertAlmostEqual(float(changed.sum()),1.)
        self.assertGreater(float(changed.min()),0.)
        self.assertFalse(np.allclose(expected,changed))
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

    def test_joint_venue_refit_retains_current_season_authority(self):
        from datetime import datetime,timedelta,timezone
        from models.fixture_venue import fit_joint_venue,joint_venue_rates
        start=datetime(2025,8,1,tzinfo=timezone.utc)
        matches=[]
        for i in range(40):
            current=i>=30;home_a=i%2==0
            ga,gb=(3,0) if current else (0,2)
            matches.append(dict(season=int(current),gw=i+1,
                home='a' if home_a else 'b',away='b' if home_a else 'a',
                hg=ga if home_a else gb,ag=gb if home_a else ga,
                date=(start+timedelta(days=i)).isoformat()))
        baseline=fit_strength(matches)
        original=copy.deepcopy(baseline)
        neutral=fit_joint_venue(matches,baseline)
        explicit=fit_joint_venue(matches,{**baseline,'current_season_weight':1.})
        np.testing.assert_array_equal(joint_venue_rates(neutral,'a','b'),
                                      joint_venue_rates(explicit,'a','b'))
        weighted=fit_joint_venue(matches,{**baseline,'current_season_weight':3.})
        self.assertGreater(joint_venue_rates(weighted,'a','b')[0],
                           joint_venue_rates(neutral,'a','b')[0]+.01)
        self.assertEqual(baseline,original)
        with self.assertRaises(ValueError):
            fit_joint_venue(matches,{**baseline,'current_season_weight':float('nan')})


class MinutesAndEmergingTests(unittest.TestCase):
    def test_risk_distribution_keeps_dnp_zero_and_cs_requires_sixty_minutes(self):
        from utils.selection_risk import _floor_ceiling_diagnostics
        def number(value, default=0.):
            return float(value) if value is not None else default
        comp=dict(appearance=.75,clean_sheet=1.,goal=0.,assist=0.,defcon=0.,saves=0.,
                  availability_multiplier=1.,cs_probability=100.,
                  minutes_probabilities_if_available=dict(play=.5,sixty_plus=.25))
        p=dict(position='DEF',predicted_xP=1.75,xp_components_by_gw={'GW15':comp})
        result=_floor_ceiling_diagnostics(p,number)
        self.assertEqual(result['floor_p20'],0.)
        self.assertEqual(result['chance_5_plus'],25.)
        comp['availability_multiplier']=.5;comp['appearance']=.375;comp['clean_sheet']=.5
        p['predicted_xP']=.875
        self.assertEqual(_floor_ceiling_diagnostics(p,number)['chance_5_plus'],12.5)

    def test_rotation_is_not_full_appearance_or_cs_eligibility(self):
        from generate_predictions import minutes_probabilities
        rows=[dict(round=i+1,minutes=m,starts=int(m>=60))
              for i,m in enumerate([90,11,90,17,90,11])]
        q=minutes_probabilities(rows,65.,7)
        self.assertLess(q['sixty_plus'],.75)
        self.assertLess(q['appearance_points'],1.75)
        self.assertAlmostEqual(q['play']+q['dnp'],1.)
        self.assertAlmostEqual(q['start']+q['cameo'],q['play'])
        self.assertEqual(q,minutes_probabilities(rows+[dict(round=7,minutes=90)],65.,7))

    def test_available_probability_is_not_applied_twice(self):
        from generate_predictions import minutes_probabilities
        rows=[dict(round=i,minutes=90,starts=1) for i in range(1,7)]
        q=minutes_probabilities(rows,84.,7,play_probability=.95,start_probability=.9)
        self.assertEqual(q['play'],.95)
        self.assertLessEqual(q['sixty_plus'],q['play'])
        self.assertEqual(minutes_probabilities(rows,0.,7)['appearance_points'],0.)
        lo=minutes_probabilities([],59.99,7)['appearance_points']
        hi=minutes_probabilities([],60.01,7)['appearance_points']
        self.assertLess(hi-lo,.001)

    def test_emerging_requires_repeatable_process_and_new_role(self):
        from utils.shared_team_optimizer import emerging_player_evidence
        def player(rates):
            return dict(next_gameweek=7,current_season_history=[
                dict(round=i+1,minutes=(20 if i<3 else 90),starts=int(i>=3),
                     expected_goals=(0 if i<3 else rates[i-3]),expected_assists=0)
                for i in range(6)])
        genuine=player([.35,.4,.3]);spike=player([0.,0.,2.])
        self.assertTrue(emerging_player_evidence(genuine,7)['emerging'])
        self.assertFalse(emerging_player_evidence(spike,7)['emerging'])
        original=copy.deepcopy(genuine)
        genuine['current_season_history'].append(dict(round=7,minutes=0))
        self.assertEqual(emerging_player_evidence(original,7),emerging_player_evidence(genuine,7))

    def test_early_candidate_still_needs_a_good_upcoming_fixture(self):
        from utils.shared_team_optimizer import player_selection_evidence
        p=dict(element_type=3,total_points=20,next_gameweek=7,expected_minutes=70.,form=4.,
               current_season_history=[dict(round=i+1,minutes=(20 if i<3 else 90),
                   starts=int(i>=3),expected_goals=.4,expected_assists=0,total_points=4) for i in range(6)],
               dynamic_opponent_fdr_by_gw={'GW7':2.,'GW8':3.,'GW9':3.})
        self.assertTrue(player_selection_evidence(p,[p],[7,8,9])['incoming_good'])
        p['dynamic_opponent_fdr_by_gw']['GW7']=5.
        self.assertFalse(player_selection_evidence(p,[p],[7,8,9])['incoming_good'])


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


class AttackingMatchupTests(unittest.TestCase):
    def test_venue_factors_discount_persistent_weakness_only_at_matching_venue(self):
        from utils.matchup_context import attacking_venue_factors

        history = [
            dict(round=gw, minutes=90, was_home=gw % 2 == 0,
                 expected_goals=0.9 if gw % 2 == 0 else 0.2,
                 bonus=2 if gw % 2 == 0 else 0)
            for gw in range(1, 13)
        ]
        away = attacking_venue_factors(history, 13, False)
        self.assertAlmostEqual(away[0], 0.78)
        self.assertLess(away[1], 1.0)
        self.assertEqual((1.0, 1.0), attacking_venue_factors(history, 13, True))
        self.assertEqual((1.0, 1.0), attacking_venue_factors(history, 13, None))
        self.assertEqual((1.0, 1.0), attacking_venue_factors(history[:4], 13, False))
        future = dict(round=13, minutes=90, was_home=False, expected_goals=10, bonus=3)
        self.assertEqual(away, attacking_venue_factors(history + [future], 13, False))
        improved_away = [
            {**row, "expected_goals": 0.8}
            if not row["was_home"] and row["round"] >= 7 else row
            for row in history
        ]
        self.assertEqual(1.0, attacking_venue_factors(improved_away, 13, False)[0])

    def test_concentrated_haul_is_discounted_only_for_a_stronger_defence(self):
        from utils.matchup_context import attacking_matchup_factor, attacking_matchup_history

        records = [
            (1, "brentford", "coventry city", 3, 1, 3.0, 1.0),
            (4, "aston villa", "coventry city", 3, 1, 3.0, 1.0),
            (2, "liverpool", "leeds", 1, 0, 1.0, 0.4),
            (3, "liverpool", "everton", 1, 0, 1.0, 0.4),
        ]
        future_fixture = (5, "liverpool", "aston villa", 1, 7, 1.0, 7.0)
        matchups = attacking_matchup_history(records, 5)
        self.assertEqual(matchups, attacking_matchup_history(records + [future_fixture], 5))

        appearances = [
            dict(round=gw, minutes=90, was_home=True, expected_goals=xg, expected_assists=0.0)
            for gw, xg in enumerate([0.1, 0.1, 0.1, 1.0], start=1)
        ]
        future_appearance = dict(round=5, minutes=90, was_home=False, expected_goals=10.0)
        factor = attacking_matchup_factor(appearances, "Aston Villa", "Liverpool (H)", 5, matchups)
        self.assertAlmostEqual(factor, 0.8)
        self.assertEqual(factor, attacking_matchup_factor(
            appearances + [future_appearance], "Aston Villa", "Liverpool (H)", 5, matchups
        ))
        self.assertEqual(1.0, attacking_matchup_factor(
            appearances, "Aston Villa", "Coventry City (A)", 5, matchups
        ))
        self.assertEqual(1.0, attacking_matchup_factor(
            appearances, "Aston Villa", "Liverpool (A)", 5, matchups
        ))
        self.assertEqual(1.0, attacking_matchup_factor(
            [{**row, "expected_goals": 0.3} for row in appearances],
            "Aston Villa", "Liverpool (H)", 5, matchups
        ))
