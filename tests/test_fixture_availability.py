import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from audit_fixture_model import audit_row
from models.fixture_availability import build_context, fixture_context, rate_modifiers
from models.fixture_production import apply_model, runtime_model
from models.fixture_strength import forecast, summarize
from predict_fixtures import compute_lineup_availability_factors


class FixtureAvailabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = runtime_model(11)
        # The live file advances each GW. This GW11 regression must retain its
        # original fixture set instead of assuming Brentford is always at home.
        bucket=json.loads(Path('fixture_prediction_history.json').read_text(encoding='utf-8'))['11']
        rows=[max([r['prediction']]+r.get('prediction_reruns',[]),key=lambda p:p.get('saved_at_utc',''))
              for r in bucket.values()]
        cls.fixture_rows=rows
        row=next(r for r in rows if r['home_team']=='Brentford')
        cls.source=row.get('legacy_fixture_forecast',row)
        players=json.loads(Path('fpl_features.json').read_text(encoding='utf-8'))
        cls.context=build_context(compute_lineup_availability_factors(players),11,11,
                                 source='unit_test',players=players,as_of='2026-11-19T12:00:00Z')

    def test_neutral_input_reproduces_validated_grid_exactly(self):
        a=forecast(self.model,'Brentford','Everton')
        b=forecast(self.model,'Brentford','Everton',rate_modifiers=(1.,1.))
        np.testing.assert_array_equal(a,b)

    def test_current_flags_cannot_be_applied_to_past_or_later_gw(self):
        self.assertIsNone(build_context({},10,11,source='test'))
        self.assertIsNone(build_context({},12,11,source='test'))
        self.assertIsNone(fixture_context(self.context,'Brentford','Everton',12))

    def test_existing_role_weights_capture_suspension_without_changing_player_data(self):
        # A fixed suspension scenario must not depend on today's rolling flags.
        players=[dict(id=1,web_name='Thiago',team_name='Brentford',element_type=4,
                      minutes=900,starts=10,expected_goals=5.,expected_assists=1.,
                      status='s',chance_of_playing_next_round=0),
                 dict(id=2,web_name='Available',team_name='Brentford',element_type=3,
                      minutes=900,starts=10,expected_goals=2.,expected_assists=2.,
                      status='a',chance_of_playing_next_round=100)]
        original=copy.deepcopy(players)
        factors=compute_lineup_availability_factors(players)
        snapshot=fixture_context(build_context(factors,11,11,source='test',players=players),
                                 'Brentford','Everton',11)
        self.assertLess(snapshot['home']['attack'],1)
        self.assertGreaterEqual(snapshot['home']['attack'],.95)
        self.assertTrue(any(p['web_name']=='Thiago' and p['status']=='s'
                            for p in snapshot['home']['unavailable']))
        self.assertEqual(players,original)

    def test_missing_striker_reduces_own_goal_expectation(self):
        baseline=summarize(forecast(self.model,'Brentford','Everton'))
        adjusted=summarize(forecast(self.model,'Brentford','Everton',rate_modifiers=(.95,1.)))
        self.assertLess(adjusted['home_xg'],baseline['home_xg'])
        self.assertLess(adjusted['probs'][0],baseline['probs'][0])

    def test_market_only_rates_are_not_penalized_twice(self):
        args=(self.model,'Brentford','Everton',(1.6,1.2),(.46,.26,.28),1.,.5)
        np.testing.assert_array_equal(forecast(*args),forecast(*args,rate_modifiers=(.95,1.05)))

    def test_bound_rejects_excessive_or_nonfinite_inputs(self):
        for values in ((.8,1.),(1.,1.2),(float('nan'),1.)):
            with self.assertRaises(ValueError):
                forecast(self.model,'Brentford','Everton',rate_modifiers=values)

    def test_production_is_coherent_offline_and_auditable(self):
        original=copy.deepcopy(self.source)
        with patch('requests.get',side_effect=AssertionError('No HTTP')):
            row=apply_model([self.source],11,availability_context=self.context)[0]
        self.assertEqual(self.source,original)
        self.assertFalse([f for f in audit_row(row,0,{},self.model) if f.severity=='ERROR'])
        grid=np.array(row['fixture_joint_score_grid'])
        self.assertAlmostEqual(grid.sum(),1.,places=12)
        self.assertTrue((grid>=0).all())
        self.assertEqual(row['market_home_win_prob'],self.source['market_home_win_prob'])
        # Compare against the independently emitted no-availability grid.
        baseline=apply_model([self.source],11)[0]
        np.testing.assert_array_equal(row['fixture_availability_baseline']['joint_score_grid'],
                                      baseline['fixture_joint_score_grid'])
        row['fixture_availability']['home']['attack']=.5
        self.assertTrue(any(f.check=='joint_model' and f.severity=='ERROR'
                            for f in audit_row(row,0,{},self.model)))

    def test_pipeline_json_roundtrip_passes_but_real_modifier_changes_fail(self):
        # Exercise the same ten-decimal pandas writer used by predict_fixtures,
        # not merely the full-precision dictionaries returned in memory.
        current=self.fixture_rows
        sources=[r.get('legacy_fixture_forecast',r) for r in current]
        rows=apply_model(sources,11,availability_context=self.context)
        saved=json.loads(pd.DataFrame(rows).to_json(orient='records',indent=2))
        for index,row in enumerate(saved):
            with self.subTest(fixture=row['home_team']):
                self.assertFalse([f for f in audit_row(row,index,{},self.model) if f.severity=='ERROR'])
        saved[0]['fixture_availability_rate_modifiers'][0]+=.000001
        self.assertTrue(any(f.check=='joint_model' and f.severity=='ERROR'
                            for f in audit_row(saved[0],0,{},self.model)))
