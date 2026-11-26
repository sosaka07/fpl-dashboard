import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models.fixture_strength import load_matches
from models.fixture_chances import chance_targets
from models.fixture_production import apply_model


class HandoffTests(unittest.TestCase):
    def temporary_data(self, root):
        (root/'premier_league_data').mkdir()
        (root/'premier_league_data/matches.json').write_bytes(Path('premier_league_data/matches.json').read_bytes())
        (root/'fixture_prediction_history.json').write_bytes(Path('fixture_prediction_history.json').read_bytes())

    def test_completed_partial_week_is_used_once_and_never_in_its_own_forecast(self):
        from dynamic_fdr import apply_result
        row={'gw':11,'home_team':'Man City','away_team':'Fulham','home_goals':1,'away_goals':1,
             'kickoff_time':'2026-11-21T12:30:00Z','fixture_id':101,
             'actual_source':'official_fpl_api','prediction':{}}
        handoff=apply_result({}, {}, row)
        self.assertTrue(handoff['completed'])
        self.assertEqual(handoff['fixture_id'],101)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.temporary_data(root)
            # Recreate a partially archived GW explicitly. The live source file
            # now contains completed GW11 and must not determine this scenario.
            history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
            for record in history.get('11',{}).values():
                record.pop('actual',None)
            (root/'fixture_prediction_history.json').write_text(json.dumps(history),encoding='utf8')
            before=load_matches(root,before_gw=12)
            (root/'dynamic_team_ratings.json').write_text(json.dumps({'prediction_updates':[handoff,handoff]}))
            after=load_matches(root,before_gw=12)
            self.assertEqual(len(after),len(before)+1)
            self.assertEqual(load_matches(root,before_gw=11),before)
            self.assertEqual(after[-1]['gw'],11)
            handoff.pop('kickoff_time')
            (root/'dynamic_team_ratings.json').write_text(json.dumps({'prediction_updates':[handoff]}))
            self.assertEqual(load_matches(root,before_gw=12),before)

    def test_conflicting_official_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.temporary_data(root)
            source=load_matches(root,before_gw=11)[-1]
            handoff={'gw':source['gw'],'home_team':source['home'],'away_team':source['away'],
                     'kickoff_time':source['date'],'score':'9-9','completed':True,
                     'actual_result_source':'official_fpl_api'}
            (root/'dynamic_team_ratings.json').write_text(json.dumps({'prediction_updates':[handoff]}))
            with self.assertRaises(ValueError):load_matches(root,before_gw=11)

    def test_shadow_never_changes_published_fields(self):
        bucket=json.loads(Path('fixture_prediction_history.json').read_text(encoding='utf8'))['11']
        snap=next(iter(bucket.values()))['prediction']
        source=snap.get('legacy_fixture_forecast',snap)
        with patch('requests.get',side_effect=AssertionError('No HTTP')):
            with patch('models.fixture_production.prepare_shadow',return_value=(None,'test disabled')):
                baseline=apply_model([source],11)[0]
            challenger=apply_model([source],11)[0]
        self.assertIn('joint_score_grid',challenger['fixture_venue_shadow'])
        np.testing.assert_array_equal(baseline['fixture_joint_score_grid'],challenger['fixture_joint_score_grid'])
        for field in baseline:
            if field!='fixture_venue_shadow':
                self.assertEqual(baseline[field],challenger[field],field)
        with patch('models.fixture_production.shadow_forecast',side_effect=ValueError('research failure')):
            failed_shadow=apply_model([source],11)[0]
        self.assertEqual(failed_shadow['fixture_venue_shadow']['status'],'unavailable')
        self.assertEqual(failed_shadow['fixture_joint_score_grid'],baseline['fixture_joint_score_grid'])


class ChanceTargetTests(unittest.TestCase):
    def test_missing_chance_data_falls_back_without_mutating_goals(self):
        match={'season':1,'gw':1,'home':'a','away':'b','hg':2,'ag':1}
        targets,n=chance_targets([match],{})
        self.assertEqual(targets,[match]);self.assertEqual(n,0)
        self.assertIsNot(targets[0],match)

    def test_fractional_targets_and_double_gameweek_guard(self):
        matches=[{'season':1,'gw':1,'home':'a','away':'b','hg':2,'ag':0}]
        actual={'1':{str(i):{'team_name':'a' if i<11 else 'b','minutes':90,
                             'expected_goals':.1} for i in range(22)}}
        targets,n=chance_targets(matches,actual)
        self.assertEqual(n,1);self.assertAlmostEqual(targets[0]['hg'],1.55)
        self.assertEqual(matches[0]['hg'],2)
        targets,n=chance_targets(matches+[dict(matches[0],away='c')],actual)
        self.assertEqual(n,0)
