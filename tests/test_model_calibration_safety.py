"""Offline regressions for archive identity, causal selection and promotion gates."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import update_fixture_calibration as calibration
from predict_fixtures import archive_fixture_predictions
from utils.prediction_archive import select_fixture_snapshot, select_player_snapshot, recover_fixture_diagnostics
from utils.local_model_inputs import load_local_fixture_inputs
from audit_fixture_model import audit_row


class ArchiveSafetyTests(unittest.TestCase):
    def test_late_rerun_cannot_replace_pre_match_forecast(self):
        early = {'saved_at_utc':'2026-10-01T10:00:00Z', 'final_predicted_score':'1-0'}
        late = {'saved_at_utc':'2026-10-01T16:00:00Z', 'final_predicted_score':'3-0'}
        record = {'prediction':early, 'prediction_reruns':[late],
                  'actual':{'kickoff_time':'2026-10-01T15:00:00Z'}}
        self.assertEqual(select_fixture_snapshot(record)[0], early)
        self.assertIsNone(select_fixture_snapshot({'prediction':early})[0])

    def test_player_cutoff_excludes_late_latest_and_naive_time(self):
        early = {'saved_at_utc':'2026-10-01T10:00:00Z', 'players':{}}
        store = {'canonical':early,'latest':{'saved_at_utc':'2026-10-01T16:00:00Z'}}
        fixtures = {'a':{'actual':{'kickoff_time':'2026-10-01T15:00:00Z'}}}
        self.assertEqual(select_player_snapshot(store,fixtures),early)
        self.assertIsNone(select_player_snapshot({'latest':{'saved_at_utc':'2026-10-01T10:00:00'}},fixtures))

    def test_archive_preserves_probability_only_changes_and_new_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'history.json')
            row = {'event':11,'home_team':'A','away_team':'B','predicted_home_xg':1.5,
                   'predicted_away_xg':1.0,'final_predicted_score':'1-0',
                   'home_win_prob':50.0,'analytic_home_win_prob':49.0,'new_future_diagnostic':7}
            archive_fixture_predictions(pd.DataFrame([row]),path)
            row['home_win_prob'] = 51.0
            archive_fixture_predictions(pd.DataFrame([row]),path)
            archive_fixture_predictions(pd.DataFrame([row]),path)
            item = json.loads(Path(path).read_text())['11']['a__b']
            self.assertEqual(item['prediction']['home_win_prob'],50)
            self.assertEqual(item['prediction']['new_future_diagnostic'],7)
            self.assertEqual(len(item['prediction_reruns']),1)

    def test_recovery_rejects_different_or_post_kickoff_forecast(self):
        with tempfile.TemporaryDirectory() as folder:
            p = {'event':2,'home_team':'A','away_team':'B','predicted_home_xg':1.0}
            directory = Path(folder)/'prediction_snapshots/GW02'
            directory.mkdir(parents=True)
            path = directory/'latest_pre_kickoff_GW2.json'
            payload = {'created_at_utc':'2026-10-01T14:00:00Z',
                       'predictions':[{**p,'predicted_home_xg':2.0,'analytic_home_win_prob':80}]}
            path.write_text(json.dumps(payload))
            actual = {'kickoff_time':'2026-10-01T15:00:00Z'}
            self.assertNotIn('analytic_home_win_prob', recover_fixture_diagnostics(p,actual,folder))
            payload['predictions'][0]['predicted_home_xg'] = 1.0
            path.write_text(json.dumps(payload))
            self.assertEqual(recover_fixture_diagnostics(p,actual,folder)['analytic_home_win_prob'],80)
            payload['created_at_utc'] = '2026-10-01T16:00:00Z'
            path.write_text(json.dumps(payload))
            self.assertNotIn('analytic_home_win_prob', recover_fixture_diagnostics(p,actual,folder))

    def test_local_input_path_has_no_http_and_preserves_official_difficulty(self):
        with patch('requests.get',side_effect=AssertionError('Network forbidden')):
            boot, fixtures = load_local_fixture_inputs()
        forecasts = json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf-8'))
        names = {t['id']:t['name'] for t in boot['teams']}
        for r in forecasts:
            f = next(f for f in fixtures if f['event']==r['event'] and names[f['team_h']]==r['home_team'])
            self.assertEqual(f['team_h_difficulty'],r['home_official_fdr'])
            self.assertEqual(f['team_a_difficulty'],r['away_official_fdr'])

    def test_audit_rejects_arbitrary_weights_despite_valid_calibration(self):
        row = json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf-8'))[0]
        cal = json.loads(Path('fixture_model_calibration.json').read_text(encoding='utf-8'))
        bad = {**row, 'outcome_market_weight':.90, 'outcome_model_weight':.10}
        errors = audit_row(bad,0,cal)
        self.assertTrue(any(f.severity=='ERROR' and f.check=='market_gating' for f in errors))


class PromotionSafetyTests(unittest.TestCase):
    @staticmethod
    def rows():
        rows = []
        for gw in range(1,7):
            for _ in range(10):
                rows.append({'gameweek':gw,'actual_outcome':'H' if gw<=4 else 'A',
                    'analytic_home_win_prob':.85,'analytic_draw_prob':.1,'analytic_away_win_prob':.05,
                    'monte_carlo_home_win_prob':.05,'monte_carlo_draw_prob':.1,'monte_carlo_away_win_prob':.85,
                    'football_model_home_win_prob':.85,'football_model_draw_prob':.1,'football_model_away_win_prob':.05,
                    'market_home_win_prob':.05,'market_draw_prob':.1,'market_away_win_prob':.85,
                    'market_form_alignment':'aligned_full_market',
                    'predicted_home_xg':1.5,'predicted_away_xg':1.0,
                    'raw_predicted_home_xg':1.6,'raw_predicted_away_xg':1.1,
                    'actual_home_goals':2 if gw<=4 else 0,'actual_away_goals':0 if gw<=4 else 2})
        return rows

    def test_training_gain_cannot_promote_on_reversed_holdout(self):
        result = calibration.build_source_weight_calibration(self.rows())
        self.assertFalse(result['active'])
        self.assertEqual(result['applied_analytic_weight'],.55)
        self.assertLess(result['validation']['train_through_gw'],5)
        self.assertEqual(result['validation']['holdout_fixture_count'],20)

    def test_market_gate_nonempty_history_does_not_use_undefined_variables(self):
        result = calibration.build_market_gate_calibration(self.rows())
        self.assertEqual(result['eligible_sample_count'],60)
        self.assertIn('method',result['validation'])

    def test_holdout_accuracy_is_computed_on_holdout(self):
        rows = [{**r,'outcome_probs':{'H':.8,'D':.1,'A':.1}} for r in self.rows()]
        result = calibration.build_outcome_probability_calibration(rows)
        self.assertEqual(result['validation']['holdout_fixture_count'],20)
        self.assertEqual(result['validation']['raw_top_outcome_accuracy'],0)
        for r in rows[-20:]:
            r['actual_outcome'] = 'H'
        result = calibration.build_outcome_probability_calibration(rows)
        self.assertEqual(result['validation']['raw_top_outcome_accuracy'],1)


if __name__ == '__main__':
    unittest.main()
