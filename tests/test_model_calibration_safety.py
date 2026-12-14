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


class FeaturePublicationTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(id=1,minutes=180,now_cost=50,expected_goals='.6',
            expected_assists='.2',form='4.0',custom_upstream={'keep':[1,2,3]})])

    def test_transient_windows_error_retries_and_preserves_upstream_fields(self):
        import os
        from generate_features import generate_features
        replace=os.replace
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'fpl_features.json';destination.write_text('[{"previous":true}]')
            before=destination.read_bytes();attempts=[]
            def transient(source,target):
                attempts.append(1)
                self.assertEqual(destination.read_bytes(),before)
                self.assertEqual(len(json.loads(Path(source).read_text(encoding='utf8'))),1)
                if len(attempts)==1:raise OSError(22,'Invalid argument')
                return replace(source,target)
            with patch('utils.common.os.replace',side_effect=transient),patch('utils.common.time.sleep'):
                result=generate_features(self.frame(),destination)
            saved=json.loads(destination.read_text(encoding='utf8'))
            self.assertEqual(len(attempts),2)
            self.assertEqual(saved[0]['custom_upstream'],{'keep':[1,2,3]})
            self.assertAlmostEqual(saved[0]['xGI_per_90'],.4)
            self.assertAlmostEqual(result.iloc[0]['value_xGI'],.08)
            self.assertEqual(list(Path(tmp).iterdir()),[destination])

    def test_persistent_write_failure_preserves_last_valid_file(self):
        from generate_features import generate_features
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'fpl_features.json';destination.write_text('[{"previous":true}]')
            before=destination.read_bytes()
            with patch('utils.common.os.replace',side_effect=OSError(22,'Invalid argument')) as replace,patch('utils.common.time.sleep'):
                with self.assertRaises(OSError):generate_features(self.frame(),destination)
            self.assertEqual(replace.call_count,6)
            self.assertEqual(destination.read_bytes(),before)
            self.assertEqual(list(Path(tmp).iterdir()),[destination])


class CachedPipelineTests(unittest.TestCase):
    def test_pipeline_child_output_uses_utf8_without_losing_environment(self):
        import contextlib,io,os,subprocess,sys
        import run_pipeline as pipeline
        with patch.dict(os.environ,{'FPL_TEST_ENV':'preserved'}),\
             patch.object(pipeline.subprocess,'run',return_value=subprocess.CompletedProcess([],0)) as run,\
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.run_step(1,1,'Unicode output',[sys.executable,'-c',"print('Δ ⚽')"])
        env=run.call_args.kwargs['env']
        self.assertEqual(env['PYTHONUTF8'],'1')
        self.assertEqual(env['PYTHONIOENCODING'],'utf-8')
        self.assertEqual(env['FPL_TEST_ENV'],'preserved')

    def test_late_result_refreshes_player_learning_before_fixture_forecast(self):
        import argparse,contextlib,io
        import run_pipeline as pipeline
        commands=[]
        with patch.object(pipeline,'parse_args',return_value=argparse.Namespace(skip_fpl=True,skip_odds=True,no_app=True)),\
             patch.object(pipeline,'interactive_menu',side_effect=lambda a:a),\
             patch.object(pipeline,'ensure_required_files'),patch.object(pipeline,'validate_or_stop'),\
             patch('utils.local_model_inputs.reconcile_completed_fixture_results',side_effect=[0,1]),\
             patch.object(pipeline,'run_step',side_effect=lambda n,t,l,c,**kw:commands.append(c) or True),\
             patch.object(pipeline,'archive_pipeline_team_snapshot',return_value='test'),\
             patch.object(pipeline,'infer_current_prediction_gw',return_value=16),contextlib.redirect_stdout(io.StringIO()):
            pipeline.main()
        indices=[i for i,c in enumerate(commands) if 'update_model_calibration.py' in c]
        self.assertEqual(len(indices),2)
        dynamic=next(i for i,c in enumerate(commands) if 'dynamic_fdr.py' in c)
        fixture=next(i for i,c in enumerate(commands) if 'predict_fixtures.py' in c)
        self.assertLess(indices[0],dynamic)
        self.assertLess(dynamic,indices[1])
        self.assertLess(indices[1],fixture)

    def test_cached_mode_skips_fetch_and_passes_local_flags_to_all_fpl_consumers(self):
        import argparse
        import contextlib
        import io
        import run_pipeline as pipeline
        args=argparse.Namespace(skip_fpl=True,skip_odds=True,no_app=True)
        commands=[]
        with patch.object(pipeline,'parse_args',return_value=args),patch.object(pipeline,'interactive_menu',side_effect=lambda a:a),\
             patch.object(pipeline,'ensure_required_files'),patch.object(pipeline,'validate_or_stop'),\
             patch('utils.local_model_inputs.reconcile_completed_fixture_results',return_value=0),\
             patch.object(pipeline,'run_step',side_effect=lambda n,t,l,c,**kw:commands.append(c) or True),\
             patch.object(pipeline,'archive_pipeline_team_snapshot',return_value='test'),\
             patch.object(pipeline,'infer_current_prediction_gw',return_value=15),contextlib.redirect_stdout(io.StringIO()):
            pipeline.main()
        self.assertFalse(any('fetch_fpl_data.py' in c or 'odds_calibration.py' in c for c in commands))
        for script in ('dynamic_fdr.py','update_fixture_calibration.py','predict_fixtures.py'):
            self.assertIn('--local-only',next(c for c in commands if script in c))

    def test_menu_six_sets_all_cached_test_flags(self):
        import argparse,sys,io,contextlib
        from run_pipeline import interactive_menu
        args=argparse.Namespace(skip_fpl=False,skip_odds=False,no_app=False)
        with patch.object(sys,'argv',['run_pipeline.py']),patch('builtins.input',return_value='6'),contextlib.redirect_stdout(io.StringIO()):
            selected=interactive_menu(args)
        self.assertTrue(selected.skip_fpl and selected.skip_odds and selected.no_app)

    def test_cached_dynamic_fdr_never_attempts_official_request(self):
        import dynamic_fdr
        with patch.object(dynamic_fdr,'fetch_official_completed_results',side_effect=AssertionError('HTTP')) as fetch:
            rows,source=dynamic_fdr.completed_history_rows({},local_only=True)
        fetch.assert_not_called();self.assertEqual(rows,[])

    def test_missing_cached_inputs_fail_without_a_network_fallback(self):
        from utils.local_model_inputs import load_local_fixture_inputs
        with tempfile.TemporaryDirectory() as tmp,patch('requests.sessions.Session.request',side_effect=AssertionError('HTTP')) as request:
            with self.assertRaises(FileNotFoundError):load_local_fixture_inputs(Path(tmp))
        request.assert_not_called()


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
