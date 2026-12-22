"""Training causality, coherent probabilities and validated deployment regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models.fixture_strength import load_matches,fit_strength,predict_rates,forecast,summarize,hda
from models.fixture_production import runtime_model,apply_model
from audit_fixture_model import audit_row


class FixtureStrengthTests(unittest.TestCase):
    def test_training_uses_both_seasons_without_target_results(self):
        matches=load_matches(before_gw=11)
        self.assertEqual(sum(r['season']==0 for r in matches),380)
        self.assertEqual(sum(r['season']==1 for r in matches),100)
        self.assertLess(max(r['gw'] for r in matches if r['season']==1),11)

    def test_future_score_changes_cannot_change_past_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'premier_league_data').mkdir()
            (root/'premier_league_data/matches.json').write_bytes(Path('premier_league_data/matches.json').read_bytes())
            history=json.loads(Path('fixture_prediction_history.json').read_text(encoding='utf-8'))
            path=root/'fixture_prediction_history.json'
            path.write_text(json.dumps(history),encoding='utf-8')
            before=load_matches(root,before_gw=11)
            for record in history['11'].values():
                record['actual']={'finished':True,'kickoff_time':'2026-11-21T15:00:00Z','home_goals':9,'away_goals':8}
            path.write_text(json.dumps(history),encoding='utf-8')
            self.assertEqual(before,load_matches(root,before_gw=11))

    def test_fit_is_deterministic_and_unseen_teams_have_finite_priors(self):
        matches=load_matches(before_gw=3)
        a=fit_strength(matches);b=fit_strength(matches)
        np.testing.assert_allclose(predict_rates(a,'Arsenal','Chelsea'),predict_rates(b,'Arsenal','Chelsea'))
        values=predict_rates(a,'Unseen club','Arsenal')
        self.assertTrue(all(np.isfinite(v) and v>0 for v in values))

    def test_joint_probabilities_and_goal_expectations_are_coherent(self):
        model=runtime_model(11)
        grid=forecast(model,'Man City','Fulham',(2.0,.8),(.65,.20,.15),.5,.5)
        self.assertAlmostEqual(grid.sum(),1,places=12)
        self.assertTrue((grid>=0).all())
        probs=hda(grid)
        self.assertAlmostEqual(probs.sum(),1,places=12)
        s=summarize(grid)
        self.assertAlmostEqual(s['home_cs'],grid[:,0].sum())
        self.assertAlmostEqual(s['home_xg'],np.sum(np.arange(13)[:,None]*grid))
        h,a=s['score'];self.assertEqual(0 if h>a else 2 if h<a else 1,int(np.argmax(probs)))

    def test_production_refuses_a_target_used_for_validation(self):
        with self.assertRaises(ValueError):
            runtime_model(10)

    def test_modal_draw_decoder_preserves_every_probability_and_expectation(self):
        grid=np.zeros((13,13))
        grid[1,1]=.30;grid[1,0]=.25;grid[2,0]=.20;grid[0,1]=.15;grid[0,2]=.10
        original=grid.copy()
        before=summarize(grid,1,1)
        after=summarize(grid,1,1,score_selection='joint_modal_draw_v1')
        self.assertEqual(before['score'],[1,0])
        self.assertEqual(after['score'],[1,1])
        self.assertEqual(before['correct'],after['correct'])
        self.assertEqual(after['exact'],1)
        for key in ('probs','home_xg','away_xg','home_cs','away_cs',
                    'home_gc_penalty','away_gc_penalty','brier','score_log_loss'):
            self.assertEqual(before[key],after[key])
        np.testing.assert_array_equal(grid,original)
        with self.assertRaises(ValueError):summarize(grid,score_selection='unknown')

    def test_modal_draw_production_is_auditable_without_changing_xp_inputs(self):
        rows=json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf8'))
        gw=int(rows[0]['event']);model=runtime_model(gw)
        sources=[r.get('legacy_fixture_forecast',r) for r in rows]
        with patch('models.fixture_production.runtime_model',return_value={**model,'score_selection':'outcome_conditioned'}), patch(
                'models.fixture_production.score_band_policy',return_value=None):
            baseline=apply_model(sources,gw)
        challenger={**model,'score_selection':'joint_modal_draw_v1'}
        with patch('models.fixture_production.runtime_model',return_value=challenger), patch(
                'models.fixture_production.score_band_policy',return_value=None):
            candidate=apply_model(sources,gw)
        for before,after in zip(baseline,candidate):
            for key in ('fixture_joint_score_grid','predicted_home_xg','predicted_away_xg',
                        'home_cs_prob','away_cs_prob','home_expected_gc_penalty','away_expected_gc_penalty',
                        'home_win_prob','draw_prob','away_win_prob'):
                self.assertEqual(before[key],after[key])
            self.assertFalse([f for f in audit_row(after,0,{},challenger) if f.severity=='ERROR'])
        self.assertTrue(any(r['representative_is_explicit_double_chance_exception'] for r in candidate))

    def test_venue_context_candidate_uses_the_same_audited_production_path(self):
        from models.fixture_outcomes import configure_recipe,dynamic_recipe_family
        rows=json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf8'))
        gw=int(rows[0]['event']);base=runtime_model(gw)
        response=dict(coefficients=[.1]*5,training_through_round=38+gw-1)
        candidate=configure_recipe(base,dynamic_recipe_family()['venue_context'],
            venue_response=response,result_profiles={},profiles={})
        with patch('models.fixture_production.runtime_model',return_value=candidate):
            generated=apply_model([r.get('legacy_fixture_forecast',r) for r in rows[:2]],gw)
        for row in generated:
            self.assertTrue(row['fixture_venue_context_active'])
            self.assertFalse([f for f in audit_row(row,0,{},candidate) if f.severity=='ERROR'])

    def test_production_has_no_http_and_audit_rejects_tampered_grid(self):
        rows=json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf-8'))
        source=rows[0].get('legacy_fixture_forecast',rows[0])
        with patch('requests.get',side_effect=AssertionError('HTTP forbidden')):
            result=apply_model([source],11)[0]
        model=runtime_model(11)
        self.assertFalse([f for f in audit_row(result,0,{},model) if f.severity=='ERROR'])
        result['fixture_joint_score_grid'][0][0]+=.01
        self.assertTrue(any(f.check=='joint_model' and f.severity=='ERROR' for f in audit_row(result,0,{},model)))


if __name__ == '__main__':
    unittest.main()
