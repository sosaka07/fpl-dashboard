import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models.fixture_strength import score_grid,hda,forecast,summarize
from models.fixture_outcomes import fit_outcomes,predict_outcomes,blend_outcome_grid,apply_tiebreaker


class OutcomeTests(unittest.TestCase):
    def test_venue_context_is_causal_neutral_and_coherent(self):
        from models.fixture_process import (venue_result_profiles,venue_context_features,
            fit_venue_context_response,apply_venue_context_response)
        records=self.learned_records()
        for r in records:
            r['candidates']={'established':r['base']}
        earlier=venue_result_profiles(records,6)
        future={'round':99,'home':'a','away':'b','hg':20,'ag':0,
                'candidates':{'established':{'probs':[.4,.3,.3]}}}
        self.assertEqual(earlier,venue_result_profiles(records+[future],6))
        self.assertEqual(venue_context_features({}, {},'A','B'),[0.,0.,0.,0.,0.])
        for r in records:
            prior=venue_result_profiles(records,r['round'])
            r['venue_context_features']=venue_context_features(prior,{},r['home'],r['away'])
        fitted=fit_venue_context_response(records)
        self.assertEqual(fitted,fit_venue_context_response(records))
        self.assertIsNone(fit_venue_context_response(records[:10]))
        grid=score_grid(1.4,1.1);original=grid.copy()
        extreme={'a':{'all':[.9,.9,99.],'home':[1.,1.,99.]},
                 'b':{'all':[-.9,.9,99.],'away':[-1.,1.,99.]}}
        changed=apply_venue_context_response(grid,{**fitted,'coefficients':[2.]*5},extreme,{},'a','b')
        self.assertAlmostEqual(changed.sum(),1.)
        self.assertTrue((changed>=0).all())
        self.assertLessEqual(float(np.max(abs(hda(changed)-hda(grid)))),.05000001)
        np.testing.assert_array_equal(grid,original)
        # Rescaling outcome regions keeps each conditional score shape intact.
        self.assertAlmostEqual(changed[2,1]/changed[1,0],grid[2,1]/grid[1,0])
        with self.assertRaises(ValueError):
            apply_venue_context_response(grid,{**fitted,'coefficients':[3.]*5},extreme,{},'a','b')

    def test_venue_form_values_a_win_against_a_stronger_forecast_more(self):
        from models.fixture_process import venue_result_profiles
        records=[dict(round=1,home='favoured',away='other1',hg=1,ag=0,
                      candidates={'established':{'probs':[.8,.1,.1]}}),
                 dict(round=1,home='underdog',away='other2',hg=1,ag=0,
                      candidates={'established':{'probs':[.2,.2,.6]}})]
        profiles=venue_result_profiles(records,2)
        self.assertGreater(profiles['underdog']['home'][0],profiles['favoured']['home'][0])
        # The four-game prior prevents one upset becoming a large form premium.
        self.assertLess(profiles['underdog']['home'][0],.2)

    def test_source_candidates_cover_rates_and_probabilities_without_changing_baseline(self):
        from models.fixture_outcomes import dynamic_recipe_family,configure_recipe
        recipes=dynamic_recipe_family(.5,.5)
        self.assertEqual(recipes['established']['rate_weight'],.5)
        self.assertEqual(recipes['established']['outcome_weight'],.5)
        self.assertEqual(recipes['less_rate_market']['rate_weight'],.25)
        self.assertEqual(recipes['less_rate_market']['outcome_weight'],.5)
        recipe=recipes['football_only']
        self.assertEqual((recipe['rate_weight'],recipe['outcome_weight']),(0.,0.))
        base={'baseline':0.,'home_advantage':.2,'attack':{},'defence':{},'rho':0.}
        model=configure_recipe(base,recipe)
        # The football-only challenger must ignore both odds inputs entirely.
        a=forecast(model,'A','B',[4.,.2],[.9,.05,.05],model['rate_weight'],model['outcome_weight'])
        b=forecast(base,'A','B')
        np.testing.assert_allclose(a,b)
    @staticmethod
    def learned_records():
        records=[];grid=score_grid(1.4,1.1)
        for i in range(80):
            hg,ag=[(0,0),(2,1),(0,1),(1,1),(1,0)][i%5]
            records.append({'round':i//10+1,'home':'a','away':'b','hg':hg,'ag':ag,
                'base':summarize(grid,hg,ag),'grids':{'score_shape_half_near_tie':grid},
                'recent_features':[[.1,-.05,0.,0.],[-.1,.05,0.,0.]],'rates':[1.4,1.1]})
        return records

    def test_draw_learner_is_deterministic_bounded_and_preserves_win_ratio(self):
        from models.fixture_outcomes import fit_draw_response,apply_draw_response
        records=self.learned_records();fit=fit_draw_response(records)
        self.assertEqual(fit,fit_draw_response(records));self.assertIsNone(fit_draw_response(records[:10]))
        grid=score_grid(1.4,1.1);changed=apply_draw_response(grid,fit,'a','b')
        self.assertAlmostEqual(changed.sum(),1.);self.assertTrue((changed>0).all())
        self.assertLessEqual(abs(hda(changed)[1]-hda(grid)[1]),.06000001)
        self.assertAlmostEqual(hda(changed)[0]/hda(changed)[2],hda(grid)[0]/hda(grid)[2])

    def test_recent_learning_ignores_future_profiles_and_bounds_response(self):
        from models.fixture_process import recent_profiles,fit_recent_response,recent_rate_factors
        observations=[{'round':g,'home':'a','away':'b','rates':[1.4,1.1],'process':[2.,.5]} for g in range(1,6)]
        prior=recent_profiles(observations,6)
        self.assertEqual(prior,recent_profiles(observations+[{'round':6,'home':'a','away':'b',
            'rates':[1.,1.],'process':[100.,100.]}],6))
        fit=fit_recent_response(self.learned_records());self.assertEqual(fit,fit_recent_response(self.learned_records()))
        factors=recent_rate_factors(fit,prior,'a','b')
        self.assertTrue((factors>=.9).all() and (factors<=1.1).all())
        np.testing.assert_array_equal(recent_rate_factors(fit,prior,'unknown','other'),[1.,1.])

    def test_score_error_learning_preserves_outcomes_and_conditional_coherence(self):
        from models.fixture_head_calibration import fit_score_error_response,apply_score_error_response
        fit=fit_score_error_response(self.learned_records());self.assertEqual(fit,fit_score_error_response(self.learned_records()))
        grid=score_grid(1.4,1.1);changed=apply_score_error_response(grid,fit)
        np.testing.assert_allclose(hda(changed),hda(grid),atol=1e-14,rtol=0.)
        self.assertAlmostEqual(changed.sum(),1.);self.assertTrue((changed>0).all())
        with self.assertRaises(ValueError):apply_score_error_response(grid,{'coefficients':[1.,0.,0.,0.]})

    def test_ensemble_is_exact_mixture_and_rejects_bad_weights(self):
        a={'baseline':0.,'home_advantage':.2,'attack':{},'defence':{},'rho':0.}
        b={**a,'baseline':.2,'conditional_score_share':.5}
        mixture={'ensemble_components':[{'weight':.75,'model':a},{'weight':.25,'model':b}]}
        np.testing.assert_allclose(forecast(mixture,'a','b'),.75*forecast(a,'a','b')+.25*forecast(b,'a','b'))
        with self.assertRaises(ValueError):forecast({'ensemble_components':[{'weight':.9,'model':a}]},'a','b')

    def test_weighted_selection_ignores_target_results_and_incomplete_rounds(self):
        from train_fixture_strength import select_weighted_recipe
        base=score_grid(2.,1.5);better=score_grid(1.4,.7)
        names=['established','score_shape_half_near_tie','draw_score_shape','recent_score_shape','error_score_shape']
        grids={name:base if name=='established' else better for name in names}
        rows=[{'round':g,'complete_week':True,'hg':1,'ag':0,'grids':grids,
               'candidates':{name:summarize(grid,1,0) for name,grid in grids.items()}}
              for g in range(1,9) for _ in range(10)]
        fallback={'recipe':'established','development_weeks':[],'validation_weeks':[]}
        decision=select_weighted_recipe(rows,9,fallback)
        self.assertEqual(decision['recipe'],'validated_ensemble')
        self.assertAlmostEqual(sum(decision['ensemble_weights'].values()),1.)
        for name in ('draw_score_shape','recent_score_shape','error_score_shape'):
            self.assertLessEqual(decision['ensemble_weights'][name],.250001)
        target=[{**r,'round':9,'hg':0,'ag':8} for r in rows[:10]]
        self.assertEqual(decision,select_weighted_recipe(rows+target,9,fallback))
        for r in rows:
            if r['round']==8:r['complete_week']=False
        self.assertEqual(select_weighted_recipe(rows,9,fallback),fallback)

    def test_scoreline_error_categories_distinguish_winner_and_score_failures(self):
        from diagnose_fixture_forecasts import scoreline_error_breakdown
        grid=score_grid(1.4,.7)
        rows=[{'hg':h,'ag':a,'stats':summarize(grid,h,a)} for h,a in [(1,0),(0,0),(3,0),(2,1)]]
        result=scoreline_error_breakdown(rows)
        self.assertEqual(result['wrong_outcome'],1);self.assertEqual(result['right_outcome_wrong_score'],2)
        self.assertEqual(result['right_outcome_errors'],{'wrong_total':2,'wrong_margin':1,'wrong_clean_sheet':1})

    def test_runtime_learned_heads_reject_target_round_and_share_recipe_factory(self):
        from models.fixture_production import runtime_model
        policy={'active':True,'status':'experimental','version':'bounded_davidson_tiebreaker_v1',
                'weight':.25,'margin':.05,'half_life':180,'ridge':4,'validation_through_gw':11,
                'bounded_checks_passed':True}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'fixture_strength_model.json').write_bytes(Path('fixture_strength_model.json').read_bytes())
            for name,key,field in [('draw_score_shape','draw_model','draw_response'),
                                   ('recent_score_shape','recent_response','recent_response'),
                                   ('error_score_shape','score_error_response','score_error_response')]:
                with self.subTest(recipe=name):
                    automatic={'enabled':True,'version':'causal_candidate_controller_v4',
                        'selection_target_gw':12,'training_through_gw':11,'selected_recipe':name,
                        key:{'training_through_round':50,'coefficients':[0.,0.,0.,0.]}}
                    (root/'fixture_outcome_tiebreaker.json').write_text(json.dumps({**policy,'automatic_learning':automatic}))
                    with patch('models.fixture_production.load_matches',return_value=[]),patch(
                            'models.fixture_production.fit_strength',return_value={}),patch(
                            'models.fixture_outcomes.fit_outcomes',return_value={'training_through_gw':11}):
                        with self.assertRaises(ValueError):runtime_model(12,root)
                        automatic[key]['training_through_round']=49
                        (root/'fixture_outcome_tiebreaker.json').write_text(json.dumps({**policy,'automatic_learning':automatic}))
                        self.assertIn(field,runtime_model(12,root))

    def test_conditional_blend_preserves_outcomes_and_single_grid_marginals(self):
        from models.fixture_strength import blend_conditional_scores
        base=score_grid(1.8,1.2,-.03);football=score_grid(1.1,.9,-.03)
        original=base.copy();source=football.copy()
        self.assertIs(blend_conditional_scores(base,football,0.),base)
        mixed=blend_conditional_scores(base,football)
        np.testing.assert_allclose(hda(mixed),hda(base),atol=1e-14,rtol=0.)
        self.assertAlmostEqual(mixed.sum(),1.)
        np.testing.assert_array_equal(base,original);np.testing.assert_array_equal(football,source)
        mask=np.indices(base.shape)[0]>np.indices(base.shape)[1]
        np.testing.assert_allclose(mixed[mask],.5*base[mask]+.5*football[mask]*base[mask].sum()/football[mask].sum())
        stats=summarize(mixed)
        self.assertAlmostEqual(stats['home_cs'],mixed[:,0].sum())
        self.assertAlmostEqual(stats['away_gc_penalty'],(mixed*(np.arange(13)//2)[:,None]).sum())
        with self.assertRaises(ValueError):blend_conditional_scores(base,football,.75)
        with self.assertRaises(ValueError):blend_conditional_scores(base,np.ones((13,13)))

    def test_conditional_forecast_keeps_market_and_tiebreaker_outcomes(self):
        from models.fixture_strength import blend_conditional_scores
        model={'baseline':0.,'home_advantage':.2,'attack':{},'defence':{},'rho':-.03,
               'outcome_tiebreaker':{'weight':.25,'margin':.05,'model':{
                   'home_effect':.1,'draw_effect':-.4,'ability':{}}}}
        kwargs={'market_rates':[1.8,1.3],'market_probs':[.42,.28,.3],
                'rate_weight':.5,'outcome_weight':.5,'rate_modifiers':[1.02,.98]}
        base=forecast(model,'a','b',**kwargs)
        mixed=forecast({**model,'conditional_score_share':.5},'a','b',**kwargs)
        np.testing.assert_allclose(hda(base),hda(mixed),atol=1e-14,rtol=0.)
        self.assertGreater(float(np.max(np.abs(mixed-base))),.0001)
        # Replay applies the tie-breaker after shaping; runtime applies it
        # before shaping. Their identical conditionals must make this commute.
        tied=score_grid(1.2,1.2);football=score_grid(1.,1.)
        policy={'weight':.25,'margin':.05,'model':{
            'home_effect':1.,'draw_effect':-.4,'ability':{'a':2.,'b':-2.}}}
        np.testing.assert_allclose(
            apply_tiebreaker(blend_conditional_scores(tied,football),policy,'a','b'),
            blend_conditional_scores(apply_tiebreaker(tied,policy,'a','b'),football),
            atol=1e-14,rtol=0.)
        with self.assertRaises(ValueError):
            forecast({**model,'conditional_score_share':.5,'allocation_concentration':8.},'a','b',**kwargs)

    def test_score_shape_requires_more_exact_hits_on_separate_validation(self):
        from train_fixture_strength import select_dynamic_recipe
        control={'brier':.6,'log_loss':1.,'score_log_loss':3.,'cs_brier':.2,'correct':.5,'exact':.1}
        better={**control,'score_log_loss':2.999,'exact':.2}
        rows=[{'gw':g,'complete_week':True,'candidates':{
            'established':dict(control),'score_shape_half':dict(better)}} for g in range(1,5) for _ in range(10)]
        self.assertEqual(select_dynamic_recipe(rows,5)['recipe'],'score_shape_half')
        for row in rows:
            if row['gw']>=3:row['candidates']['score_shape_half']['exact']=.1
        self.assertEqual(select_dynamic_recipe(rows,5)['recipe'],'established')

    def test_production_control_excludes_new_score_shape(self):
        from models.fixture_production import apply_model
        model={'baseline':0.,'home_advantage':.2,'attack':{},'defence':{},'rho':-.03,
               'rate_weight':.5,'outcome_weight':.5,'conditional_score_share':.5,
               'schema':'two_season_poisson_ridge_v1','training_matches':490,
               'current_training_through_gw':11,'half_life':180,'ridge':24,
               'dynamic_fixture_learning':{'version':'causal_candidate_controller_v3',
                    'recipe':'score_shape_half','training_through_gw':11,
                    'established_rate_weight':.5,'established_outcome_weight':.5}}
        source={'home_team':'a','away_team':'b','market_lam_h':1.8,'market_lam_a':1.3,
                'market_home_win_prob':.42,'market_draw_prob':.28,'market_away_win_prob':.3}
        with patch('models.fixture_production.runtime_model',return_value=model),patch(
                'models.fixture_production.prepare_shadow',return_value=(None,None)):
            row=apply_model([source],12)[0]
        control={k:v for k,v in model.items() if k!='conditional_score_share'}
        expected=forecast(control,'a','b',[1.8,1.3],[.42,.28,.3],.5,.5)
        np.testing.assert_allclose(row['fixture_dynamic_learning']['baseline_joint_score_grid'],expected)
        published=np.array(row['fixture_joint_score_grid'])
        self.assertGreater(float(np.max(np.abs(published-expected))),.0001)
        np.testing.assert_allclose(hda(published),hda(expected),atol=1e-14,rtol=0.)
        self.assertEqual(row['home_cs_prob'],round(100*published[:,0].sum(),2))

    def test_allocation_distribution_is_coherent_symmetric_and_opt_in(self):
        from models.fixture_strength import allocation_score_grid
        np.testing.assert_array_equal(allocation_score_grid(1.7,.9,-.02,0),score_grid(1.7,.9,-.02))
        for concentration in (8.,20.):
            grid=allocation_score_grid(1.7,.9,0,concentration)
            np.testing.assert_allclose(grid,allocation_score_grid(.9,1.7,0,concentration).T)
            self.assertAlmostEqual(grid.sum(),1.)
            self.assertTrue(np.isfinite(grid).all());self.assertTrue((grid>0).all())
            stats=summarize(grid)
            self.assertAlmostEqual(stats['home_cs'],grid[:,0].sum())
            self.assertAlmostEqual(stats['home_xg'],(grid*np.arange(13)[:,None]).sum())
        with self.assertRaises(ValueError):allocation_score_grid(1.,1.,concentration=1.)

    def test_allocation_recipe_changes_the_forecast_only_when_requested(self):
        from models.fixture_strength import allocation_score_grid
        model={'baseline':0.,'home_advantage':0.,'attack':{},'defence':{},'rho':0.}
        np.testing.assert_array_equal(forecast(model,'a','b'),score_grid(1.,1.))
        np.testing.assert_allclose(forecast({**model,'allocation_concentration':8.},'a','b'),
                                   allocation_score_grid(1.,1.,concentration=8.))
        with self.assertRaises(ValueError):
            forecast({**model,'allocation_concentration':8.,'tempo_alpha':.05},'a','b')

    def test_scoreline_recipe_requires_later_score_improvement_without_hit_loss(self):
        from train_fixture_strength import select_dynamic_recipe
        control={'brier':.6,'log_loss':1.,'score_log_loss':3.,'cs_brier':.2,'correct':.5,'exact':.1}
        better={**control,'score_log_loss':2.95,'exact':.2}
        rows=[{'gw':g,'complete_week':True,'candidates':{
            'established':dict(control),'allocation_8':dict(better)}} for g in range(1,5) for _ in range(10)]
        self.assertEqual(select_dynamic_recipe(rows,5)['recipe'],'allocation_8')
        for row in rows:
            if row['gw']>=3:row['candidates']['allocation_8']['exact']=0.
        self.assertEqual(select_dynamic_recipe(rows,5)['recipe'],'established')

    def test_ineligible_development_winner_cannot_mask_eligible_recipe(self):
        from train_fixture_strength import select_dynamic_recipe
        control={'brier':.6,'log_loss':1.,'score_log_loss':3.,'cs_brier':.2,'correct':.5,'exact':.1}
        eligible={**control,'brier':.58,'log_loss':.98}
        ineligible={**control,'brier':.55,'correct':.4}
        rows=[{'gw':g,'complete_week':True,'candidates':{
            'established':dict(control),'near_tie':dict(eligible),
            'more_outcome_market':dict(ineligible)}} for g in range(1,5) for _ in range(10)]
        self.assertEqual(select_dynamic_recipe(rows,5)['recipe'],'near_tie')

    def test_direct_fit_is_deterministic_and_distribution_valid(self):
        matches=[{'season':0,'gw':i+1,'home':'a' if i%2 else 'b','away':'b' if i%2 else 'a',
                  'hg':i%3,'ag':1,'date':f'2025-09-{i//2+1:02d}T12:00:00Z'} for i in range(40)]
        original=copy.deepcopy(matches)
        a=fit_outcomes(matches);b=fit_outcomes(matches)
        self.assertEqual(a,b);self.assertEqual(matches,original)
        p=predict_outcomes(a,'A','B')
        self.assertAlmostEqual(p.sum(),1);self.assertTrue((p>0).all())

    def test_favourites_unchanged_and_near_tie_is_capped(self):
        model={'home_effect':1.,'draw_effect':-.4,'ability':{'a':2,'b':-2}}
        policy={'weight':.25,'margin':.05,'model':model}
        favourite=score_grid(3.,.5)
        np.testing.assert_array_equal(apply_tiebreaker(favourite,policy,'A','B'),favourite)
        tie=score_grid(1.2,1.2);before=tie.copy()
        adjusted=apply_tiebreaker(tie,policy,'A','B')
        self.assertLessEqual(np.max(np.abs(hda(adjusted)-hda(tie))),.030000001)
        self.assertAlmostEqual(adjusted.sum(),1);self.assertTrue((adjusted>=0).all())
        np.testing.assert_array_equal(tie,before)

    def test_pipeline_calibration_only_applies_after_validation_period(self):
        from models.fixture_production import runtime_model
        policy={'active':True,'status':'experimental','weight':.25,'margin':.05,'half_life':180,
                'ridge':4,'validation_through_gw':11,'bounded_checks_passed':True}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'fixture_strength_model.json').write_bytes(Path('fixture_strength_model.json').read_bytes())
            (root/'fixture_outcome_tiebreaker.json').write_text(json.dumps(policy))
            with patch('models.fixture_production.load_matches',return_value=[]),patch('models.fixture_production.fit_strength',return_value={}),patch('models.fixture_outcomes.fit_outcomes',return_value={'training_through_gw':11}):
                self.assertNotIn('outcome_tiebreaker',runtime_model(11,root))
                self.assertIn('outcome_tiebreaker',runtime_model(12,root))

    def test_same_outcome_conditional_scores_are_preserved(self):
        grid=score_grid(1.3,1.2)
        adjusted=blend_outcome_grid(grid,[.3,.4,.3])
        self.assertAlmostEqual(adjusted[2,1]/adjusted[1,0],grid[2,1]/grid[1,0])
        np.testing.assert_allclose(hda(adjusted),.75*hda(grid)+.25*np.array([.3,.4,.3]))

    def test_dynamic_selection_ignores_target_future_and_partial_weeks(self):
        from train_fixture_strength import select_dynamic_recipe
        def metrics(good):
            return {'brier':.5 if good else .6,'log_loss':.9 if good else 1.,
                    'score_log_loss':2.8 if good else 3.,'cs_brier':.18 if good else .2,
                    'correct':1 if good else 0,'exact':0}
        rows=[{'gw':g,'complete_week':True,'candidates':{
            'established':metrics(False),'near_tie':metrics(True)}} for g in range(1,5) for _ in range(10)]
        decision=select_dynamic_recipe(rows,5)
        self.assertEqual(decision['recipe'],'near_tie')
        changed=copy.deepcopy(rows)+[{'gw':5,'complete_week':True,'candidates':{
            'established':metrics(True),'near_tie':metrics(False)}} for _ in range(10)]
        self.assertEqual(decision,select_dynamic_recipe(changed,5))
        for row in changed:
            if row['gw']==4:row['complete_week']=False
        self.assertEqual(select_dynamic_recipe(changed,5)['recipe'],'established')

    def test_automatic_policy_cannot_retroactively_change_earlier_gw(self):
        from models.fixture_production import runtime_model
        policy={'active':False,'status':'experimental','weight':.25,'margin':.05,
                'validation_through_gw':12,'bounded_checks_passed':True,
                'automatic_learning':{'enabled':True,'version':'test','selection_target_gw':13,
                                      'training_through_gw':12,'selected_recipe':'less_outcome_market'}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'fixture_strength_model.json').write_bytes(Path('fixture_strength_model.json').read_bytes())
            (root/'fixture_outcome_tiebreaker.json').write_text(json.dumps(policy))
            with patch('models.fixture_production.load_matches',return_value=[]),patch('models.fixture_production.fit_strength',return_value={}):
                self.assertNotIn('dynamic_fixture_learning',runtime_model(12,root))
                self.assertAlmostEqual(runtime_model(13,root)['outcome_weight'],.25)
