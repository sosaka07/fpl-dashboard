"""Validated two-season fixture head; preserves the existing public JSON contract."""
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from models.fixture_strength import load_matches,fit_strength,predict_rates,forecast,summarize,hda
from models.fixture_availability import fixture_context, rate_modifiers
from models.fixture_shadow import prepare_shadow, shadow_forecast
from models.fixture_outcomes import market_evidence_freshness
from models.fixture_market_reference import blend_reference, market_reference
from models.fixture_score_calibration import SCORE_SELECTION, apply_score_bands, score_band_policy
from models.fixture_score_calibration import venue_evidence, venue_grid
from models.fixture_score_calibration import (
    CHANCE_SELECTION, FORM_SELECTION, GUARDED_FORM_SELECTION, chance_history, recent_chances,
    selection_method,
)
from utils.prediction_archive import utc_time

MODEL_FILE = 'fixture_strength_model.json'


def _published_confidence(probs, score_outcome):
    """Apply the confidence thresholds at the precision of the exported H/D/A fields."""
    published = [round(100 * p, 2) for p in probs]
    selected = published[('home', 'draw', 'away').index(score_outcome)]
    first, second, _ = sorted(published, reverse=True)
    margin = round(first - second, 2)
    if score_outcome == 'draw' and selected < first:
        return 'Low', margin
    for minimum, gap, label in ((70, 30, 'Very High'), (55, 15, 'High'), (40, 8, 'Medium')):
        if selected >= minimum and margin >= gap:
            return label, margin
    return 'Low', margin


# ==============================================================================
# [KEYWORD: VALIDATED_FIXTURE_MODEL_ACTIVATION]
# The recipe is selected offline and frozen. Normal runs refit team strengths on
# completed prior GWs only; they cannot retune the blend on the target's results.
# An absent/inactive model preserves the legacy engine; invalid active models fail.
# ==============================================================================
def runtime_model(target_gw,root=Path('.')):
    path = Path(root)/MODEL_FILE
    if not path.exists():
        return None
    config = json.loads(path.read_text(encoding='utf-8'))
    if not config.get('active'):
        return None
    if not config.get('validation',{}).get('promotion_passed'):
        raise ValueError('Active fixture model has no passing validation record')
    validated_through = max(int(g) for g in config.get('validation_gameweeks',[8,9,10]))
    if int(target_gw)<=validated_through:
        raise ValueError('Production validation uses target/future results; causal replay required')
    matches = load_matches(root,before_gw=int(target_gw))
    model = fit_strength(matches,config['half_life'],config['ridge'],config['rho_mode'])
    model.update(rate_weight=config['rate_weight'],outcome_weight=config['outcome_weight'],
                 validation_gameweeks=config.get('validation_gameweeks',[8,9,10]))
    # [KEYWORD: PROSPECTIVE_SCORE_DECODER] Never apply a newly selected headline
    # policy to old GWs. Strength fitting and every probability remain identical.
    if int(target_gw)>=int(config.get('score_selection_start_gw',10**9)):
        model['score_selection']=config.get('score_selection','outcome_conditioned')
    policy_path=Path(root)/'fixture_outcome_tiebreaker.json'
    selected=None;ensemble_weights=None
    if policy_path.exists():
        policy=json.loads(policy_path.read_text(encoding='utf8'))
        automatic=policy.get('automatic_learning') or {}
        automatic_applies=(automatic.get('enabled') is True and
                           int(target_gw)>=int(automatic.get('selection_target_gw',int(target_gw)+1)))
        if automatic_applies:
            from models.fixture_outcomes import dynamic_recipe_family,configure_recipe
            if int(automatic['training_through_gw'])>=int(target_gw):
                raise ValueError('Automatic fixture policy includes target/future results')
            family=dynamic_recipe_family(config['rate_weight'],config['outcome_weight'])
            name=automatic.get('selected_recipe')
            if name=='validated_ensemble':
                ensemble_weights=automatic.get('ensemble_weights') or {}
                if (not ensemble_weights or any(n not in family or not np.isfinite(w) or w<0 for n,w in ensemble_weights.items())
                        or abs(sum(ensemble_weights.values())-1)>1e-8):
                    raise ValueError('Invalid automatic fixture ensemble')
                incumbent=automatic.get('selection',{}).get('ensemble_incumbent')
                if any(w>.250001 and n!=incumbent and n in ('draw_score_shape','recent_score_shape','error_score_shape')
                       for n,w in ensemble_weights.items()):raise ValueError('New fixture head exceeds ensemble safety bound')
                selected=family['established']
            else:
                if name not in family:raise ValueError('Unknown automatic fixture recipe')
                selected=family[name]
            model.update(rate_weight=selected['rate_weight'],outcome_weight=selected['outcome_weight'],
                         allocation_concentration=selected.get('allocation_concentration',0.),
                         conditional_score_share=selected.get('conditional_score_share',0.),
                         dynamic_fixture_learning={'version':automatic['version'],'recipe':name,
                                                   'selection_target_gw':automatic['selection_target_gw'],
                                                   'training_through_gw':automatic['training_through_gw'],
                                                   'ensemble_weights':ensemble_weights or {},
                                                   'established_rate_weight':config['rate_weight'],
                                                   'established_outcome_weight':config['outcome_weight']})
            use_tiebreaker=(any(family[n]['tiebreaker'] and w>0 for n,w in ensemble_weights.items())
                           if ensemble_weights else selected['tiebreaker'])
        elif automatic.get('enabled') is True:
            # A later policy cannot be applied retrospectively to an earlier GW.
            use_tiebreaker=False
        else:
            use_tiebreaker=bool(policy.get('active'))
        if use_tiebreaker and int(target_gw)>int(policy['validation_through_gw']):
            if (policy.get('status')!='experimental' or policy.get('weight')!=.25
                    or policy.get('margin')!=.05 or not policy.get('bounded_checks_passed')):
                raise ValueError('Invalid experimental outcome tie-breaker policy')
            from models.fixture_outcomes import fit_outcomes
            outcome=fit_outcomes(matches,policy['half_life'],policy['ridge'])
            model['outcome_tiebreaker']={**policy,'model':outcome}
        if selected is not None:
            # [KEYWORD: SHARED_LEARNED_HEADS] Same construction and fitted
            # earlier-round payloads as replay. Target/future head fits fail
            # closed rather than silently changing the calibration contract.
            requested=[family[n] for n,w in ensemble_weights.items() if w>0] if ensemble_weights else [selected]
            for flag,key in (('draw_response','draw_model'),('recent_response','recent_response'),('score_error_response','score_error_response'),
                             ('venue_context','venue_context_response')):
                if any(r.get(flag) for r in requested):
                    payload=automatic.get(key)
                    if not payload or int(payload.get('training_through_round',38+int(target_gw)))>=38+int(target_gw):
                        raise ValueError('Missing or noncausal fixture head: '+key)
            kwargs={'outcome_policy':model.get('outcome_tiebreaker'),'draw_response':automatic.get('draw_model'),
                    'recent_response':automatic.get('recent_response'),'profiles':automatic.get('recent_profiles'),
                    'score_response':automatic.get('score_error_response'),
                    'venue_response':automatic.get('venue_context_response'),'result_profiles':automatic.get('venue_result_profiles')}
            if any(r.get('venue_context') for r in requested):
                if not isinstance(kwargs['result_profiles'],dict) or not isinstance(kwargs['profiles'],dict):
                    raise ValueError('Missing venue/result context profiles')
            if ensemble_weights:
                components=[{'weight':weight,'model':configure_recipe(model,family[n],**kwargs)}
                            for n,weight in ensemble_weights.items() if weight>0]
                model=configure_recipe(model,family['established'])
                model['ensemble_components']=components
                for key in ('rate_weight','outcome_weight','conditional_score_share'):
                    model[key]=sum(c['weight']*c['model'].get(key,0.) for c in components)
            else:model=configure_recipe(model,selected,**kwargs)
    return model


# ==============================================================================
# [KEYWORD: JOINT_FIXTURE_OUTPUT_CONTRACT]
# H/D/A, mean goals, clean sheets, totals, penalties and score cells all come
# from ONE grid. Legacy analytical/MC estimates remain explicitly archived as
# component diagnostics, rather than being relabelled as new-model simulations.
# ==============================================================================
def apply_model(rows,target_gw,root=Path('.'),*,availability_context=None):
    model = runtime_model(target_gw,root)
    if model is None:
        return rows
    shadow,shadow_error=prepare_shadow(model,target_gw,root)
    prior_matches=load_matches(root,before_gw=int(target_gw))
    forecast_cutoff=datetime.now(timezone.utc)
    chances = chance_history(root, prior_matches)
    score_policy = score_band_policy(root, target_gw, forecast_cutoff, prior_matches, chances)
    score_factors = (score_policy or {}).get('factors')
    output=[]
    for source in rows:
        venue = None
        context = None
        row=dict(source)
        market_rates=[row.get('market_lam_h') or 0,row.get('market_lam_a') or 0]
        market_probs=[row.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
        has_market = min(market_rates)>0 and sum(market_probs)>0
        quote_time = utc_time(row.get('market_last_update'))
        kickoff = utc_time(row.get('kickoff_time'))
        if quote_time and (quote_time > forecast_cutoff or (kickoff and quote_time >= kickoff)):
            has_market = False
        row['fixture_legacy_market_eligible'] = has_market
        rw = model['rate_weight'] if has_market else 0.0
        ow = model['outcome_weight'] if has_market else 0.0
        availability = fixture_context(availability_context,row['home_team'],row['away_team'],target_gw)
        modifiers = rate_modifiers(availability,target_gw)
        freshness=market_evidence_freshness(prior_matches,row['home_team'],row['away_team'],
                                            row.get('market_last_update'),forecast_cutoff)
        grid=forecast(model,row['home_team'],row['away_team'],market_rates if has_market else None,
                      market_probs if has_market else None,rw,ow,rate_modifiers=modifiers,market_freshness=freshness)
        reference = market_reference(row, forecast_cutoff)
        paired_reference = reference["status"] == "fitted"
        if paired_reference:
            reference['forecast_cutoff'] = forecast_cutoff.isoformat()
            football_grid = forecast(model, row['home_team'], row['away_team'], rate_modifiers=modifiers)
            reference_freshness = market_evidence_freshness(
                prior_matches, row['home_team'], row['away_team'],
                min(source['updated_at_utc'] for source in reference['sources']), forecast_cutoff,
            )
            row['fixture_market_reference_baseline_grid'] = grid.tolist()
            grid, reference_weight = blend_reference(
                football_grid, reference, rate_weight=model['rate_weight'], freshness=reference_freshness,
            )
            reference['applied_grid_weight'] = reference_weight
            reference['freshness'] = reference_freshness
        row['fixture_market_reference'] = reference
        score_selection=model.get('score_selection','outcome_conditioned')
        if score_policy:
            flags = score_policy['components']
            row['fixture_score_band_policy'] = score_policy
            row['fixture_pre_score_calibration_grid'] = grid.tolist()
            row['fixture_pre_score_calibration_score'] = '-'.join(
                map(str, summarize(grid, score_selection=score_selection)['score'])
            )
            if score_factors is not None:
                grid = apply_score_bands(grid, score_factors)
            if flags['venue'] or flags['form']:
                row['fixture_venue_cutoff'] = forecast_cutoff.isoformat()
            if flags['form']:
                context = recent_chances(chances, int(target_gw), forecast_cutoff,
                                         row['home_team'], row['away_team'])
                row['fixture_chance_context'] = context
            score_selection = selection_method(score_policy, score_selection, context)
            if flags['venue']:
                venue = venue_evidence(prior_matches, int(target_gw), forecast_cutoff,
                                       row['home_team'], row['away_team'])
                row['fixture_venue_evidence'] = venue
                row['fixture_pre_venue_score'] = '-'.join(map(str, summarize(
                    grid, score_selection=score_selection, chance_context=context)['score']))
                grid = venue_grid(grid, venue)
        stats=summarize(grid,score_selection=score_selection,chance_context=context)
        # [KEYWORD: SHADOW_DOES_NOT_SET_PREDICTIONS] Stored for future paired
        # scoring only. All published fields below still use `grid` and `stats`.
        venue_shadow = {'status':'unavailable','reason':shadow_error}
        if shadow is not None:
            try:
                venue_shadow = shadow_forecast(shadow,row['home_team'],row['away_team'],
                                               market_rates if has_market else None,
                                               market_probs if has_market else None,rw,ow,modifiers)
            except (ValueError,RuntimeError,KeyError,TypeError,FloatingPointError) as exc:
                venue_shadow = {'status':'unavailable','reason':f'{type(exc).__name__}: {exc}'}
        independent_rates = [v*m for v,m in zip(predict_rates(model,row['home_team'],row['away_team']),modifiers)]
        base_probs = hda(forecast(model,row['home_team'],row['away_team'],
                                 market_rates if has_market else None,None,rw,0,rate_modifiers=modifiers,market_freshness=freshness))
        probs=stats['probs'];leader=int(np.argmax(probs));outcome=('home','draw','away')[leader]
        selected=100*probs[leader]
        score='-'.join(map(str,stats['score']))
        score_outcome=('home' if stats['score'][0]>stats['score'][1] else
                       'away' if stats['score'][0]<stats['score'][1] else 'draw')
        draw_exception=score_outcome=='draw' and outcome!='draw'
        label,margin=_published_confidence(probs,score_outcome)
        score_selected=100*probs[('home','draw','away').index(score_outcome)]
        row['legacy_fixture_forecast']={k: v for k, v in source.items() if k != 'fixture_market_bookmaker_inputs'}
        row['fixture_availability'] = availability
        row['fixture_venue_shadow'] = venue_shadow
        if model.get('dynamic_fixture_learning'):
            learning=model['dynamic_fixture_learning']
            control={k:v for k,v in model.items() if k not in ('outcome_tiebreaker','dynamic_fixture_learning','allocation_concentration','conditional_score_share',
                     'ensemble_components','draw_response','recent_response','recent_profiles','score_error_response',
                     'venue_context_response','venue_result_profiles')}
            control_grid=forecast(control,row['home_team'],row['away_team'],
                                  market_rates if has_market else None,market_probs if has_market else None,
                                  learning['established_rate_weight'] if has_market else 0.,
                                  learning['established_outcome_weight'] if has_market else 0.,rate_modifiers=modifiers)
            if paired_reference:
                control_football = forecast(control, row['home_team'], row['away_team'], rate_modifiers=modifiers)
                control_grid, _ = blend_reference(
                    control_football, reference, rate_weight=learning['established_rate_weight'],
                    freshness=reference_freshness,
                )
            if score_factors is not None:
                control_grid = apply_score_bands(control_grid, score_factors)
            row['fixture_dynamic_learning']={**learning,'baseline_joint_score_grid':control_grid.tolist()}
        if model.get('outcome_tiebreaker') and not model.get('draw_response'):
            policy=model['outcome_tiebreaker']
            # Save whether this particular fixture changed, plus the original
            # grid for later paired evaluation. This does not rewrite history.
            control={k:v for k,v in model.items() if k!='outcome_tiebreaker'}
            control_grid=forecast(control,row['home_team'],row['away_team'],
                                  market_rates if has_market else None,market_probs if has_market else None,
                                  rw,ow,rate_modifiers=modifiers)
            if paired_reference:
                control_football = forecast(control, row['home_team'], row['away_team'], rate_modifiers=modifiers)
                control_grid, _ = blend_reference(
                    control_football, reference, rate_weight=model['rate_weight'], freshness=reference_freshness,
                )
            if score_factors is not None:
                control_grid = apply_score_bands(control_grid, score_factors)
            row['fixture_outcome_tiebreaker']={
                'version':policy['version'],'status':'experimental',
                'weight':.25,'margin':.05,
                'max_probability_shift':.03,
                'applied':bool(not np.array_equal(control_grid,grid)),
                'training_through_gw':policy['model']['training_through_gw'],
                'baseline_joint_score_grid':control_grid.tolist()}
        row['fixture_availability_rate_modifiers'] = list(modifiers)
        row['fixture_availability_validation'] = (
            'bounded_prospective; historical availability snapshots unavailable'
            if availability is not None else 'disabled')
        # [KEYWORD: PROSPECTIVE_AVAILABILITY_BASELINE] Save the unadjusted opinion
        # issued at the SAME time, including its grid, for paired future scoring.
        # Never compare this extension with a baseline refitted after the result.
        baseline_grid = forecast(model,row['home_team'],row['away_team'],
                                 market_rates if has_market else None,
                                 market_probs if has_market else None,rw,ow,market_freshness=freshness)
        if paired_reference and availability is not None:
            unadjusted_football = forecast(model, row['home_team'], row['away_team'])
            baseline_grid, _ = blend_reference(
                unadjusted_football, reference, rate_weight=model['rate_weight'], freshness=reference_freshness,
            )
        if score_factors is not None:
            baseline_grid = apply_score_bands(baseline_grid, score_factors)
        if venue is not None:
            baseline_grid = venue_grid(baseline_grid, venue)
        row['fixture_availability_baseline'] = (
            {**summarize(baseline_grid),'joint_score_grid':baseline_grid.tolist()}
            if availability is not None else None)
        components=model.get('ensemble_components') or [{'weight':1.,'model':model}]
        actual_rw=sum(c['weight']*c['model'].get('rate_weight',rw)*
                      (freshness if c['model'].get('post_market_results') else 1.) for c in components) if has_market else 0.
        actual_ow=sum(c['weight']*c['model'].get('outcome_weight',ow)*
                      (freshness if c['model'].get('post_market_results') else 1.) for c in components) if has_market else 0.
        if paired_reference:
            actual_rw = actual_ow = reference_weight
            base_probs = hda(football_grid)
        row['fixture_market_freshness_evidence']=freshness
        row['fixture_market_freshness_active']=any(c['model'].get('post_market_results') for c in components)
        row.update(fixture_model_version=model['schema'],fixture_model_training_matches=model['training_matches'],
                   fixture_model_training_through_gw=model['current_training_through_gw'],
                   fixture_model_half_life=model['half_life'],fixture_model_ridge=model['ridge'],
                   fixture_model_rho=model['rho'],fixture_model_rate_market_weight=actual_rw,
                   fixture_conditional_score_share=model.get('conditional_score_share',0.),
                   fixture_ensemble_weights=(model.get('dynamic_fixture_learning') or {}).get('ensemble_weights',{}),
                   fixture_draw_response_active=bool(model.get('draw_response') or any(c['model'].get('draw_response') for c in model.get('ensemble_components',[]))),
                   fixture_recent_response_active=bool(model.get('recent_response') or any(c['model'].get('recent_response') for c in model.get('ensemble_components',[]))),
                   fixture_venue_context_active=bool(model.get('venue_context_response') or any(c['model'].get('venue_context_response') for c in model.get('ensemble_components',[]))),
                   fixture_joint_score_grid=grid.tolist(),
                   score_distribution_family='regularized_two_season_poisson_dc_market_joint',
                   fixture_source_diagnostics='legacy components retained; production analytical output uses the joint score grid')
        if paired_reference:
            row['score_distribution_family'] = 'football_dc_and_goal_lines_poisson_grid'
        row['source_lam_h']=round(stats['home_xg'],3)
        row['source_lam_a']=round(stats['away_xg'],3)
        row['independent_lam_h']=round(independent_rates[0],3)
        row['independent_lam_a']=round(independent_rates[1],3)
        for side,mean_key,cs_key,penalty_key in [('home','home_xg','home_cs','home_gc_penalty'),
                                               ('away','away_xg','away_cs','away_gc_penalty')]:
            row['predicted_'+side+'_xg']=round(stats[mean_key],3)
            row['raw_predicted_'+side+'_xg']=round(stats[mean_key],3)
            row['fixture_calibration_'+side+'_factor']=1.0
            row[side+'_cs_prob']=round(100*stats[cs_key],2)
            row[side+'_expected_gc_penalty']=round(stats[penalty_key],4)
            row[side+'_goal_dispersion_alpha']=0.0
            row[side+'_cs_raw_grid']=round(100*stats[cs_key],2)
            row[side+'_cs_target']=round(100*stats[cs_key],2)
        row.update(fixture_calibration_version='two_season_joint_direct',
                   fixture_calibration_sample_count=model['training_matches'],
                   final_predicted_score=score,most_likely_score=score,
                   final_confidence=round(100*stats['score_probability'],2),
                   most_likely_prob=round(100*stats['score_probability'],2),
                   exact_score_prob=round(100*stats['score_probability'],2),
                   outcome_confidence=round(score_selected,2),raw_outcome_confidence=round(selected,2),
                   outcome_confidence_margin=round(margin,2),confidence_label=label,
                   confidence_calibration_scale=1.0,
                   fixture_score_selection=score_selection,
                   representative_outcome=score_outcome,representative_matches_final_hda_leader=score_outcome==outcome,
                   representative_is_explicit_double_chance_exception=draw_exception,
                   representative_reason=('Draw is the highest-probability individual score; H/D/A favourite is unchanged'
                                          if draw_exception else 'Leading outcome from validated two-season joint distribution'),
                   conditioned_score_selection_method=score_selection if score_selection!='outcome_conditioned' else 'validated_two_season_joint_mode',
                   representative_score_method=score_selection if score_selection!='outcome_conditioned' else 'validated_two_season_joint_mode',
                   representative_score_top_candidates=[{**c,'outcome':score_outcome} for c in stats['top_scores']],
                   outcome_market_weight=actual_ow,outcome_model_weight=1-actual_ow,
                   effective_market_weight=actual_ow,
                   outcome_calibration_active=False,totals_dispersion_calibration_factor=1.0,
                   outcome_calibration_home_factor=1.0,outcome_calibration_draw_factor=1.0,
                   outcome_calibration_away_factor=1.0,
                   over_2_5_prob=round(100*sum(grid[h,a] for h in range(13) for a in range(13) if h+a>=3),2),
                   over_3_5_prob=round(100*sum(grid[h,a] for h in range(13) for a in range(13) if h+a>=4),2))
        row['both_teams_to_score_prob'] = round(100 * grid[1:, 1:].sum(), 2)
        row['home_win_to_nil_prob'] = round(100 * grid[1:, 0].sum(), 2)
        row['away_win_to_nil_prob'] = round(100 * grid[0, 1:].sum(), 2)
        for key,p in zip(('home_win_prob','draw_prob','away_win_prob'),probs):
            row[key]=round(100*p,2)
        for key,p in zip(('pre_outcome_calibration_home_win_prob','pre_outcome_calibration_draw_prob',
                          'pre_outcome_calibration_away_win_prob'),probs):
            row[key]=round(100*p,2)
        # Analytical diagnostic now refers to this deterministic model. Old MC
        # remains a legacy source and is not presented as an independent new fit.
        for key,p in zip(('analytic_home_win_prob','analytic_draw_prob','analytic_away_win_prob'),probs):
            row[key]=round(100*p,2)
        for key,p in zip(('football_model_home_win_prob','football_model_draw_prob','football_model_away_win_prob'),base_probs):
            row[key]=round(100*p,2)
        row['analytic_most_likely_score']=score
        row['analytic_most_likely_prob']=round(100*stats['score_probability'],2)
        row['analytic_home_cs_prob']=row['home_cs_prob']
        row['analytic_away_cs_prob']=row['away_cs_prob']
        row['raw_analytic_outcome']=score_outcome
        row['conditioned_engine_score_consensus']=False
        row['conditional_analytic_outcome']=score_outcome
        row['conditional_analytic_outcome_mass']=round(score_selected,2)
        row['conditional_sim_outcome']=score_outcome
        for i,c in enumerate(stats['top_scores'][:3],1):
            row[f'conditional_analytic_top{i}_score']=c['score']
            row[f'conditional_analytic_top{i}_prob']=round(100*c['probability'],2)
            row[f'conditional_sim_top{i}_score']=None
            row[f'conditional_sim_top{i}_prob']=None
        row['key_factor']=(f"Two-season regularized attack/defence model ({model['training_matches']} prior matches); "
                           f"market rate/outcome weights {rw:.0%}/{ow:.0%}; one coherent score distribution.")
        if paired_reference:
            row['key_factor'] = (
                f"Two-season football model and a margin-adjusted Poisson grid fitted to totals and handicaps "
                f"({len(reference['sources'])} sources, {reference_weight:.0%} grid weight). "
                "Winner odds are an independent cross-check."
            )
        if score_selection=='joint_modal_draw_v1':
            row['key_factor'] += ' Exact-score selection allows the highest-probability draw cell; aggregate H/D/A probabilities remain separate.'
        if score_factors is not None:
            row['key_factor'] += ' Draw and goal-total probabilities use prior results.'
        if venue is not None:
            row['key_factor'] += f" Venue adjustment uses {venue['matches']} prior matches."
        if score_selection in (SCORE_SELECTION, CHANCE_SELECTION):
            row['representative_reason'] = 'Representative score from rounded expected goals.'
            row['key_factor'] += ' The score uses rounded expected goals.'
        if score_selection in (FORM_SELECTION, GUARDED_FORM_SELECTION, CHANCE_SELECTION):
            row['representative_reason'] = 'Close wins are checked against five matches of xG and xGC.'
            row['key_factor'] += ' Recent xG and xGC inform clean-sheet and three-goal calls.'
            if score_selection == GUARDED_FORM_SELECTION:
                row['key_factor'] += ' A three-goal upgrade requires at least 60% of the probability of the matching two-goal score.'
        if model.get('outcome_tiebreaker'):
            row['key_factor'] += ' Experimental outcome learner receives up to 25% weight only inside a five-percentage-point outcome tie, with a three-point probability-shift cap; prospective accuracy unproven.'
        if model.get('dynamic_fixture_learning'):
            row['key_factor'] += f" Chronological selector: {model['dynamic_fixture_learning']['recipe']}; selected using earlier completed GWs only."
        if row['fixture_venue_context_active']:
            row['key_factor'] += ' Opponent-adjusted recent results, home/away context and chance quality shift outcome probabilities by at most five percentage points.'
        if model.get('ensemble_components'):
            row['key_factor'] += ' Full score grids use weights learned on earlier development rounds and checked on separate later rounds.'
        elif model.get('conditional_score_share'):
            row['key_factor'] += ' Score probabilities within each outcome blend 50% football-only shape; calibrated H/D/A masses are preserved.'
        if availability is not None:
            row['key_factor'] += ' Next-GW availability affects football rates only; bounded to +/-5%, under prospective evaluation.'
        output.append(row)
    return output
