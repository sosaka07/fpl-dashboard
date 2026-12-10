"""Offline model selection on last season, then chronological current-season evaluation."""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text
import json
from pathlib import Path
from statistics import mean
import math
import numpy as np
from models.fixture_strength import load_matches,fit_strength,forecast,summarize,score_grid
from dynamic_fdr import normalize_team_name

ROOT = Path(__file__).resolve().parent

# [KEYWORD: LEARNING_CACHE_VERSION] Bump when selection/gate logic changes;
# candidate values and data are also fingerprinted before reusing any decision.
DYNAMIC_LEARNING_VERSION='causal_candidate_controller_v7'


def select_dynamic_recipe(evaluations,target_gw):
    """Select on earlier development weeks, check on earlier validation weeks."""
    # [KEYWORD: PREDICT_THEN_LEARN] The target GW and all later results are
    # filtered HERE, not merely by callers. Pending/partial weeks do not select
    # hyperparameters. No repeated fitting against the week being predicted.
    prior=[r for r in evaluations if int(r['gw'])<int(target_gw) and r.get('complete_week')]
    weeks=sorted({r['gw'] for r in prior})
    fallback={'recipe':'established','reason':'insufficient_prior_complete_weeks',
              'selection_before_gw':int(target_gw),'development_weeks':[],'validation_weeks':[]}
    if len(weeks)<4 or len(prior)<40:return fallback
    validation_weeks=weeks[-2:];development_weeks=weeks[:-2]
    dev=[r for r in prior if r['gw'] in development_weeks]
    val=[r for r in prior if r['gw'] in validation_weeks]
    def metrics(rows,name):
        return {m:mean(r['candidates'][name][m] for r in rows)
                for m in ('brier','log_loss','score_log_loss','cs_brier','correct','exact')}
    names=list(dev[0]['candidates'])
    development={name:metrics(dev,name) for name in names}
    # One choice from development only. If its later check fails, return to the
    # established recipe; do not keep trying runners-up on the validation set.
    # [KEYWORD: SCORELINE_DEVELOPMENT_GATE] Distribution challengers target
    # exact-score probability as well as H/D/A. Choose on development ONLY;
    # validation checks that one choice, never a succession of runners-up.
    base=development['established']
    def score_recipe(name):return name.startswith(('allocation_','score_shape_'))
    # [KEYWORD: SCORE_SHAPE_PROMOTION] The outcome-preserving blend has an
    # explicit hit-rate gate: no earlier score regression and more exact hits
    # in the separate later check, with improved score likelihood in both.
    # Allocation alternatives retain their existing likelihood margin.
    def score_margin(name):return 0. if name.startswith('score_shape_') else .005
    score_candidates=[name for name in names if score_recipe(name)
                      and development[name]['score_log_loss']<base['score_log_loss']-score_margin(name)
                      and development[name]['brier']<=base['brier']+.0001
                      and development[name]['log_loss']<=base['log_loss']+.0001
                      and development[name]['cs_brier']<=base['cs_brier']+.003
                      and development[name]['correct']>=base['correct']
                      and development[name]['exact']>=base['exact']]
    # [KEYWORD: ELIGIBILITY_BEFORE_SELECTION] Reject development regressions
    # before ranking. Previously a lower-Brier recipe with fewer correct
    # outcomes could win, fail its guardrail, and mask an eligible recipe.
    # This filtering reads development data only, not the validation results.
    eligible=[name for name in names if not score_recipe(name)
              and development[name]['correct']>=base['correct']
              and development[name]['exact']>=base['exact']
              and development[name]['score_log_loss']<=base['score_log_loss']+.005
              and development[name]['cs_brier']<=base['cs_brier']+.003]
    chosen=(min(score_candidates,key=lambda name:development[name]['score_log_loss']) if score_candidates else
            min(eligible,key=lambda name:(development[name]['brier'],development[name]['score_log_loss'],name!='established')))
    control=metrics(val,'established');candidate=metrics(val,chosen)
    passes=(chosen!='established'
            and development[chosen]['correct']>=development['established']['correct']
            and candidate['correct']>=control['correct']
            and candidate['exact']>=control['exact']
            and candidate['brier']<=control['brier']+.0001
            and candidate['log_loss']<=control['log_loss']+.0001
            and candidate['score_log_loss']<=control['score_log_loss']+.005
            and candidate['cs_brier']<=control['cs_brier']+.003
            and (not score_recipe(chosen) or
                 (development[chosen]['exact']>=base['exact'] and candidate['exact']>=control['exact']
                  and candidate['score_log_loss']<control['score_log_loss']-score_margin(chosen)))
            and (not chosen.startswith('score_shape_') or candidate['exact']>control['exact'])
            and (candidate['brier']<control['brier']-.001 or candidate['correct']>control['correct']
                 or (score_recipe(chosen) and candidate['score_log_loss']<control['score_log_loss']-score_margin(chosen))))
    return {'recipe':chosen if passes else 'established',
            'reason':'prior_validation_passed' if passes else 'established_retained',
            'development_choice':chosen,'selection_before_gw':int(target_gw),
            'development_weeks':development_weeks,'validation_weeks':validation_weeks,
            'development':development,'validation_control':control,'validation_candidate':candidate}


def select_weighted_recipe(evaluations,target_round,fallback):
    """Fit one bounded mixture on development; check it once on later rounds."""
    from scipy.optimize import minimize
    prior=[r for r in evaluations if r['round']<target_round and r.get('complete_week')]
    rounds=sorted({r['round'] for r in prior})[-14:]
    if len(rounds)<8:return fallback
    development_rounds=rounds[:-2];validation_rounds=rounds[-2:]
    dev=[r for r in prior if r['round'] in development_rounds]
    val=[r for r in prior if r['round'] in validation_rounds]
    if len(dev)<60 or len(val)<20:return fallback
    incumbent=fallback['recipe']
    names=list(dict.fromkeys([incumbent,'score_shape_half_near_tie','draw_score_shape','recent_score_shape','error_score_shape',
                              'less_rate_market','football_only']))
    names=[name for name in names if name in dev[0]['candidates']]
    if len(names)<2:return fallback
    # [KEYWORD: PRIOR_ONLY_STACKING] A fixed 14-round window limits stale
    # evidence; regularization anchors the prior recipe. Each new learned head
    # has <=25% weight. Fit proper probability losses, never target hit counts.
    anchor=np.full(len(names),.15/(len(names)-1));anchor[0]=.85
    score=np.array([[math.exp(-r['candidates'][name]['score_log_loss']) for name in names] for r in dev])
    outcome=np.array([[math.exp(-r['candidates'][name]['log_loss']) for name in names] for r in dev])
    importance=np.exp2(-(max(development_rounds)-np.array([r['round'] for r in dev]))/12.)
    def objective(w):
        sp=np.maximum(score@w,1e-15);op=np.maximum(outcome@w,1e-15)
        value=-np.sum(importance*(np.log(sp)+np.log(op)))+10*np.sum((w-anchor)**2)
        grad=-score.T@(importance/sp)-outcome.T@(importance/op)+20*(w-anchor)
        return float(value),grad
    bounds=[(0.,.25 if n!=incumbent and n in ('draw_score_shape','recent_score_shape','error_score_shape') else 1.) for n in names]
    fit=minimize(objective,anchor,jac=True,method='SLSQP',bounds=bounds,
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],
                 options={'ftol':1e-10,'maxiter':100})
    if not fit.success:raise ValueError('Fixture stacking fit failed: '+fit.message)
    weights=np.maximum(fit.x,0.);weights/=weights.sum()
    def metrics(rows,mixture):
        stats=[summarize(sum(w*r['grids'][name] for w,name in zip(weights,names)),r['hg'],r['ag'])
               if mixture else r['candidates'][incumbent] for r in rows]
        return {key:mean(s[key] for s in stats) for key in ('brier','log_loss','score_log_loss','cs_brier','correct','exact')}
    checks={}
    for label,rows in (('development',dev),('validation',val)):
        control=metrics(rows,False);candidate=metrics(rows,True)
        passed=(candidate['correct']+1e-12>=control['correct'] and candidate['exact']+1e-12>=control['exact']
                and candidate['brier']<=control['brier']+.0001
                and candidate['log_loss']<=control['log_loss']+.0001
                and candidate['score_log_loss']<=control['score_log_loss']+.0001
                and candidate['cs_brier']<=control['cs_brier']+.003
                and (candidate['brier']<control['brier']-.001 or candidate['score_log_loss']<control['score_log_loss']-.001
                     or candidate['correct']>control['correct'] or candidate['exact']>control['exact']))
        checks[label]={'control':control,'candidate':candidate,'passed':passed}
    diagnostics={'weights':dict(zip(names,map(float,weights))),
                 'development_rounds':development_rounds,'validation_rounds':validation_rounds,'checks':checks}
    if not all(c['passed'] for c in checks.values()):return {**fallback,'ensemble_check':diagnostics}
    return {**fallback,'recipe':'validated_ensemble','reason':'earlier_development_and_validation_passed',
            'ensemble_weights':diagnostics['weights'],'ensemble_incumbent':incumbent,'ensemble_check':diagnostics}


def refresh_dynamic_fixture_policy(root=ROOT,persist=True):
    """Reconstruct GW1 onward in memory; update existing policy/calibration only."""
    import hashlib
    from models.fixture_outcomes import dynamic_recipe_family,fit_outcomes,fit_draw_response,configure_recipe,market_evidence_freshness
    from models.fixture_process import (recent_profiles,recent_feature_pair,fit_recent_response,
        venue_result_profiles,venue_context_features,fit_venue_context_response)
    from models.fixture_head_calibration import fit_score_error_response
    from models.fixture_strength import predict_rates
    from models.fixture_chances import chance_targets
    from diagnose_fixture_forecasts import scoreline_error_breakdown
    from datetime import timedelta
    from utils.prediction_archive import utc_time
    from utils.prediction_archive import select_fixture_snapshot,gameweek_cutoff
    root=Path(root)
    cfg=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    policy_path=root/'fixture_outcome_tiebreaker.json'
    if not policy_path.exists():raise ValueError('Existing fixture outcome policy is required')
    policy=json.loads(policy_path.read_text(encoding='utf8'))
    if policy.get('automatic_learning',{}).get('enabled') is False:
        return {'enabled':False,'reason':'explicitly_disabled'}
    features=json.loads((root/'fpl_features.json').read_text(encoding='utf8'))
    targets={int(p['next_gameweek']) for p in features if p.get('next_gameweek') is not None}
    if len(targets)!=1:raise ValueError('Ambiguous upcoming fixture learning GW')
    target=targets.pop()
    matches=load_matches(root,before_gw=target)
    actual_path=root/'fpl_actual_history_26_27.json'
    actual_history=json.loads(actual_path.read_text(encoding='utf8')) if actual_path.exists() else {}
    process_matches,process_coverage=chance_targets(matches,actual_history,.5)
    process_lookup={(r['season'],r['gw'],r['home'],r['away']):[r['hg'],r['ag']] for r in process_matches}
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    current=[r for r in matches if r['season']==1]
    complete={g:sum(r['gw']==g for r in current)==len(history.get(str(g),{}))
              and len(history.get(str(g),{}))>0 for g in {r['gw'] for r in current}}
    snapshots={}
    for r in current:
        record=next((v for v in history.get(str(r['gw']),{}).values()
                     if normalize_team_name(v['home_team'])==r['home']
                     and normalize_team_name(v['away_team'])==r['away']),{})
        cutoff=gameweek_cutoff(history.get(str(r['gw']),{}))
        # Whole-GW simulation uses one deadline/first-kickoff cutoff for every
        # fixture, so later matches cannot benefit from midweek result/news runs.
        snapshots[(r['gw'],r['home'],r['away'])]=(
            select_fixture_snapshot(record,{'kickoff_time':cutoff.isoformat()})[0] if cutoff else None)
    recipes=dynamic_recipe_family(cfg['rate_weight'],cfg['outcome_weight'])
    inputs={'version':DYNAMIC_LEARNING_VERSION,'target':target,'matches':matches,'recipes':recipes,'process_targets':process_matches,
            'base':[cfg['half_life'],cfg['ridge'],cfg['rho_mode']],
            'outcome':[policy.get('half_life',180),policy.get('ridge',4)],
            'snapshots':{str(key):{k:(snap or {}).get(k) for k in (
                'market_lam_h','market_lam_a','market_home_win_prob','market_draw_prob',
                'market_away_win_prob','fixture_availability_rate_modifiers','saved_at_utc','market_last_update')}
                for key,snap in snapshots.items()}}
    signature=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    cached=policy.get('automatic_learning') or {}
    if cached.get('input_signature')==signature:
        if persist:
            calibration_path=root/'fixture_model_calibration.json'
            calibration=json.loads(calibration_path.read_text(encoding='utf8'))
            if calibration.get('dynamic_fixture_learning')!=cached:
                calibration['dynamic_fixture_learning']=cached
                _atomic_write_text(calibration_path, json.dumps(calibration,indent=2))
        return cached
    evaluated=[];decisions=[];learning=[];observations=[]
    for season,gw in sorted({(r['season'],r['gw']) for r in matches if r['season']==1 or r['gw']>=4}):
        number=38*season+gw
        fixtures=[r for r in matches if (r['season'],r['gw'])==(season,gw)]
        cutoff=(gameweek_cutoff(history.get(str(gw),{})) if season else None) or min(utc_time(r['date']) for r in fixtures)
        known=lambda r:utc_time(r['date'])+timedelta(hours=3)<cutoff
        train=[r for r in matches if (r['season'],r['gw'])<(season,gw) and known(r)]
        if len(train)<30:continue
        earlier=[r for r in learning if r['round']<number and known(r)]
        earlier_observations=[r for r in observations if r['round']<number and known(r)]
        profiles=recent_profiles(earlier_observations,number)
        result_profiles=venue_result_profiles(earlier,number)
        venue_response=fit_venue_context_response(earlier)
        draw=fit_draw_response(earlier);response=fit_recent_response(earlier);score_response=fit_score_error_response(earlier)
        decision=select_dynamic_recipe(evaluated,gw) if season else {'recipe':'established','reason':'last_season_learning','development_weeks':[],'validation_weeks':[]}
        if season:decision=select_weighted_recipe(earlier,number,decision)
        model=fit_strength(train,cfg['half_life'],cfg['ridge'],cfg['rho_mode'])
        outcome=fit_outcomes(train,policy.get('half_life',180),policy.get('ridge',4))
        week=[];pending=[]
        for r in fixtures:
            snap=(snapshots.get((gw,r['home'],r['away'])) if season else None) or {}
            mr=[snap.get('market_lam_h') or 0,snap.get('market_lam_a') or 0]
            mp=[snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            freshness=market_evidence_freshness(train,r['home'],r['away'],snap.get('market_last_update'),cutoff.isoformat())
            candidates={};grids={}
            for name,recipe in recipes.items():
                candidate_model=configure_recipe(model,recipe,outcome_policy={'weight':.25,'margin':.05,'model':outcome},
                                                 draw_response=draw,recent_response=response,profiles=profiles,score_response=score_response,
                                                 venue_response=venue_response,result_profiles=result_profiles)
                grid=forecast(candidate_model,r['home'],r['away'],mr if market else None,mp if market else None,
                              recipe['rate_weight'] if market else 0.,recipe['outcome_weight'] if market else 0.,
                              rate_modifiers=snap.get('fixture_availability_rate_modifiers'),market_freshness=freshness)
                grids[name]=grid
                candidates[name]=summarize(grid,r['hg'],r['ag'])
            rates=predict_rates(model,r['home'],r['away'])
            selected_grid=(sum(w*grids[name] for name,w in decision['ensemble_weights'].items())
                           if decision['recipe']=='validated_ensemble' else grids[decision['recipe']])
            week.append({**r,'round':number,'complete_week':complete[gw] if season else len(fixtures)==10,
                         'candidates':candidates,'grids':grids,'base':candidates['score_shape_half_near_tie'],
                         'rates':rates,'recent_features':recent_feature_pair(profiles,r['home'],r['away']),
                         'venue_context_features':venue_context_features(result_profiles,profiles,r['home'],r['away']),
                         'selected':decision['recipe'],'selected_stats':summarize(selected_grid,r['hg'],r['ag']),
                         'archived_input_available':bool(snap)})
            pending.append({**r,'round':number,'rates':rates,
                            'process':process_lookup[(season,gw,r['home'],r['away'])]})
        # Only append the results after choosing the week's recipe and generating
        # all candidate predictions. This is the learning boundary.
        learning.extend(week);observations.extend(pending)
        if not season:continue
        evaluated.extend(week)
        chosen=[r['selected_stats'] for r in week]
        decisions.append({'gw':gw,'training_through_gw':model['current_training_through_gw'],
                          'selected_recipe':decision['recipe'],'reason':decision['reason'],
                          'selection_weeks':decision['development_weeks']+decision['validation_weeks'],
                          'completed_week':complete[gw],'fixtures':len(week),
                          'outcomes_correct':sum(r['correct'] for r in chosen),
                          'exact_scores_correct':sum(r['exact'] for r in chosen)})
    next_decision=select_weighted_recipe(learning,38+target,select_dynamic_recipe(evaluated,target))
    draw=fit_draw_response(learning);response=fit_recent_response(learning);profiles=recent_profiles(observations,38+target);score_response=fit_score_error_response(learning)
    venue_response=fit_venue_context_response(learning);result_profiles=venue_result_profiles(learning,38+target)
    def summary(name=None):
        scores=[r['candidates'][name] if name else r['selected_stats'] for r in evaluated]
        if not scores:return {'fixtures':0}
        return {'fixtures':len(scores),'outcomes_correct':sum(s['correct'] for s in scores),
                'exact_scores_correct':sum(s['exact'] for s in scores),
                **{m:mean(s[m] for s in scores) for m in ('brier','log_loss','score_log_loss','cs_brier')}}
    report={'enabled':True,'version':DYNAMIC_LEARNING_VERSION,'input_signature':signature,
            'selection_target_gw':target,'training_through_gw':max((r['gw'] for r in current),default=0),
            'candidate_recipes':recipes,'selected_recipe':next_decision['recipe'],
            'selection':next_decision,'walk_forward':decisions,'adaptive_summary':summary(),
            'ensemble_weights':next_decision.get('ensemble_weights',{}),
            'draw_model':draw,'recent_response':response,'recent_profiles':profiles,
            'score_error_response':score_response,
            'venue_context_response':venue_response,'venue_result_profiles':result_profiles,
            'learning_matches':len(learning),'process_xg_matches':process_coverage,
            'established_summary':summary('established'),
            'candidate_summaries':{name:summary(name) for name in recipes},
            'candidate_summary_evidence':'Fixed-recipe replays on examined history; recipe selection was not made independently before GW1. Adaptive strategy performance is adaptive_summary.',
            'scoreline_errors':scoreline_error_breakdown([{**r,'stats':r['selected_stats']} for r in evaluated]),
            'established_scoreline_errors':scoreline_error_breakdown([{**r,'stats':r['candidates']['established']} for r in evaluated]),
            'benchmark':{'minimum_outcome_accuracy':.75,'minimum_exact_accuracy':.5,
                         'achieved':bool(evaluated and summary()['outcomes_correct']/len(evaluated)>=.75
                                         and summary()['exact_scores_correct']/len(evaluated)>=.5)},
            'archived_input_fixtures':sum(r['archived_input_available'] for r in evaluated),
            'snapshot_cutoff':'stored_deadline_else_first_gameweek_kickoff',
            'evidence':'Causal reconstructed walk-forward simulation on examined history; not rewritten issued forecasts or untouched validation.',
            'targets_are_not_fit_stopping_rules':True}
    from evaluate_prospective_outcomes import evaluate
    issued=evaluate(root)
    report['issued_forecast_comparison']={k:v for k,v in issued.items() if k!='fixtures'}
    if persist:
        policy['automatic_learning']=report
        policy['active']=(any(recipes[name]['tiebreaker'] and weight>0 for name,weight in next_decision.get('ensemble_weights',{}).items())
                          if next_decision['recipe']=='validated_ensemble' else recipes[next_decision['recipe']]['tiebreaker'])
        policy['status']='experimental'
        policy['validation_through_gw']=max((r['gw'] for r in current),default=0)
        policy['bounded_checks_passed']=True
        policy['evidence']='Automatic chronological selection; see automatic_learning. No accuracy target is guaranteed.'
        policy['rollback']='Set automatic_learning.enabled=false and active=false, then rebuild fixture/player/team outputs.'
        _atomic_write_text(policy_path, json.dumps(policy,indent=2))
        calibration_path=root/'fixture_model_calibration.json'
        calibration=json.loads(calibration_path.read_text(encoding='utf8'))
        calibration['dynamic_fixture_learning']=report
        _atomic_write_text(calibration_path, json.dumps(calibration,indent=2))
    return report


def aggregate(rows):
    keys = ('brier','log_loss','score_log_loss','goal_mae','correct','exact','cs_brier','over25_brier')
    return {'n':len(rows),**{k:round(mean(r[k] for r in rows if k in r),6)
                            for k in keys if any(k in r for r in rows)}}


# ==============================================================================
# [KEYWORD: LAST_SEASON_MODEL_SELECTION]
# Fit earlier rounds, evaluate later rounds. Hyperparameters are selected without
# any current-season results. Current-season recipe selection uses GW2-7 only;
# GW8-10 is reported separately and never used to fit the model for those games.
# ==============================================================================
def train_and_validate():
    matches = load_matches(ROOT,before_gw=11)
    previous = [r for r in matches if r['season']==0]
    current = [r for r in matches if r['season']==1]
    trials = []
    for half_life in (180,365,730):
        for ridge in (8,24):
            for rho_mode in (False,True):
                scores = []
                for gw in range(29,39):
                    train = [r for r in previous if r['gw']<gw]
                    model = fit_strength(train,half_life,ridge,rho_mode)
                    for row in previous:
                        if row['gw']==gw:
                            scores.append(summarize(forecast(model,row['home'],row['away']),row['hg'],row['ag']))
                trials.append({'half_life':half_life,'ridge':ridge,'rho_mode':rho_mode,**aggregate(scores)})
    best = min(trials,key=lambda r:r['score_log_loss'])
    print('Last-season selected',best,flush=True)
    data = json.loads((ROOT/'fixture_model_calibration.json').read_text(encoding='utf-8'))
    rows = [r for v in data['per_gameweek'].values() for r in v['fixtures'] if r.get('outcome_probs')]
    recipes = [(0,0),(.5,0),(.75,0),(.5,.5),(.5,.75),(.75,.5),(.75,.75),(1,1)]
    results = {f'rate_{rw}_outcome_{ow}':[] for rw,ow in recipes}
    baseline = []; predictions=[]
    for gw in range(2,11):
        train = previous+[r for r in current if r['gw']<gw]
        model = fit_strength(train,best['half_life'],best['ridge'],best['rho_mode'])
        for row in (r for r in rows if r['gameweek']==gw):
            gh,ga = row['actual_home_goals'],row['actual_away_goals']
            actual = 0 if gh>ga else 2 if gh<ga else 1
            p = np.array([row['outcome_probs'][k] for k in ('H','D','A')])
            old_score = tuple(map(int,row['predicted_score'].split('-')))
            reconstructed = summarize(score_grid(row['predicted_home_xg'],row['predicted_away_xg']),gh,ga)
            base = {'gw':gw,'brier':float(sum((p[i]-(i==actual))**2 for i in range(3))),
                    'log_loss':-math.log(p[actual]),'correct':int(np.argmax(p)==actual),
                    'exact':int(old_score==(gh,ga)),
                    'goal_mae':(abs(row['predicted_home_xg']-gh)+abs(row['predicted_away_xg']-ga))/2,
                    'score_log_loss':reconstructed['score_log_loss'],
                    'cs_brier':((row['home_cs_prob']-(ga==0))**2+(row['away_cs_prob']-(gh==0))**2)/2}
            baseline.append(base)
            market_rates = (row['market_home_xg'],row['market_away_xg'])
            market_probs = [row[k] for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            for rw,ow in recipes:
                name = f'rate_{rw}_outcome_{ow}'
                grid = forecast(model,row['home_team'],row['away_team'],market_rates,market_probs,rw,ow)
                score = summarize(grid,gh,ga)
                results[name].append({'gw':gw,**score})
                predictions.append({'gw':gw,'home':row['home_team'],'away':row['away_team'],
                    'recipe':name,'training_matches':len(train),'last_training_gw':gw-1,
                    **score})
    def segments(rs):
        return {'development':aggregate([r for r in rs if r['gw']<=7]),
                'holdout':aggregate([r for r in rs if r['gw']>=8]),'overall':aggregate(rs)}
    reports = {name:segments(rs) for name,rs in results.items()}
    comparison = segments(baseline)
    # [KEYWORD: SCORE_MODEL_SELECTION_WITH_OUTCOME_GUARDS]
    # Select conditional score quality on development only. A goal-model change
    # must first retain outcome accuracy and improve probability scoring there.
    eligible = [name for name,v in reports.items()
                if v['development']['correct'] >= comparison['development']['correct']
                and v['development']['brier'] <= comparison['development']['brier']
                and v['development']['log_loss'] <= comparison['development']['log_loss']]
    chosen = min(eligible or reports,key=lambda name: reports[name]['development']['score_log_loss'])
    candidate = reports[chosen]
    passed = all(candidate[seg]['brier'] < comparison[seg]['brier']
                 and candidate[seg]['log_loss'] < comparison[seg]['log_loss']
                 and candidate[seg]['correct'] >= comparison[seg]['correct']
                 and candidate[seg]['exact'] > comparison[seg]['exact']
                 and candidate[seg]['score_log_loss'] < comparison[seg]['score_log_loss']
                 and candidate[seg]['goal_mae'] < comparison[seg]['goal_mae']
                 and candidate[seg]['cs_brier'] <= comparison[seg]['cs_brier']+.003
                 for seg in ('development','holdout'))
    report = {'schema':'fixture_two_season_validation_v1','source_matches':{'previous':len(previous),'current':len(current)},
              'last_season_selection':{'evaluation_rounds':[29,38],'trials':trials,'selected':best},
              'baseline':comparison,'candidates':reports,'selected_recipe':chosen,'promotion_passed':passed,
              'score_log_loss_baseline':'Poisson reconstruction from archived lambdas; original full joint grids were not archived',
              'selection_rule':'Lowest development score NLL among candidates preserving accuracy and improving Brier/log loss',
              'policy':'Training excludes target GW; recipe selected on GW2-7; GW8-10 validation. Historical holdout has been examined previously; future performance remains unverified.'}
    # [KEYWORD: GAMEWEEK_CLUSTERED_UNCERTAINTY] Preserve whole-week dependence.
    # A narrow historical improvement is reported without a significance claim.
    delta_by_week = [mean(n['brier']-b['brier'] for n,b in zip(results[chosen],baseline) if n['gw']==gw)
                     for gw in range(2,11)]
    rng=np.random.default_rng(42)
    boot=np.mean(rng.choice(delta_by_week,size=(5000,len(delta_by_week)),replace=True),axis=1)
    report['brier_delta_clustered_95_interval']=list(map(float,np.quantile(boot,[.025,.975])))
    output=ROOT/'review/fixture_strength'
    output.mkdir(parents=True,exist_ok=True)
    _atomic_write_text(output/'validation.json', json.dumps(report,indent=2))
    _atomic_write_text(output/'paired_predictions.json', json.dumps(predictions,indent=2))
    deployment = fit_strength(matches,best['half_life'],best['ridge'],best['rho_mode'])
    rw,ow = recipes[list(results).index(chosen)]
    deployment.update(rate_weight=rw,outcome_weight=ow,rho_mode=best['rho_mode'],active=passed,
                      validation_gameweeks=[8,9,10],
                      validation=report,training_target_gw=11)
    _atomic_write_text(output/'candidate_model.json', json.dumps(deployment,indent=2))
    print(json.dumps({'chosen':chosen,'passed':passed,'baseline':comparison,'candidate':candidate},indent=2),flush=True)
    return deployment


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--promote',action='store_true',help='Install candidate only when chronological checks pass')
    parser.add_argument('--update-dynamic',action='store_true',help='Update existing policy from chronological prior-GW evaluation; no report files')
    args=parser.parse_args()
    if args.update_dynamic:
        report=refresh_dynamic_fixture_policy()
        score=report.get('adaptive_summary',{})
        print(f"[Dynamic fixture learning] target=GW{report.get('selection_target_gw')} | recipe={report.get('selected_recipe')} | causal outcomes={score.get('outcomes_correct')}/{score.get('fixtures')} | exact={score.get('exact_scores_correct')}/{score.get('fixtures')} | no historical forecasts rewritten",flush=True)
        raise SystemExit(0)
    model=train_and_validate()
    if args.promote:
        if not model['active']:
            raise SystemExit('Candidate failed validation; installed model preserved')
        _atomic_write_text(ROOT/'fixture_strength_model.json', json.dumps(model,indent=2))
