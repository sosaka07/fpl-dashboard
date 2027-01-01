"""Regularized two-season team goal model and a coherent joint score distribution.

No HTTP, club-specific coefficients, player forecasts or page dependencies.
"""
from datetime import datetime
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, roots_genlaguerre, gamma, betaln
from functools import lru_cache
from dynamic_fdr import normalize_team_name


# ==============================================================================
# [KEYWORD: TWO_SEASON_FIXTURE_DATA]
# Only dated, completed league matches enter fitting. Last-season player totals
# are not treated as dated matches. Current target and later GWs are excluded.
# ==============================================================================
def load_matches(root=Path('.'), before_gw=11):
    root = Path(root)
    records = []
    raw = json.loads((root/'premier_league_data/matches.json').read_text(encoding='utf-8'))
    for match in raw['matches']:
        score = match['score']['fullTime']
        if match['status'] != 'FINISHED' or None in (score['home'],score['away']):
            continue
        records.append({'season':0,'gw':int(match['matchday']), 'date':match['utcDate'],
                        'home':normalize_team_name(match['homeTeam']['name']),
                        'away':normalize_team_name(match['awayTeam']['name']),
                        'hg':int(score['home']),'ag':int(score['away'])})
    history = json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf-8'))
    for gw,bucket in history.items():
        if int(gw) >= before_gw:
            continue
        for item in bucket.values():
            actual = item.get('actual') or {}
            if actual.get('finished') is not True or not actual.get('kickoff_time'):
                continue
            records.append({'season':1,'gw':int(gw),'date':actual['kickoff_time'],
                            'home':normalize_team_name(item['home_team']),
                            'away':normalize_team_name(item['away_team']),
                            'hg':int(actual['home_goals']),'ag':int(actual['away_goals'])})
    # [KEYWORD: PARTIAL_GW_TRAINING_HANDOFF] The dynamic stage already fetches
    # official completed fixtures before prediction. Its dated local handoff
    # avoids waiting for the end-of-GW history writer. Never infer dates from
    # forecast timestamps, learn from the target GW, or double-count a match.
    dynamic_path = root/'dynamic_team_ratings.json'
    if dynamic_path.exists():
        dynamic = json.loads(dynamic_path.read_text(encoding='utf8'))
        known = {(r['season'],r['gw'],r['home'],r['away']):r for r in records}
        for row in dynamic.get('prediction_updates', []):
            if (row.get('actual_result_source') != 'official_fpl_api'
                    or row.get('completed') is not True or not row.get('kickoff_time')):
                continue
            gw = int(row['gw'])
            if gw >= int(before_gw):
                continue
            stamp = datetime.fromisoformat(row['kickoff_time'].replace('Z','+00:00'))
            if stamp.tzinfo is None:
                raise ValueError('Official completed-result handoff has an unzoned kickoff')
            hg,ag = map(int,row['score'].split('-'))
            candidate = {'season':1,'gw':gw,'date':row['kickoff_time'],
                         'home':normalize_team_name(row['home_team']),
                         'away':normalize_team_name(row['away_team']),'hg':hg,'ag':ag}
            if min(hg,ag)<0 or not candidate['home'] or not candidate['away']:
                raise ValueError('Invalid official completed-result handoff')
            identity=(1,gw,candidate['home'],candidate['away'])
            if identity in known:
                old=known[identity]
                if (old['hg'],old['ag']) != (hg,ag):
                    raise ValueError('Conflicting completed fixture scores; refusing inconsistent training')
                continue
            records.append(candidate);known[identity]=candidate
    identities = [(r['season'],r['gw'],r['home'],r['away']) for r in records]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate training fixture; refusing double-counted evidence')
    return sorted(records,key=lambda r:(r['season'],r['gw'],r['date'],r['home']))


# ==============================================================================
# [KEYWORD: REGULARIZED_ATTACK_DEFENCE_FIT]
# log goals = league baseline + home advantage + own attack + opponent defence.
# Penalized team effects shrink sparse/promoted teams toward the league prior.
# Decay and penalty are selected on last season, then locked for current replay.
# ==============================================================================
def fit_strength(matches, half_life=365, ridge=10, rho_mode=False, *, current_season_weight=1.0):
    if len(matches)<30:
        raise ValueError('At least 30 completed training matches required')
    teams = sorted({r[k] for r in matches for k in ('home','away')})
    index = {name:i for i,name in enumerate(teams)}
    n = len(teams)
    h = np.array([index[r['home']] for r in matches]);a = np.array([index[r['away']] for r in matches])
    gh = np.array([r['hg'] for r in matches]);ga = np.array([r['ag'] for r in matches])
    dates = np.array([datetime.fromisoformat(r['date'].replace('Z','+00:00')).timestamp()/86400 for r in matches])
    weights = np.exp2(-(dates.max()-dates)/half_life)
    # [KEYWORD: SEASON_RESET_RESEARCH_WEIGHT] Default 1.0 is exactly the
    # established model. A separately validated recipe may give current-season
    # evidence more authority after summer squad/manager changes.
    if not math.isfinite(current_season_weight) or not 1<=current_season_weight<=3:
        raise ValueError('Current-season weight must be between 1 and 3')
    weights *= np.array([current_season_weight if r['season']==1 else 1.0 for r in matches])
    def objective(x):
        lh = x[0]+x[1]+x[2+h]+x[2+n+a]
        la = x[0]+x[2+a]+x[2+n+h]
        mh,ma = np.exp(lh),np.exp(la)
        residual_h = weights*(mh-gh);residual_a = weights*(ma-ga)
        value = np.sum(weights*(mh-gh*lh+ma-ga*la))+.5*ridge*np.sum(x[2:]**2)
        grad = np.zeros_like(x)
        grad[0] = np.sum(residual_h+residual_a);grad[1] = np.sum(residual_h)
        grad[2:] = ridge*x[2:]
        np.add.at(grad,2+h,residual_h);np.add.at(grad,2+a,residual_a)
        np.add.at(grad,2+n+a,residual_h);np.add.at(grad,2+n+h,residual_a)
        return value,grad
    initial = np.zeros(2+2*n)
    initial[0] = math.log(max(.3,float(np.average(ga,weights=weights))))
    initial[1] = math.log(max(.3,float(np.average(gh,weights=weights))))-initial[0]
    result = minimize(objective,initial,jac=True,method='L-BFGS-B',
                      bounds=[(-1,1.5),(-.5,.7)]+[(-1.2,1.2)]*(2*n),options={'maxiter':250,'ftol':1e-11})
    if not result.success:
        raise RuntimeError('Fixture fit failed: '+result.message)
    params = result.x
    model = {'schema':'two_season_poisson_ridge_v1','half_life':half_life,'ridge':ridge,
             'baseline':float(params[0]),'home_advantage':float(params[1]),
             'current_season_weight':float(current_season_weight),
             'attack':dict(zip(teams,map(float,params[2:2+n]))),
             'defence':dict(zip(teams,map(float,params[2+n:]))), 'rho':0.0,
             'training_matches':len(matches),'last_training_date':matches[-1]['date'],
             'current_training_through_gw':max((r['gw'] for r in matches if r['season']==1),default=0)}
    if rho_mode:
        lh = np.exp(params[0]+params[1]+params[2+h]+params[2+n+a])
        la = np.exp(params[0]+params[2+a]+params[2+n+h])
        def loss(rho):
            tau = np.where((gh==0)&(ga==0),1-lh*la*rho,
                  np.where((gh==0)&(ga==1),1+lh*rho,
                  np.where((gh==1)&(ga==0),1+la*rho,np.where((gh==1)&(ga==1),1-rho,1))))
            return -float(np.sum(weights*np.log(np.maximum(tau,1e-8))))
        best = minimize_scalar(loss,bounds=(-.15,.10),method='bounded').x
        model['rho'] = float(best*len(matches)/(len(matches)+100))
    return model


def predict_rates(model,home,away):
    if model.get('ensemble_components'):
        return tuple(sum(c['weight']*predict_rates(c['model'],home,away)[i]
                         for c in model['ensemble_components']) for i in (0,1))
    home,away = normalize_team_name(home),normalize_team_name(away)
    attack,defence = model['attack'],model['defence']
    # Unknown teams use a population prior; no invented promoted-club strength.
    lh = math.exp(model['baseline']+model['home_advantage']+attack.get(home,0)+defence.get(away,0))
    la = math.exp(model['baseline']+attack.get(away,0)+defence.get(home,0))
    if model.get('recent_response'):
        from models.fixture_process import recent_rate_factors
        factors=recent_rate_factors(model['recent_response'],model.get('recent_profiles',{}),home,away)
        lh,la=lh*factors[0],la*factors[1]
    return min(5.5,max(.15,lh)),min(5.5,max(.15,la))


# ==============================================================================
# [KEYWORD: COHERENT_JOINT_FIXTURE_DISTRIBUTION]
# All probabilities, score selection, clean sheets and concession penalties are
# marginals of one normalized grid. Market reweighting preserves within-outcome
# conditional score probabilities instead of independently patching each output.
# ==============================================================================
def score_grid(lh,la,rho=0.0,max_goals=12):
    goals = np.arange(max_goals+1)
    home = np.exp(-lh+goals*np.log(lh)-gammaln(goals+1))
    away = np.exp(-la+goals*np.log(la)-gammaln(goals+1))
    grid = np.outer(home,away)
    grid[0,0] *= max(1e-8,1-lh*la*rho)
    grid[0,1] *= max(1e-8,1+lh*rho)
    grid[1,0] *= max(1e-8,1+la*rho)
    grid[1,1] *= max(1e-8,1-rho)
    return grid/grid.sum()


def hda(grid):
    return np.array([np.tril(grid,-1).sum(),np.trace(grid),np.triu(grid,1).sum()])


def allocation_score_grid(lh,la,rho=0.,concentration=0.,max_goals=12):
    # [KEYWORD: GOAL_ALLOCATION_CALIBRATION] A Poisson match total with a
    # Beta-binomial allocation allows more one-sided games than independent
    # scoring. Only the fixed research concentrations are eligible; zero is
    # exactly the established distribution. Activation needs earlier-week
    # evidence, never the realised score of the fixture being predicted.
    if concentration==0:return score_grid(lh,la,rho,max_goals)
    if concentration not in (8.,20.):
        raise ValueError('Goal allocation concentration outside candidate family')
    h,a=np.indices((max_goals+1,max_goals+1));total=h+a
    mu=lh+la;share=lh/mu;k=float(concentration)
    grid=np.exp(-mu+total*np.log(mu)-gammaln(h+1)-gammaln(a+1)
                +betaln(h+share*k,a+(1-share)*k)-betaln(share*k,(1-share)*k))
    grid[0,0]*=max(1e-8,1-lh*la*rho)
    grid[0,1]*=max(1e-8,1+lh*rho)
    grid[1,0]*=max(1e-8,1+la*rho)
    grid[1,1]*=max(1e-8,1-rho)
    return grid/grid.sum()


def blend_conditional_scores(grid,football_grid,share=.5):
    # [KEYWORD: CONDITIONAL_SCORE_SHAPE] Outcome probability and the score
    # conditional on that outcome are different calibration tasks. Blend the
    # football-only score shape INSIDE each H/D/A region, preserving the issued
    # H/D/A masses. Goals, clean sheets and concession penalties still come
    # from the single resulting grid. No fixture result is an input.
    if share==0:return grid
    if share!=.5:raise ValueError('Conditional score share outside candidate family')
    base=np.asarray(grid,dtype=float);football=np.asarray(football_grid,dtype=float)
    if (base.shape!=football.shape or base.ndim!=2 or base.shape[0]!=base.shape[1]
            or not np.isfinite(base).all() or not np.isfinite(football).all()
            or (base<0).any() or (football<0).any()
            or abs(base.sum()-1)>1e-8 or abs(football.sum()-1)>1e-8):
        raise ValueError('Invalid score grid for conditional blend')
    result=base.copy();h,a=np.indices(base.shape)
    for mask in (h>a,h==a,h<a):
        mass=base[mask].sum();source_mass=football[mask].sum()
        if source_mass<=0:raise ValueError('Football score shape has an empty outcome')
        result[mask]=(1-share)*base[mask]+share*football[mask]*(mass/source_mass)
    return result


@lru_cache(maxsize=8)
def _tempo_quadrature(alpha):
    shape=1./alpha
    nodes,weights=roots_genlaguerre(20,shape-1.)
    return nodes/shape,weights/gamma(shape)


def tempo_score_grid(lh,la,rho=0.,alpha=0.,max_goals=12):
    # [KEYWORD: SHARED_MATCH_TEMPO] A latent mean-one Gamma pace captures
    # both teams sharing a quiet/open match. Unlike independent Poissons this
    # can represent correlated low/high totals. Alpha is selected on last
    # season only; default zero reproduces the current grid exactly.
    if alpha==0:return score_grid(lh,la,rho,max_goals)
    if not math.isfinite(alpha) or not .02<=alpha<=.35:
        raise ValueError('Match-tempo dispersion outside validated research bounds')
    pace,weights=_tempo_quadrature(float(alpha))
    goals=np.arange(max_goals+1)
    hp=np.exp(-lh*pace[:,None]+goals[None,:]*np.log(lh*pace[:,None])-gammaln(goals+1))
    ap=np.exp(-la*pace[:,None]+goals[None,:]*np.log(la*pace[:,None])-gammaln(goals+1))
    grid=np.einsum('k,ki,kj->ij',weights,hp,ap)
    grid[0,0]*=max(1e-8,1-lh*la*rho)
    grid[0,1]*=max(1e-8,1+lh*rho)
    grid[1,0]*=max(1e-8,1+la*rho)
    grid[1,1]*=max(1e-8,1-rho)
    return grid/grid.sum()


def forecast(model,home,away,market_rates=None,market_probs=None,rate_weight=0.0,outcome_weight=0.0,
             *, rate_modifiers=None, market_freshness=1.):
    # [KEYWORD: COHERENT_FIXTURE_ENSEMBLE] Average full distributions, not
    # independently chosen winners, means or scorelines. Every component uses
    # the same issued market/availability inputs and earlier training cutoff.
    if model.get('ensemble_components'):
        components=model['ensemble_components'];weights=[float(c['weight']) for c in components]
        if any(not math.isfinite(w) or w<0 for w in weights) or abs(sum(weights)-1)>1e-8:
            raise ValueError('Invalid fixture ensemble weights')
        return sum(w*forecast(c['model'],home,away,market_rates,market_probs,
                              c['model'].get('rate_weight',rate_weight),c['model'].get('outcome_weight',outcome_weight),
                              rate_modifiers=rate_modifiers,market_freshness=market_freshness) for w,c in zip(weights,components))
    if model.get('post_market_results'):
        if not math.isfinite(market_freshness) or not .25 <= market_freshness <= 1.:
            raise ValueError('Market freshness outside validated candidate bounds')
        rate_weight *= market_freshness
        outcome_weight *= market_freshness
    lh,la = predict_rates(model,home,away)
    # [KEYWORD: AVAILABILITY_BEFORE_MARKET] Neutral/default inputs reproduce the
    # validated baseline exactly. Never multiply market rates or final marginals.
    if rate_modifiers is not None:
        if len(rate_modifiers) != 2 or any(not math.isfinite(v) or not .95 <= v <= 1.05
                                          for v in rate_modifiers):
            raise ValueError('Availability rate modifiers must be bounded to +/-5%')
        lh, la = lh * rate_modifiers[0], la * rate_modifiers[1]
    football_rates=(lh,la)
    if market_rates is not None and min(market_rates)>0:
        lh,la = ((1-rate_weight)*v+rate_weight*m for v,m in zip((lh,la),market_rates))
    concentration=model.get('allocation_concentration',0.)
    if concentration:
        if model.get('tempo_alpha',0.):
            raise ValueError('Joint tempo/allocation recipe has not been validated')
        grid=allocation_score_grid(lh,la,model['rho'],concentration)
    else:
        grid = tempo_score_grid(lh,la,model['rho'],model.get('tempo_alpha',0.))
    if market_probs is not None and outcome_weight>0:
        raw = hda(grid)
        market = np.array(market_probs,dtype=float);market /= market.sum()
        target = (1-outcome_weight)*raw+outcome_weight*market
        for h in range(grid.shape[0]):
            for a in range(grid.shape[1]):
                kind = 0 if h>a else 2 if h<a else 1
                grid[h,a] *= target[kind]/raw[kind]
        grid /= grid.sum()
    if model.get('outcome_tiebreaker'):
        from models.fixture_outcomes import apply_tiebreaker
        grid=apply_tiebreaker(grid,model['outcome_tiebreaker'],home,away)
    if model.get('conditional_score_share',0.):
        if concentration:raise ValueError('Combined allocation/conditional score recipe has not been validated')
        football_grid=tempo_score_grid(*football_rates,model['rho'],model.get('tempo_alpha',0.))
        grid=blend_conditional_scores(grid,football_grid,model['conditional_score_share'])
    if model.get('draw_response'):
        from models.fixture_outcomes import apply_draw_response
        grid=apply_draw_response(grid,model['draw_response'],home,away)
    if model.get('score_error_response'):
        from models.fixture_head_calibration import apply_score_error_response
        grid=apply_score_error_response(grid,model['score_error_response'])
    if model.get('venue_context_response'):
        from models.fixture_process import apply_venue_context_response
        grid=apply_venue_context_response(grid,model['venue_context_response'],
            model.get('venue_result_profiles',{}),model.get('recent_profiles',{}),home,away)
    return grid


def summarize(grid,hg=None,ag=None,*,score_selection='outcome_conditioned',chance_context=None):
    from models.fixture_score_calibration import (
        SCORE_SELECTION, CHANCE_SELECTION, FORM_SELECTION, GUARDED_FORM_SELECTION, chance_score,
    )
    if score_selection not in ('outcome_conditioned', 'joint_modal_draw_v1', SCORE_SELECTION,
                               CHANCE_SELECTION, FORM_SELECTION, GUARDED_FORM_SELECTION):
        raise ValueError('Unknown exact-score selection policy')
    probs = hda(grid)
    leader = int(np.argmax(probs))
    scores = [(float(grid[h,a]),h,a) for h in range(grid.shape[0]) for a in range(grid.shape[1])]
    conditional = sorted((v,h,a) for v,h,a in scores if (0 if h>a else 2 if h<a else 1)==leader)[::-1]
    best = conditional[0]
    # [KEYWORD: SCORE_MODE_BEFORE_RESULT_FAMILY] A draw can be the most likely
    # individual score while the sum of all home/away wins is larger. Do not
    # discard that score merely to mirror the H/D/A favourite. This decoder
    # changes no grid probabilities, xG, clean sheets or player-point inputs.
    # Default preserves historical replay/calibration and existing callers.
    modal=max(scores)
    if score_selection=='joint_modal_draw_v1' and modal[1]==modal[2] and modal[0]>best[0]:
        conditional=sorted((v,h,a) for v,h,a in scores if h==a)[::-1]
        best=conditional[0]
    if score_selection in (SCORE_SELECTION, CHANCE_SELECTION):
        h = round(sum(h * v for v,h,a in scores))
        a = round(sum(a * v for v,h,a in scores))
        if h == a or (0 if h > a else 2) == leader:
            if score_selection == CHANCE_SELECTION:
                h, a = chance_score(grid, (h, a), chance_context)
            best = (float(grid[h, a]), h, a)
            bucket = 0 if h > a else 2 if h < a else 1
            conditional = [best] + sorted(
                (cell for cell in scores if cell[1:] != (h, a)
                 and (0 if cell[1] > cell[2] else 2 if cell[1] < cell[2] else 1) == bucket),
                reverse=True,
            )
    if score_selection in (FORM_SELECTION, GUARDED_FORM_SELECTION):
        h, a = chance_score(grid, best[1:], chance_context,
                            protect_three_goal_pick=score_selection == GUARDED_FORM_SELECTION)
        best = (float(grid[h, a]), h, a)
        conditional = [best] + [cell for cell in conditional if cell[1:] != (h, a)]
    result = {'probs':probs.tolist(),'score':[best[1],best[2]],'score_probability':best[0],
              'home_xg':float(sum(h*v for v,h,a in scores)),'away_xg':float(sum(a*v for v,h,a in scores)),
              'home_cs':float(grid[:,0].sum()),'away_cs':float(grid[0,:].sum()),
              'home_gc_penalty':float(sum((a//2)*v for v,h,a in scores)),
              'away_gc_penalty':float(sum((h//2)*v for v,h,a in scores)),
              'top_scores':[{'score':f'{h}-{a}','probability':v} for v,h,a in conditional[:5]]}
    if hg is not None and ag is not None:
        actual = 0 if hg>ag else 2 if hg<ag else 1
        result['brier'] = float(sum((probs[i]-(i==actual))**2 for i in range(3)))
        result['log_loss'] = -math.log(max(1e-15,probs[actual]))
        result['score_log_loss'] = -math.log(max(1e-15,float(grid[hg,ag])))
        result['correct'] = int(leader==actual); result['exact'] = int((best[1],best[2])==(hg,ag))
        result['goal_mae'] = (abs(result['home_xg']-hg)+abs(result['away_xg']-ag))/2
        result['cs_brier'] = ((result['home_cs']-(ag==0))**2+(result['away_cs']-(hg==0))**2)/2
        total_over = float(sum(v for v,h,a in scores if h+a>=3))
        result['over25_brier'] = (total_over-(hg+ag>=3))**2
    return result
