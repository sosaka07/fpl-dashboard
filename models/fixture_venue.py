"""Offline candidate: opponent-adjusted, shrunk team/venue goal effects.

Not a production switch. Promotion requires independent walk-forward evidence.
"""
import math
from datetime import datetime
import numpy as np
from scipy.optimize import minimize
from models.fixture_strength import predict_rates
from dynamic_fdr import normalize_team_name


def fit_venue_effects(model, matches, ridge=60.0):
    # [KEYWORD: VENUE_ATTACK_DEFENCE_CANDIDATE] Separate home/away attack and
    # concession effects relative to the existing opponent-adjusted baseline.
    # Fixed strong ridge and bounds stop five venue results becoming certainty.
    teams = sorted({r[k] for r in matches for k in ('home', 'away')})
    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    if not n:
        return {}
    h = np.array([index[r['home']] for r in matches])
    a = np.array([index[r['away']] for r in matches])
    base = np.array([predict_rates(model, r['home'], r['away']) for r in matches])
    goals = np.array([[r['hg'], r['ag']] for r in matches])
    def objective(x):
        offsets = np.column_stack((x[h] + x[3*n+a], x[n+a] + x[2*n+h]))
        rates = base * np.exp(offsets)
        residual = rates - goals
        value = np.sum(rates - goals * (np.log(base) + offsets)) + .5*ridge*np.dot(x, x)
        grad = ridge*x.copy()
        for ix, values in ((h, residual[:, 0]), (3*n+a, residual[:, 0]),
                           (n+a, residual[:, 1]), (2*n+h, residual[:, 1])):
            np.add.at(grad, ix, values)
        return value, grad
    fit = minimize(objective, np.zeros(4*n), jac=True, method='L-BFGS-B',
                   bounds=[(-.15, .15)]*(4*n), options={'ftol': 1e-11})
    if not fit.success:
        raise ValueError('Venue candidate fit failed: '+fit.message)
    return {t: dict(zip(('attack_home', 'attack_away', 'concede_home', 'concede_away'),
                        [float(fit.x[j*n+i]) for j in range(4)])) for t, i in index.items()}


def venue_model(model, effects):
    return {**model, 'venue_effects_candidate': effects}


def adjusted_rates(model, home, away):
    # Called explicitly by the experiment; the production forecast is untouched.
    base = predict_rates(model, home, away)
    effects = model.get('venue_effects_candidate', {})
    h, a = effects.get(normalize_team_name(home), {}), effects.get(normalize_team_name(away), {})
    offsets = (h.get('attack_home', 0)+a.get('concede_away', 0),
               a.get('attack_away', 0)+h.get('concede_home', 0))
    return tuple(min(5.5, max(.15, v*math.exp(max(-.30, min(.30, x)))))
                 for v, x in zip(base, offsets))


def fit_joint_venue(matches, baseline, venue_ridge=36.0):
    # [KEYWORD: JOINT_CENTRED_VENUE_FIT] Home gets +u, away gets -u for the
    # same team. Jointly refit global strength so venue effects cannot just
    # become another unconstrained global attack/defence adjustment. Identical
    # date decay and global ridge to the baseline; no target results allowed.
    teams = sorted({r[k] for r in matches for k in ('home','away')})
    n = len(teams); index = {t:i for i,t in enumerate(teams)}
    h = np.array([index[r['home']] for r in matches])
    a = np.array([index[r['away']] for r in matches])
    hg = np.array([r['hg'] for r in matches]); ag = np.array([r['ag'] for r in matches])
    dates = np.array([datetime.fromisoformat(r['date'].replace('Z','+00:00')).timestamp()/86400 for r in matches])
    weights = np.exp2(-(dates.max()-dates)/float(baseline['half_life']))
    # [KEYWORD: VENUE_PRESERVES_SEASON_WEIGHTS] Joint venue refitting must
    # retain the baseline's season authority. Otherwise a chance/form model
    # fitted with extra current-season evidence silently reverts to 1x here.
    current_weight=float(baseline.get('current_season_weight',1.))
    if not math.isfinite(current_weight) or not 1<=current_weight<=3:
        raise ValueError('Current-season weight must be between 1 and 3')
    weights *= np.array([current_weight if r['season']==1 else 1. for r in matches])
    ridge = float(baseline['ridge'])
    def objective(x):
        attack, defence, va, vd = (x[2+j*n:2+(j+1)*n] for j in range(4))
        lh = x[0]+x[1]+attack[h]+defence[a]+va[h]-vd[a]
        la = x[0]+attack[a]+defence[h]-va[a]+vd[h]
        mh,ma = np.exp(lh),np.exp(la)
        rh,ra = weights*(mh-hg),weights*(ma-ag)
        penalties = np.r_[np.full(2*n,ridge),np.full(2*n,float(venue_ridge))]
        value = np.sum(weights*(mh-hg*lh+ma-ag*la))+.5*np.dot(penalties,x[2:]**2)
        grad = np.zeros_like(x); grad[0]=np.sum(rh+ra);grad[1]=np.sum(rh)
        grad[2:] = penalties*x[2:]
        for ix, v in ((2+h,rh),(2+a,ra),(2+n+a,rh),(2+n+h,ra),
                      (2+2*n+h,rh),(2+2*n+a,-ra),(2+3*n+a,-rh),(2+3*n+h,ra)):
            np.add.at(grad,ix,v)
        return value,grad
    initial = np.zeros(2+4*n)
    initial[:2] = baseline['baseline'],baseline['home_advantage']
    for j, key in enumerate(('attack','defence')):
        initial[2+j*n:2+(j+1)*n] = [baseline[key].get(t,0) for t in teams]
    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   bounds=[(-1,1.5),(-.5,.7)]+[(-1.2,1.2)]*(2*n)+[(-.20,.20)]*(2*n),
                   options={'maxiter':350,'ftol':1e-11})
    if not fit.success:
        raise ValueError('Joint venue fit failed: '+fit.message)
    result = {**baseline,'baseline':float(fit.x[0]),'home_advantage':float(fit.x[1]),
              'venue_ridge':float(venue_ridge),'venue_version':'joint_centered_venue_v2'}
    for j,key in enumerate(('attack','defence','venue_attack','venue_concede')):
        result[key] = dict(zip(teams,map(float,fit.x[2+j*n:2+(j+1)*n])))
    return result


def joint_venue_rates(model, home, away):
    home,away = normalize_team_name(home),normalize_team_name(away)
    attack,defence = model['attack'],model['defence']
    va,vd = model.get('venue_attack',{}),model.get('venue_concede',{})
    home_log = model['baseline']+model['home_advantage']+attack.get(home,0)+defence.get(away,0)+va.get(home,0)-vd.get(away,0)
    away_log = model['baseline']+attack.get(away,0)+defence.get(home,0)-va.get(away,0)+vd.get(home,0)
    return tuple(min(5.5,max(.15,math.exp(v))) for v in (home_log,away_log))
