"""Regularized Davidson outcome learner; optional coherent joint-grid blend."""
from datetime import datetime
import math
import numpy as np
from scipy.optimize import minimize
from dynamic_fdr import normalize_team_name


def fit_outcomes(matches,half_life=180,ridge=12):
    # [KEYWORD: DIRECT_OUTCOME_LEARNING] Learn H/D/A directly, rather than
    # expecting a goals-only fit to optimize winner probability too. Shared team
    # abilities and a draw parameter; no club-specific hand-written rules.
    teams=sorted({r[k] for r in matches for k in ('home','away')});n=len(teams)
    if len(matches)<30:raise ValueError('Not enough prior matches for outcome fitting')
    ix={t:i for i,t in enumerate(teams)}
    h=np.array([ix[r['home']] for r in matches]);a=np.array([ix[r['away']] for r in matches])
    y=np.array([0 if r['hg']>r['ag'] else 2 if r['hg']<r['ag'] else 1 for r in matches])
    target=np.eye(3)[y]
    dates=np.array([datetime.fromisoformat(r['date'].replace('Z','+00:00')).timestamp()/86400 for r in matches])
    weights=np.exp2(-(dates.max()-dates)/half_life)
    def objective(x):
        diff=x[0]+x[2+h]-x[2+a]
        logits=np.column_stack((diff/2,np.full(len(matches),x[1]),-diff/2))
        logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
        loss=-np.sum(weights*np.log(np.maximum(p[np.arange(len(y)),y],1e-12)))
        loss+=.5*ridge*np.dot(x[2:],x[2:])+.25*((x[0]-.25)**2+(x[1]+.4)**2)
        residual=(p-target)*weights[:,None]
        gd=(residual[:,0]-residual[:,2])/2
        grad=np.r_[gd.sum()+.5*(x[0]-.25),residual[:,1].sum()+.5*(x[1]+.4),ridge*x[2:]]
        np.add.at(grad,2+h,gd);np.add.at(grad,2+a,-gd)
        return loss,grad
    fit=minimize(objective,np.r_[.25,-.4,np.zeros(n)],jac=True,method='L-BFGS-B',
                 bounds=[(-.5,1.),(-1.5,.5)]+[(-2.,2.)]*n,options={'maxiter':300,'ftol':1e-11})
    if not fit.success:raise ValueError('Outcome model fit failed: '+fit.message)
    return {'home_effect':float(fit.x[0]),'draw_effect':float(fit.x[1]),
            'ability':dict(zip(teams,map(float,fit.x[2:]))),'half_life':half_life,'ridge':ridge,
            'training_matches':len(matches),'training_through_gw':max((r['gw'] for r in matches if r['season']==1),default=0)}


def predict_outcomes(model,home,away):
    d=model['home_effect']+model['ability'].get(normalize_team_name(home),0)-model['ability'].get(normalize_team_name(away),0)
    logits=np.array([d/2,model['draw_effect'],-d/2]);p=np.exp(logits-logits.max())
    return p/p.sum()


def blend_outcome_grid(grid,probabilities,weight=.25):
    from models.fixture_strength import hda
    if not 0<=weight<=1:raise ValueError('Invalid outcome blend weight')
    raw=hda(grid);probabilities=np.asarray(probabilities,dtype=float)
    target=(1-weight)*raw+weight*probabilities/probabilities.sum()
    result=np.array(grid,copy=True)
    for h in range(len(result)):
        for a in range(len(result)):
            kind=0 if h>a else 2 if h<a else 1
            result[h,a]*=target[kind]/raw[kind]
    return result/result.sum()


def apply_tiebreaker(grid,policy,home,away):
    from models.fixture_strength import hda
    # [KEYWORD: BOUNDED_OUTCOME_TIEBREAKER] Experimental secondary evidence
    # only in a predeclared five-percentage-point near tie. Stronger favourites
    # retain the production opinion. Never use realised scores for this choice.
    if float(policy['weight'])!=.25 or float(policy['margin'])!=.05:
        raise ValueError('Outcome tie-breaker settings outside experimental contract')
    probs=hda(grid);ordered=sorted(probs,reverse=True)
    if ordered[0]-ordered[1]>.05:return grid
    independent=predict_outcomes(policy['model'],home,away)
    # Absolute three-percentage-point ceiling, in addition to the near-tie gate.
    # Historical research/current candidate stay below this ceiling; it protects
    # future weeks from a large challenger disagreement changing the whole head.
    gap=float(np.max(np.abs(independent-probs)))
    weight=min(.25,.03/gap) if gap>0 else .25
    return blend_outcome_grid(grid,independent,weight)


def fit_draw_response(records):
    # [KEYWORD: CAUSAL_DRAW_HURDLE] Learn draw probability separately from
    # which side wins. Inputs are earlier out-of-sample forecasts, never a
    # refit on the match being calibrated. Balanced/low-total fixtures and
    # shrunk team draw effects can matter without forcing a quota of draws.
    if len(records)<60:return None
    teams=sorted({r[s] for r in records for s in ('home','away')});ix={t:i for i,t in enumerate(teams)}
    probs=np.array([r['base']['probs'][1] for r in records]);probs=np.clip(probs,1e-8,1-1e-8)
    x=np.array([draw_features(r['base']) for r in records])
    y=np.array([float(r['hg']==r['ag']) for r in records])
    h=np.array([ix[r['home']] for r in records]);a=np.array([ix[r['away']] for r in records])
    weights=np.exp2(-(max(r['round'] for r in records)-np.array([r['round'] for r in records]))/26.)
    offset=np.log(probs/(1-probs));penalty=np.r_[np.full(3,12.),np.full(len(teams),16.)]
    def objective(b):
        z=offset+x@b[:3]+b[3+h]+b[3+a]
        p=1/(1+np.exp(-z));residual=weights*(p-y)
        loss=np.sum(weights*(np.logaddexp(0,z)-y*z))+.5*np.dot(penalty,b*b)
        grad=penalty*b;grad[:3]+=x.T@residual
        np.add.at(grad,3+h,residual);np.add.at(grad,3+a,residual)
        return float(loss),grad
    fit=minimize(objective,np.zeros(3+len(teams)),jac=True,method='L-BFGS-B',
                 bounds=[(-.75,.75)]*3+[(-.35,.35)]*len(teams))
    if not fit.success:raise ValueError('Draw calibration fit failed: '+fit.message)
    return {'version':'causal_draw_hurdle_v1','coefficients':fit.x[:3].tolist(),
            'team_effects':{t:float(fit.x[3+i]) for t,i in ix.items()},
            'sample_count':len(records),'training_through_round':max(r['round'] for r in records),
            'max_probability_shift':.06}


def draw_features(stats):
    home=max(.05,float(stats['home_xg']));away=max(.05,float(stats['away_xg']))
    return np.array([1.,min(2.,abs(math.log(home/away))),math.log((home+away)/2.75)])


def apply_draw_response(grid,response,home,away):
    from models.fixture_strength import summarize,hda
    coeff=np.asarray(response['coefficients'],dtype=float)
    if coeff.shape!=(3,) or not np.isfinite(coeff).all() or (abs(coeff)>.7500001).any():
        raise ValueError('Invalid draw response coefficients')
    stats=summarize(grid);raw=hda(grid);p=float(np.clip(raw[1],1e-8,1-1e-8))
    effects=response['team_effects']
    delta=float(draw_features(stats)@coeff)
    delta+=effects.get(normalize_team_name(home),0.)+effects.get(normalize_team_name(away),0.)
    target=1/(1+math.exp(-(math.log(p/(1-p))+delta)))
    target=float(np.clip(target,max(.01,p-.06),min(.99,p+.06)))
    desired=raw.copy();desired[1]=target;desired[[0,2]]*=((1-target)/(1-p))
    # Keep conditional score shapes and the home/away ratio; only draw mass moves.
    result=np.array(grid,copy=True);h,a=np.indices(result.shape)
    for mask,mass,old in zip((h>a,h==a,h<a),desired,raw):result[mask]*=mass/old
    return result/result.sum()


def dynamic_recipe_family(rate_weight=.5,outcome_weight=.5):
    # [KEYWORD: FIXED_DYNAMIC_CANDIDATES] Finite, bounded alternatives. Never
    # manufacture new rules until a chosen historical hit-rate target is met.
    return {
        'established':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':False},
        'post_market_results':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,
                               'tiebreaker':False,'post_market_results':True},
        'near_tie':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':True},
        'less_outcome_market':{'rate_weight':rate_weight,'outcome_weight':max(0.,outcome_weight-.25),'tiebreaker':False},
        'more_outcome_market':{'rate_weight':rate_weight,'outcome_weight':min(1.,outcome_weight+.25),'tiebreaker':False},
        # [KEYWORD: SOURCE_RELIABILITY_CANDIDATES] Previously the selector could
        # change outcome odds but not their influence on goal rates. Keep two
        # fixed alternatives so source reliability is tested on BOTH channels.
        # No automatic switch: the same earlier-development/later-check gate applies.
        'less_rate_market':{'rate_weight':max(0.,rate_weight-.25),'outcome_weight':outcome_weight,'tiebreaker':False},
        'football_only':{'rate_weight':0.,'outcome_weight':0.,'tiebreaker':False},
        'venue_context':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':False,'venue_context':True},
        'allocation_8':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':False,'allocation_concentration':8.},
        'allocation_20':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':False,'allocation_concentration':20.},
        'score_shape_half':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':False,'conditional_score_share':.5},
        'score_shape_half_near_tie':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':True,'conditional_score_share':.5},
        'draw_score_shape':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':True,'conditional_score_share':.5,'draw_response':True},
        'recent_score_shape':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':True,'conditional_score_share':.5,'recent_response':True},
        'error_score_shape':{'rate_weight':rate_weight,'outcome_weight':outcome_weight,'tiebreaker':True,'conditional_score_share':.5,'score_error_response':True},
    }


def configure_recipe(base,recipe,*,outcome_policy=None,draw_response=None,recent_response=None,profiles=None,score_response=None,
                     venue_response=None,result_profiles=None):
    """One construction path shared by chronological replay and production."""
    optional=('outcome_tiebreaker','allocation_concentration','conditional_score_share',
              'draw_response','recent_response','recent_profiles','ensemble_components','score_error_response',
              'venue_context_response','venue_result_profiles','post_market_results')
    model={k:v for k,v in base.items() if k not in optional}
    model.update(allocation_concentration=recipe.get('allocation_concentration',0.),
                 conditional_score_share=recipe.get('conditional_score_share',0.),
                 rate_weight=recipe['rate_weight'],outcome_weight=recipe['outcome_weight'])
    model['post_market_results'] = bool(recipe.get('post_market_results'))
    if recipe.get('tiebreaker') and outcome_policy:model['outcome_tiebreaker']=outcome_policy
    if recipe.get('draw_response') and draw_response:model['draw_response']=draw_response
    if recipe.get('recent_response') and recent_response:
        model.update(recent_response=recent_response,recent_profiles=profiles or {})
    if recipe.get('score_error_response') and score_response:model['score_error_response']=score_response
    if recipe.get('venue_context') and venue_response:
        model.update(venue_context_response=venue_response,venue_result_profiles=result_profiles or {},
                     recent_profiles=profiles or {})
    return model


def market_evidence_freshness(matches, home, away, updated_at, cutoff):
    """Downweight stale odds only when new completed team results exist.

    Unknown timestamps remain neutral. Wall-clock age alone is not evidence.
    The caller supplies matches known at the forecast cutoff, including the
    three-hour result-completion buffer used by chronological replay.
    """
    from datetime import timedelta, timezone
    def parse(value):
        d = datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d
    try:
        updated, boundary = parse(updated_at), parse(cutoff)
    except (ValueError,TypeError):
        return 1.
    if updated >= boundary:
        return 1.
    teams = {normalize_team_name(home),normalize_team_name(away)}
    counts = {t:0 for t in teams}
    for row in matches:
        try:
            finished = parse(row['date'])+timedelta(hours=3)
        except (KeyError,ValueError,TypeError):
            continue
        if updated < finished < boundary:
            for team in teams.intersection((row['home'],row['away'])):
                counts[team] += 1
    # One new game halves the market's authority; a fixed floor prevents a
    # short run of goals from replacing independent market information entirely.
    return max(.25, .5 ** max(counts.values(),default=0))
