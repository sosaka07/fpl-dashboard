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
