"""Bounded, shrunk final probability calibration; grid-coherent and optional."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def fit_head_calibration(probabilities, outcomes):
    p=np.asarray(probabilities,dtype=float);y=np.asarray(outcomes,dtype=int)
    if len(p)<30 or p.shape!=(len(y),3):
        raise ValueError('At least 30 matched three-way forecasts required')
    p=p/p.sum(axis=1,keepdims=True);logp=np.log(np.maximum(p,1e-12))
    # [KEYWORD: SHRUNK_FINAL_OUTCOME_CALIBRATION] Three population parameters,
    # fixed penalty/bounds, no club-specific overrides or target result fitting.
    # Shared temperature plus centered H/D/A intercepts; identity is the prior.
    def objective(x):
        biases=np.array([x[1],x[2],-x[1]-x[2]])
        logits=x[0]*logp+biases
        logits-=logits.max(axis=1,keepdims=True)
        q=np.exp(logits);q/=q.sum(axis=1,keepdims=True)
        loss=-np.log(np.maximum(q[np.arange(len(y)),y],1e-12)).sum()
        return loss+10*((x[0]-1)**2+np.dot(biases,biases))
    fit=minimize(objective,np.array([1.,0.,0.]),method='L-BFGS-B',
                 bounds=[(.7,1.3),(-.2,.2),(-.2,.2)])
    if not fit.success:raise ValueError('Outcome calibration fit failed: '+fit.message)
    return {'inverse_temperature':float(fit.x[0]),
            'biases':[float(fit.x[1]),float(fit.x[2]),float(-fit.x[1]-fit.x[2])],
            'sample_count':len(y),'penalty':10.,'version':'shrunk_joint_head_calibration_v1'}


def calibrate_probabilities(probabilities, calibration):
    p=np.asarray(probabilities,dtype=float)
    logits=float(calibration['inverse_temperature'])*np.log(np.maximum(p,1e-12))+np.array(calibration['biases'])
    logits-=logits.max(axis=-1,keepdims=True)
    q=np.exp(logits);return q/q.sum(axis=-1,keepdims=True)


def calibrate_grid(grid,calibration):
    from models.fixture_strength import hda
    raw=hda(grid);target=calibrate_probabilities(raw,calibration)
    result=np.array(grid,copy=True)
    for h in range(len(result)):
        for a in range(len(result)):
            kind=0 if h>a else 2 if h<a else 1
            result[h,a]*=target[kind]/raw[kind]
    return result/result.sum()


def _score_error_features(size):
    h,a=np.indices((size,size))
    return np.stack((h==0,a==0,h+a>=4,abs(h-a)>=2),axis=-1).astype(float)


def fit_score_error_response(records):
    # [KEYWORD: LEARN_SCORE_ERROR_TYPES] Calibrate clean sheets, high totals
    # and larger margins against earlier out-of-sample score grids. Fit only
    # score probabilities conditional on the actual H/D/A region, preserving
    # the separate outcome model. Four shared parameters, shrunk toward zero.
    if len(records)<60:return None
    grids=np.array([r['grids']['score_shape_half_near_tie'] for r in records]);size=grids.shape[1]
    f=_score_error_features(size).reshape(-1,4);h,a=np.indices((size,size));kind=np.where(h>a,0,np.where(h<a,2,1)).ravel()
    actual=np.array([r['hg']*size+r['ag'] for r in records])
    outcomes=np.array([0 if r['hg']>r['ag'] else 2 if r['hg']<r['ag'] else 1 for r in records])
    logp=np.log(np.maximum(grids.reshape(len(records),-1),1e-15));mask=kind[None,:]==outcomes[:,None]
    weights=np.exp2(-(max(r['round'] for r in records)-np.array([r['round'] for r in records]))/26.)
    def objective(b):
        z=logp+(f@b)[None,:];conditional=np.where(mask,z,-np.inf);normalizer=logsumexp(conditional,axis=1)
        loss=np.sum(weights*(normalizer-z[np.arange(len(records)),actual]))+6*np.dot(b,b)
        p=np.exp(conditional-normalizer[:,None]);grad=((p@f)-f[actual]).T@weights+12*b
        return float(loss),grad
    fit=minimize(objective,np.zeros(4),jac=True,method='L-BFGS-B',bounds=[(-.25,.25)]*4)
    if not fit.success:raise ValueError('Score error calibration failed: '+fit.message)
    return {'version':'conditional_score_errors_v1','coefficients':fit.x.tolist(),
            'sample_count':len(records),'training_through_round':max(r['round'] for r in records)}


def apply_score_error_response(grid,response):
    base=np.asarray(grid,dtype=float);features=_score_error_features(base.shape[0])
    coeff=np.asarray(response['coefficients'],dtype=float)
    if coeff.shape!=(4,) or not np.isfinite(coeff).all() or (abs(coeff)>.2500001).any():
        raise ValueError('Invalid score-error response coefficients')
    result=base*np.exp(features@coeff);h,a=np.indices(base.shape)
    for mask in (h>a,h==a,h<a):result[mask]*=base[mask].sum()/result[mask].sum()
    return result
