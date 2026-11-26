"""Bounded, shrunk final probability calibration; grid-coherent and optional."""
import numpy as np
from scipy.optimize import minimize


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
