"""Opponent-adjusted process-surprise FDR candidate, independent of UI/HTTP."""
import math
from collections import Counter
from dynamic_fdr import normalize_team_name
from models.fixture_strength import fit_strength,predict_rates
import numpy as np
from scipy.optimize import minimize


VERSION='causal_process_surprise_fdr_v1'


def process_observations(matches, actual_history, recipe):
    # [KEYWORD: OUT_OF_SAMPLE_PROCESS_FDR] Compare chances with the football
    # forecast issued by a model fitted strictly BEFORE that GW. This learns
    # opponent-adjusted surprises, rather than raw wins or in-sample residuals.
    output=[]
    current=[r for r in matches if r['season']==1]
    counts=Counter((r['gw'],r[s]) for r in current for s in ('home','away'))
    for gw in sorted({r['gw'] for r in current}):
        prior=[r for r in matches if r['season']==0 or r['gw']<gw]
        model=fit_strength(prior,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        bucket=actual_history.get(str(gw),{})
        for r in (r for r in current if r['gw']==gw):
            if any(counts[(gw,r[s])]!=1 for s in ('home','away')):
                continue
            values=[]
            for s in ('home','away'):
                players=[p for p in bucket.values() if normalize_team_name(p.get('team_name'))==r[s]
                         and float(p.get('minutes',0) or 0)>0]
                try:
                    xg=[float(p['expected_goals']) for p in players]
                    valid=(sum(float(p['minutes']) for p in players)>=850
                           and all(math.isfinite(v) and v>=0 for v in xg))
                except (KeyError,ValueError,TypeError):valid=False
                values.append(sum(xg) if valid else None)
            if any(v is None for v in values):
                continue
            expected=predict_rates(model,r['home'],r['away'])
            output.append({'gw':gw,'home':r['home'],'away':r['away'],
                           'home_xg':values[0],'away_xg':values[1],
                           'home_expected':expected[0],'away_expected':expected[1]})
    return output


def residual_factor(observations, team, target_gw, role, home=None):
    team=normalize_team_name(team)
    observed=expected=effective=0.
    for r in observations:
        if r['gw']>=int(target_gw) or team not in (r['home'],r['away']):continue
        is_home=r['home']==team
        if home is not None and home!=is_home:continue
        own='home' if is_home else 'away';opp='away' if is_home else 'home'
        side=own if role=='attack' else opp
        weight=.9**max(0,int(target_gw)-1-r['gw'])
        observed+=weight*r[side+'_xg'];expected+=weight*r[side+'_expected'];effective+=weight
    # Fixed eight-match league prior, strong shrinkage, explicit +/-15% bound.
    prior=8*1.4
    ratio=(prior+observed)/(prior+expected)
    return max(.85,min(1.15,ratio)),effective


def process_rate_factors(observations, home, away, target_gw):
    def factor(team,role,venue):
        global_factor,n=residual_factor(observations,team,target_gw,role)
        venue_factor,vn=residual_factor(observations,team,target_gw,role,venue)
        # [KEYWORD: SHRUNK_VENUE_PROCESS_CONTEXT] A venue contrast only gets
        # 25% authority after three effective observations. No named-team boosts.
        share=.25 if vn>=3 else 0.
        return math.exp((1-share)*math.log(global_factor)+share*math.log(venue_factor)),n
    ha,hn=factor(home,'attack',True);ad,an=factor(away,'concede',False)
    aa,_=factor(away,'attack',False);hd,_=factor(home,'concede',True)
    # Geometric mean avoids applying the same match-level surprise twice.
    return (math.sqrt(ha*ad),math.sqrt(aa*hd)),{'home_effective_matches':hn,'away_effective_matches':an}


def recent_profiles(observations,target_round):
    # [KEYWORD: RELIABLE_RECENT_FORM] Opponent-adjusted attack/concession
    # surprises, including separate venues, shrink to an eight-match prior.
    # Target/future rounds are filtered here as well as by the replay caller.
    prior=[r for r in observations if r['round']<int(target_round)]
    teams={r[s] for r in prior for s in ('home','away')};profiles={}
    for team in teams:
        values={}
        for role in ('attack','concede'):
            for venue in (None,True,False):
                observed=expected=effective=0.
                for r in prior:
                    if team not in (r['home'],r['away']):continue
                    home=r['home']==team
                    if venue is not None and venue!=home:continue
                    side=(0 if home else 1) if role=='attack' else (1 if home else 0)
                    weight=.85**(int(target_round)-1-r['round'])
                    observed+=weight*r['process'][side];expected+=weight*r['rates'][side];effective+=weight
                logratio=math.log((8*1.375+observed)/(8*1.375+expected))
                values[role+('_all' if venue is None else '_home' if venue else '_away')]=[
                    max(-.3,min(.3,logratio)),effective]
        profiles[team]=values
    return profiles


def recent_feature_pair(profiles,home,away):
    def features(own,opp,venue):
        own=profiles.get(normalize_team_name(own),{});opp=profiles.get(normalize_team_name(opp),{})
        attack=own.get('attack_all',[0.,0.])[0];concede=opp.get('concede_all',[0.,0.])[0]
        av,n=own.get('attack_'+('home' if venue else 'away'),[attack,0.])
        dv,m=opp.get('concede_'+('away' if venue else 'home'),[concede,0.])
        return [attack,concede,(av-attack)*n/(n+8) if n>=3 else 0.,
                (dv-concede)*m/(m+8) if m>=3 else 0.]
    return [features(home,away,True),features(away,home,False)]


def fit_recent_response(records):
    # [KEYWORD: LEARN_FORM_RELIABILITY] Learn how much recent surprises
    # predicted subsequent goals instead of hard-coding a stronger form boost.
    # Nonnegative shrunk coefficients can return zero when form adds no signal.
    if len(records)<60:return None
    x=np.array([f for r in records for f in r['recent_features']]);y=np.array([g for r in records for g in (r['hg'],r['ag'])])
    rates=np.array([v for r in records for v in r['rates']])
    weights=np.repeat(np.exp2(-(max(r['round'] for r in records)-np.array([r['round'] for r in records]))/26.),2)
    def objective(b):
        lograte=np.log(rates)+x@b;pred=np.exp(lograte);residual=weights*(pred-y)
        return float(np.sum(weights*(pred-y*lograte))+10*np.dot(b,b)),x.T@residual+20*b
    fit=minimize(objective,np.zeros(4),jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*4)
    if not fit.success:raise ValueError('Recent-form response fit failed: '+fit.message)
    return {'version':'learned_recent_process_v1','coefficients':fit.x.tolist(),
            'sample_count':len(records),'training_through_round':max(r['round'] for r in records),
            'max_rate_shift':.10}


def recent_rate_factors(response,profiles,home,away):
    features=np.array(recent_feature_pair(profiles,home,away));coeff=np.array(response['coefficients'])
    if coeff.shape!=(4,) or not np.isfinite(coeff).all() or (coeff<0).any() or (coeff>1.0000001).any():
        raise ValueError('Invalid recent-form response coefficients')
    return np.clip(np.exp(features@coeff),.9,1.1)


# [KEYWORD: VENUE_RESULT_CONTEXT] Learn reliability of recent results relative
# to the forecast faced, not raw wins against unequal opponents. Venue samples
# shrink to overall form; overall form shrinks to zero (no extra information).
# The separate xG process profile supplies chance quality without adding xA to
# xG or feeding fixture-adjusted player forecasts back into the fixture model.
def venue_result_profiles(records,target_round):
    prior=[r for r in records if int(r['round'])<int(target_round)]
    teams={normalize_team_name(r[s]) for r in prior for s in ('home','away')}
    result={}
    for team in teams:
        values={}
        for venue in (None,True,False):
            points=draws=count=0.
            for r in prior:
                home=normalize_team_name(r['home'])==team
                if not home and normalize_team_name(r['away'])!=team:continue
                if venue is not None and venue!=home:continue
                stats=r.get('candidates',{}).get('established',r.get('base',{}))
                probs=stats.get('probs')
                if probs is None:continue
                own,opp=(r['hg'],r['ag']) if home else (r['ag'],r['hg'])
                expected=3*float(probs[0 if home else 2])+float(probs[1])
                actual=3. if own>opp else 1. if own==opp else 0.
                weight=.85**(int(target_round)-1-int(r['round']))
                points+=weight*(actual-expected)/3.
                draws+=weight*(float(own==opp)-float(probs[1]));count+=weight
            values['all' if venue is None else 'home' if venue else 'away']=[
                points/(4.+count),draws/(4.+count),count]
        result[team]=values
    return result


def venue_context_features(result_profiles,chance_profiles,home,away):
    def profile(team,venue):
        p=result_profiles.get(normalize_team_name(team),{})
        overall=p.get('all',[0.,0.,0.]);local=p.get(venue,[0.,0.,0.])
        authority=local[2]/(local[2]+4.)
        return overall,[authority*(local[i]-overall[i]) for i in (0,1)]
    h,hv=profile(home,'home');a,av=profile(away,'away')
    chance=recent_feature_pair(chance_profiles,home,away)
    chance_margin=sum(chance[0])-sum(chance[1])
    # Home/away effects are antisymmetric; draw context is symmetric.
    return [h[0]-a[0],hv[0]-av[0],chance_margin,h[1]+a[1],hv[1]+av[1]]


def fit_venue_context_response(records):
    from scipy.special import logsumexp
    if len(records)<60:return None
    x=np.asarray([r['venue_context_features'] for r in records],dtype=float)
    p=np.asarray([r['candidates']['established']['probs'] for r in records],dtype=float)
    y=np.asarray([0 if r['hg']>r['ag'] else 2 if r['hg']<r['ag'] else 1 for r in records])
    weights=np.exp2(-(max(r['round'] for r in records)-np.array([r['round'] for r in records]))/26.)
    design=np.zeros((len(records),3,5));design[:,0,:3]=x[:,:3]
    design[:,2,:3]=-x[:,:3];design[:,1,3:]=x[:,3:]
    offset=np.log(np.maximum(p,1e-12))
    def objective(b):
        logits=offset+design@b;normalizer=logsumexp(logits,axis=1)
        q=np.exp(logits-normalizer[:,None]);residual=q-np.eye(3)[y]
        loss=np.sum(weights*(normalizer-logits[np.arange(len(y)),y]))+12*np.dot(b,b)
        gradient=np.einsum('nk,nkj,n->j',residual,design,weights)+24*b
        return float(loss),gradient
    fitted=minimize(objective,np.zeros(5),jac=True,method='L-BFGS-B',bounds=[(0.,2.)]*5)
    if not fitted.success:raise ValueError('Venue/result context fit failed: '+fitted.message)
    return dict(version='opponent_adjusted_venue_context_v1',coefficients=fitted.x.tolist(),
                sample_count=len(records),training_through_round=max(r['round'] for r in records),
                max_probability_shift=.05)


def apply_venue_context_response(grid,response,result_profiles,chance_profiles,home,away):
    from models.fixture_strength import hda
    coeff=np.asarray(response['coefficients'],dtype=float)
    if coeff.shape!=(5,) or not np.isfinite(coeff).all() or (coeff<0).any() or (coeff>2).any():
        raise ValueError('Invalid venue/result context coefficients')
    x=np.asarray(venue_context_features(result_profiles,chance_profiles,home,away))
    margin=float(x[:3]@coeff[:3]);draw=float(x[3:]@coeff[3:])
    raw=hda(grid);z=np.log(np.maximum(raw,1e-15))+np.array([margin,draw,-margin])
    target=np.exp(z-z.max());target/=target.sum()
    # [KEYWORD: BOUNDED_COHERENT_CONTEXT] Interpolate whole H/D/A masses until
    # no probability moves by more than five points, then rescale score cells.
    delta=target-raw;maximum=float(np.max(np.abs(delta)))
    if maximum>.05:target=raw+delta*(.05/maximum)
    result=np.array(grid,copy=True);h,a=np.indices(result.shape)
    for mask,old,new in zip((h>a,h==a,h<a),raw,target):result[mask]*=new/old
    return result/result.sum()
