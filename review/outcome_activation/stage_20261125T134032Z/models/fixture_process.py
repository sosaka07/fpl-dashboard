"""Opponent-adjusted process-surprise FDR candidate, independent of UI/HTTP."""
import math
from collections import Counter
from dynamic_fdr import normalize_team_name
from models.fixture_strength import fit_strength,predict_rates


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
