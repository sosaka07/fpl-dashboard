"""Research chance-aware strengths; no HTTP or production mutation."""
from collections import Counter
import math
from dynamic_fdr import normalize_team_name
from models.fixture_strength import fit_strength


def chance_targets(matches, actual_history, weight=.5, *, mark_coverage=False):
    # [KEYWORD: CHANCES_BEFORE_FINISHING] A fixed 50/50 goal/xG target reduces
    # single-match conversion noise. Old-season goals remain the prior. Never
    # reuse an event-total xG value for two fixtures in a double Gameweek.
    if not 0<=weight<=1:
        raise ValueError('Chance weight must be between zero and one')
    counts=Counter((r['gw'],r[side]) for r in matches if r['season']==1 for side in ('home','away'))
    output=[];coverage=0
    for row in matches:
        copy=dict(row)
        if mark_coverage:
            copy['has_xg'] = False
        if row['season']==1 and all(counts[(row['gw'],row[side])]==1 for side in ('home','away')):
            observed=[]
            bucket=actual_history.get(str(row['gw']),{})
            for side in ('home','away'):
                players=[p for p in bucket.values() if normalize_team_name(p.get('team_name'))==row[side]
                         and float(p.get('minutes',0) or 0)>0]
                try:
                    values=[float(p['expected_goals']) for p in players]
                    valid=(players and sum(float(p.get('minutes',0)) for p in players)>=850
                           and all(math.isfinite(v) and v>=0 for v in values))
                except (KeyError,TypeError,ValueError):
                    valid=False
                observed.append(sum(values) if valid else None)
            if all(v is not None for v in observed):
                for key,xg in zip(('hg','ag'),observed):
                    copy[key]=(1-weight)*row[key]+weight*xg
                coverage+=1
                if mark_coverage:
                    copy['has_xg'] = True
        output.append(copy)
    return output,coverage


def fit_chance_strength(matches, actual_history, baseline, weight=.5):
    targets,coverage=chance_targets(matches,actual_history,weight)
    # Dixon-Coles rho is still fitted on real integer goals by the baseline;
    # fractional xG targets must never be used as observed 0-0/1-0 score cells.
    model=fit_strength(targets,baseline['half_life'],baseline['ridge'],False)
    model.update(rho=baseline['rho'],chance_weight=weight,chance_training_matches=coverage)
    if baseline.get('outcome_tiebreaker'):
        model['outcome_tiebreaker']=baseline['outcome_tiebreaker']
    return model,targets
