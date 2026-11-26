"""Prospective venue/chance challenger; never controls published predictions."""
import json
import math
from pathlib import Path
from models.fixture_strength import load_matches, forecast, summarize
from models.fixture_chances import fit_chance_strength
from models.fixture_venue import fit_joint_venue, joint_venue_rates


def prepare_shadow(baseline, target_gw, root=Path('.')):
    # [KEYWORD: VENUE_PROSPECTIVE_SHADOW] Fixed research recipe, not the winner
    # of repeatedly inspecting this week's results. Both arms are issued before
    # results, on the same prior data and market/availability inputs.
    try:
        actual=json.loads((Path(root)/'fpl_actual_history_26_27.json').read_text(encoding='utf8'))
        matches=load_matches(root,before_gw=int(target_gw))
        if any(r['season']==1 and r['gw']>=int(target_gw) for r in matches):
            raise ValueError('Target results cannot enter the shadow fit')
        chance,targets=fit_chance_strength(matches,actual,baseline,.5)
        candidate=fit_joint_venue(targets,chance,108.)
        return candidate,None
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        # Research diagnostics must not take the already validated production
        # forecast down. Record the failure explicitly; do not silently promote.
        return None,f'{type(exc).__name__}: {exc}'


def shadow_forecast(model, home, away, market_rates, market_probs, rw, ow, modifiers):
    lh,la=joint_venue_rates(model,home,away)
    proxy={**model,'baseline':math.log(la),'home_advantage':math.log(lh/la),'attack':{},'defence':{}}
    grid=forecast(proxy,home,away,market_rates,market_probs,rw,ow,rate_modifiers=modifiers)
    return {'version':'chance_venue_shadow_v1','status':'research_only; not used for player or fixture predictions',
            'training_through_gw':model['current_training_through_gw'],
            'training_matches':model['training_matches'],
            'chance_training_matches':model['chance_training_matches'],
            'chance_weight':.5,'venue_ridge':108.,
            **summarize(grid),'joint_score_grid':grid.tolist()}
