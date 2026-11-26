"""Unlimited-transfer previews; no ownership, prediction or history writes."""
from utils.shared_team_optimizer import compute_model_optimal_target


def build_chip_transfer_plan(current_squad, target_gws, mode, budget_m):
    # [KEYWORD: UNLIMITED_CHIP_TARGET] Same solver and purchase budget as Team.
    # Free Hit is temporary; Wildcard buys one permanent squad at the start GW.
    if mode not in ('Free Hit', 'Wildcard'):
        raise ValueError('Choose Free Hit or Wildcard.')
    ids = [str(p['id']) for p in current_squad]
    if len(ids) != 15 or len(set(ids)) != 15:
        raise ValueError('Select your complete 15-player squad first.')
    if any(sum(int(p['element_type']) == pos for p in current_squad) != count
           for pos, count in ((1, 2), (2, 5), (3, 5), (4, 3))):
        raise ValueError('Select 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards.')
    gws = sorted(set(int(gw) for gw in target_gws))
    if not gws:
        raise ValueError('Select a Gameweek horizon.')
    budget = int(round(float(budget_m) * 10))
    if budget <= 0:
        raise ValueError('Enter a positive total budget.')
    end = gws[0] if mode == 'Free Hit' else gws[-1]
    target, error = compute_model_optimal_target(gws[0], end, budget=budget)
    if error or not target:
        raise ValueError(error or 'Could not generate a chip squad.')
    result = target['result']
    new_ids = {str(p['id']) for p in result['squad']}
    old_ids = set(ids)
    outgoing = [p for p in current_squad if str(p['id']) not in new_ids]
    incoming = [p for p in result['squad'] if str(p['id']) not in old_ids]
    changes = []
    for position in (1, 2, 3, 4):
        sold = sorted((p for p in outgoing if int(p['element_type']) == position), key=lambda p: str(p['id']))
        bought = sorted((p for p in incoming if int(p['element_type']) == position), key=lambda p: str(p['id']))
        if len(sold) != len(bought):
            raise ValueError('Current squad must contain 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards.')
        changes.extend(zip(sold, bought))
    return {'mode': mode, 'result': result, 'gws': target['gws'],
            'changes': changes, 'budget_m': budget / 10,
            'remaining_m': round(budget / 10 - result['squad_cost'], 1)}
