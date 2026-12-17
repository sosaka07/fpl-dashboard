"""Transfer previews and owned-squad repair; never writes predictions or history."""
from itertools import combinations, product
from utils.shared_team_optimizer import compute_model_optimal_target, player_selection_evidence, player_gw_xp

CURRENT_GW_PROTECTION_TOLERANCE = 0.50


def owned_transfer_evidence(player, pool, gws):
    # [KEYWORD: SHARED_PLAYER_EVIDENCE] Ownership changes transfer costs and
    # retention, not the assessment of the player's minutes, form or fixtures.
    return player_selection_evidence(player, pool, gws)


def owned_repair_package(squad, pool, gws, bank_m, capacity, score_fn, legal_fn, cost_fn):
    """Find one/two legal repairs, including a funding move checked as one package.

    This is an owned-squad alternative to the fresh Team target, not a rebuild.
    The caller retains FT/hit accounting and makes the cost visible.
    """
    if not gws or capacity not in (1, 2):
        return None
    evidence = {str(p['id']):owned_transfer_evidence(p, pool, gws) for p in squad}
    weak = [p for p in squad if evidence[str(p['id'])]['repair_priority']]
    if not weak:
        return None
    owned_ids = {str(p['id']) for p in squad}
    incoming = {}
    for pos in {int(p['element_type']) for p in weak}:
        eligible = [p for p in pool if int(p['element_type']) == pos and str(p['id']) not in owned_ids
                    and owned_transfer_evidence(p, pool, gws)['incoming_good']]
        incoming[pos] = sorted(eligible, key=lambda p:(player_gw_xp(p,gws[0]),
                               sum(player_gw_xp(p,g) for g in gws), str(p['id'])), reverse=True)[:8]
    before = [score_fn(squad, g) for g in gws]
    best = None
    for outgoing in combinations(weak, capacity):
        for bought in product(*(incoming[int(p['element_type'])] for p in outgoing)):
            if len({str(p['id']) for p in bought}) != capacity:
                continue
            moves = list(zip(outgoing,bought))
            # [KEYWORD: FUNDING_PAIR_BEFORE_AFFORDABILITY] Sell the funding
            # downgrade first; neither leg must be affordable in the reverse order.
            moves.sort(key=lambda pair:cost_fn(pair[0])-cost_fn(pair[1]), reverse=True)
            trial = list(squad); bank = float(bank_m); valid = True
            for out, inc in moves:
                if not legal_fn(trial,out,inc,bank):
                    valid = False; break
                bank += cost_fn(out)-cost_fn(inc)
                trial = [inc if str(p['id']) == str(out['id']) else p for p in trial]
            if not valid:
                continue
            after = [score_fn(trial,g) for g in gws]
            immediate = after[0]-before[0]
            horizon = sum(after)-sum(before)
            minimum_gain = (
                CURRENT_GW_PROTECTION_TOLERANCE
                if any(evidence[str(p['id'])]['fixture_hold'] for p in outgoing)
                else 0.25
            )
            if immediate <= minimum_gain + 1e-9 or horizon <= 0:
                continue
            # Points remain honest: this is decision utility, never forecast xP.
            key = (immediate + .30*horizon, immediate, bank,
                   tuple(str(p['id']) for p in bought))
            if best is None or key > best[0]:
                best = (key, {'moves':moves, 'squad':trial, 'bank':round(bank,4),
                             'current_gain':immediate, 'horizon_gain':horizon,
                             'evidence':evidence})
    return best[1] if best else None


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
