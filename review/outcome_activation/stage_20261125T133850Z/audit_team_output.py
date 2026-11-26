"""Fail pipeline safely if the generated model squad violates FPL fundamentals.

Does not alter ranking, xP, captaincy, or pre-deadline History.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'fpl_optimal_team.json'


def validate(team):
    target_gw = int(team.get('source_gameweek') or 9)
    starters = team.get('starting_xi') or []
    bench = team.get('bench') or []
    assert len(starters) == 11, f'Expected 11 starters; got {len(starters)}'
    assert len(bench) == 4, f'Expected 4 substitutes; got {len(bench)}'
    players = starters + bench
    ids = [int(p['id']) for p in players]
    assert len(set(ids)) == 15, 'Repeated player in starting XI / bench'
    positions = Counter(int(p['element_type']) for p in starters)
    assert positions[1] == 1, f'XI goalkeeper count: {positions[1]}'
    assert 3 <= positions[2] <= 5, f'Illegal XI defenders: {positions[2]}'
    assert 2 <= positions[3] <= 5, f'Illegal XI midfielders: {positions[3]}'
    assert 1 <= positions[4] <= 3, f'Illegal XI forwards: {positions[4]}'
    squad_pos = Counter(int(p['element_type']) for p in players)
    assert squad_pos == {1: 2, 2: 5, 3: 5, 4: 3}, f'Illegal 15-player squad: {squad_pos}'
    clubs = Counter(str(p.get('team_id') or p.get('team_name')) for p in players)
    assert max(clubs.values()) <= 3, f'More than 3 players from one club: {clubs}'
    captain = int(team['captain_id'])
    assert captain in ids[:11], 'Captain is not in the starting XI'
    vice = team.get('vice_captain_id')
    if vice is not None:
        assert int(vice) in ids[:11], 'Vice-captain is not in the starting XI'
        assert int(vice) != captain, 'Captain equals vice captain'
    budget = float(team.get('squad_cost', 0) or 0)
    assert 0 < budget <= 100.000001, f'Squad cost exceeds £100m: {budget}'
    # Flag concentration risk only; an unconditional ban would reject strong
    # defensive double-ups and has not passed a walk-forward backtest.
    defensive_groups = {}
    for player in starters:
        if int(player['element_type']) in (1, 2):
            defensive_groups.setdefault(str(player.get('team_id') or player.get('team_name')), []).append(player)
    warnings = []
    for club, members in defensive_groups.items():
        if len(members) < 2:
            continue
        fdrs = []
        clean_sheets = []
        for member in members:
            try:
                fdrs.append(float((member.get('dynamic_opponent_fdr_by_gw') or {}).get(f'GW{target_gw}', member.get('fdr', 3))))
            except (TypeError, ValueError):
                pass
            try:
                clean_sheets.append(float((member.get('fixture_cs_prob_by_gw') or {}).get(f'GW{target_gw}', member.get('fixture_cs_prob', 0))))
            except (TypeError, ValueError):
                pass
        if fdrs and min(fdrs) >= 4.0 and clean_sheets and max(clean_sheets) < 45.0:
            warnings.append(f'{club}: {len(members)} defensive starters vs difficult GW{target_gw} fixture; correlated CS downside')
    return {'formation': f"{positions[2]}-{positions[3]}-{positions[4]}",
            'cost': budget, 'captain_id': captain, 'total_xp': team.get('total_xp'), 'warnings': warnings}


def main():
    d = json.loads(OUTPUT.read_text(encoding='utf-8'))
    result = validate(d)
    print('[Team output audit] PASS: '+str(result))

if __name__ == '__main__':
    main()
