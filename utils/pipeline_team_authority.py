"""Publish the pipeline team using the same shared MILP as the Team page."""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text
import json
from pathlib import Path
from utils.shared_team_optimizer import load_all_players, solve_joint_squad_and_xi,choose_model_captain


def build_shared_optimal_squad():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / 'fpl_predictions_latest.json').read_text(encoding='utf-8'))
    records = data if isinstance(data, list) else (data.get('players') or data.get('elements') or data.get('predictions') or [])
    gws = {int(p['next_gameweek']) for p in records if p.get('next_gameweek') is not None}
    if len(gws) != 1:
        raise RuntimeError(f'Expected one current gameweek; found {sorted(gws)}')
    gw = next(iter(gws))
    players = load_all_players(records, [gw])
    result, err = solve_joint_squad_and_xi(players, [gw], budget=1000)
    if err or not result:
        raise RuntimeError(f'Shared Team optimization failed: {err}')
    xi, bench = result['starting_xi'], result['bench']
    if len(xi) != 11 or len(bench) != 4:
        raise RuntimeError('Invalid XI/bench from shared optimizer')
    cid = result['weekly_captain_ids'].get(f'GW{gw}')
    cap = next((p for p in xi if str(p['id']) == str(cid)), None)
    if cap is None:
        raise RuntimeError('Captain is not among starting XI')
    vice = choose_model_captain([p for p in xi if p is not cap],gw)
    output = {
        'formation': result['formation'],
        'total_xp': result['total_xp'],
        'captain_adjusted_total_xp': result['captain_adjusted_total_xp'],
        'squad_cost': result['squad_cost'],
        'starting_xi': xi, 'bench': bench, 'squad': result['squad'],
        'captain_id': cap['id'], 'captain_name': cap.get('web_name'),
        'vice_captain_id': vice['id'], 'vice_captain_name': vice.get('web_name'),
        'optimization_method': result['optimization_method'],
        'optimization_audit': result.get('optimization_audit',{}),
        'selection_policy_note': 'A close attacking matchup can decide the last XI slot. Totals use published player points and the selected captain.',
        'selection_reason': result.get('weekly_selection_reasons', {}).get(f'GW{gw}', ''),
        'source_gameweek': gw, 'source': 'utils.shared_team_optimizer',
    }
    _atomic_write_text(root / 'fpl_optimal_team.json', json.dumps(output, ensure_ascii=False, indent=2))
    print(f"GW{gw} shared optimizer: {output['formation']} £{output['squad_cost']}m {output['captain_adjusted_total_xp']} xP")
    return output
