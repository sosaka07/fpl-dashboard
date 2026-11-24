"""Cached, descriptive venue evidence. Never changes a prediction or rank."""
import json
from functools import lru_cache
from pathlib import Path
from dynamic_fdr import normalize_team_name


@lru_cache(maxsize=8)
def _completed(path, mtime):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    result = {}
    for r in data.get('prediction_updates', []):
        if r.get('actual_result_source') != 'official_fpl_api':
            continue
        try:
            hg, ag = map(int, r['score'].split('-'))
            key = (int(r['gw']), normalize_team_name(r['home_team']), normalize_team_name(r['away_team']))
            result[key] = (*key, hg, ag)
        except (ValueError, KeyError, TypeError):
            continue
    return tuple(result.values())


def completed_results(root=Path('.')):
    path = Path(root)/'dynamic_team_ratings.json'
    try:
        return _completed(str(path.resolve()), path.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        return ()


def team_record(records, team, before_gw, home=None, last=None):
    team = normalize_team_name(team)
    selected = []
    for gw, h, a, hg, ag in records:
        if gw >= int(before_gw) or team not in (h, a):
            continue
        is_home = h == team
        if home is not None and home != is_home:
            continue
        gf, ga = (hg, ag) if is_home else (ag, hg)
        selected.append((gw, gf, ga))
    selected.sort()
    if last:
        selected = selected[-last:]
    return {'played':len(selected), 'gf':sum(r[1] for r in selected),
            'ga':sum(r[2] for r in selected),
            'scored':sum(r[1]>0 for r in selected), 'cs':sum(r[2]==0 for r in selected),
            'wins':sum(r[1]>r[2] for r in selected)}


def player_context(player, gw, root=Path('.')):
    # [KEYWORD: MATCHUP_CONTEXT_NOT_DOUBLE_COUNTED] Evidence is strictly from
    # earlier completed GWs. Context informs explanations, never extra xP boosts.
    fixture = (player.get('upcoming_fixtures') or {}).get(f'GW{gw}', {})
    display = fixture.get('team_display', '')
    opponent = fixture.get('opponent_display', '')
    if not display.endswith(('(H)', '(A)')) or not opponent:
        return ''
    home = display.endswith('(H)')
    team = player.get('team_name') or display.rsplit(' (',1)[0]
    opp = opponent.rsplit(' (',1)[0]
    records = completed_results(root)
    own = team_record(records, team, gw, home)
    other = team_record(records, opp, gw, not home)
    recent = team_record(records, team, gw, last=5)
    if not own['played'] or not other['played']:
        return ''
    venue = 'home' if home else 'away'
    opponent_venue = 'away' if home else 'home'
    return (f"Venue evidence before GW{gw}: {team} {venue}, {own['played']} matches, "
            f"{own['gf']} scored/{own['ga']} conceded; {opp} {opponent_venue}, "
            f"{other['played']} matches, {other['ga']} conceded, {other['cs']} clean sheets. "
            f"{team}'s last {recent['played']} overall: {recent['wins']} wins, "
            f"{recent['gf']} scored/{recent['ga']} conceded. "
            'Small samples; opponent strength varies. These are observations, not additional scoring adjustments.')
