"""Cached venue evidence and close-call context; never modifies forecast xP."""
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from dynamic_fdr import normalize_team_name


@lru_cache(maxsize=8)
def _chance_records(fixture_path, fixture_stamp, actual_path, actual_stamp):
    fixtures=json.loads(Path(fixture_path).read_text(encoding='utf8'))
    actuals=json.loads(Path(actual_path).read_text(encoding='utf8'))
    records=[]
    for key,bucket in fixtures.items():
        if not str(key).isdigit():continue
        gw=int(key);matches=[]
        for r in bucket.values():
            a=r.get('actual') or {}
            if not (a.get('finished') or a.get('finished_provisional')):continue
            if a.get('home_goals') is None or a.get('away_goals') is None:continue
            matches.append((normalize_team_name(r.get('home_team')),normalize_team_name(r.get('away_team')),
                            float(a['home_goals']),float(a['away_goals'])))
        appearances=Counter(team for r in matches for team in r[:2])
        xg={}
        for team in appearances:
            players=[p for p in actuals.get(key,{}).values()
                     if normalize_team_name(p.get('team_name'))==team and float(p.get('minutes',0) or 0)>0]
            # [KEYWORD: COMPLETE_OPPONENT_XGA_EVIDENCE] Missing stats are not
            # observed zeroes. An event-total xG must not be reused in two DGW matches.
            values=[p.get('expected_goals') for p in players]
            valid=(appearances[team]==1 and players and sum(float(p.get('minutes',0) or 0) for p in players)>=850
                   and all(v is not None and math.isfinite(float(v)) and float(v)>=0 for v in values))
            xg[team]=sum(float(v) for v in values) if valid else None
        records.extend((gw,h,a,hg,ag,xg.get(h),xg.get(a)) for h,a,hg,ag in matches)
    return tuple(records)


def defensive_records(root=Path('.')):
    paths=[Path(root)/n for n in ('fixture_prediction_history.json','fpl_actual_history_26_27.json')]
    try:
        # Include size: rapid atomic pipeline updates can share a filesystem
        # timestamp. Changed history must invalidate the cached evidence too.
        stamps=[(p.stat().st_mtime_ns,p.stat().st_size) for p in paths]
        return _chance_records(str(paths[0].resolve()),stamps[0],
                               str(paths[1].resolve()),stamps[1])
    except (OSError,ValueError,TypeError,KeyError):return ()


def opponent_defence(records, team, before_gw, home):
    """Observed GA/xGA, with venue and recent samples shrunk to the team baseline."""
    team=normalize_team_name(team);rows=[];league=[]
    for gw,h,a,hg,ag,hxg,axg in records:
        if gw>=int(before_gw):continue
        league.extend((hg,ag))
        if team==h:rows.append((gw,True,ag,axg))
        elif team==a:rows.append((gw,False,hg,hxg))
    rows.sort(key=lambda r:r[0]);venue=[r for r in rows if r[1]==home]
    if len(rows)<3 or len(venue)<3:return None
    prior=sum(league)/len(league) if league else 1.4
    def estimate(index):
        all_rows=[r for r in rows if r[index] is not None]
        venue_rows=[r for r in venue if r[index] is not None]
        recent=[r for r in rows[-5:] if r[index] is not None]
        if len(all_rows)<3 or len(venue_rows)<3:return None
        baseline=(sum(r[index] for r in all_rows)+4*prior)/(len(all_rows)+4)
        venue_est=(sum(r[index] for r in venue_rows)+4*baseline)/(len(venue_rows)+4)
        recent_est=(sum(r[index] for r in recent)+5*baseline)/(len(recent)+5)
        return .65*venue_est+.35*recent_est
    ga=estimate(2);xga=estimate(3)
    return {'played':len(rows),'venue_matches':len(venue),'venue_ga':sum(r[2] for r in venue),
            'venue_ga_per_match':sum(r[2] for r in venue)/len(venue),
            'venue_xga_per_match':(sum(r[3] for r in venue if r[3] is not None)/sum(r[3] is not None for r in venue)
                                  if any(r[3] is not None for r in venue) else None),
            'defensive_weakness':(ga+xga)/2 if xga is not None else ga,
            'xga_available':xga is not None}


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
    # A cached pipeline labels its handoff local_fixture_history. Completed
    # archived results remain valid evidence; do not silently lose every match
    # merely because no new HTTP request was made in this run.
    archived = {row[:3]:row[:5] for row in defensive_records(root)}
    path = Path(root)/'dynamic_team_ratings.json'
    try:
        live = _completed(str(path.resolve()), path.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        live = ()
    for row in live:
        archived.setdefault(row[:3],row)
    return tuple(archived.values())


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
