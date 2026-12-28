"""Cached venue evidence for player forecasts and lineup decisions."""
import json
import math
from collections import Counter, defaultdict
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from dynamic_fdr import normalize_team_name
from utils.prediction_archive import gameweek_cutoff, utc_time

FPL_POSITION_LABELS = {"GKP": "goalkeepers", "DEF": "defenders", "MID": "midfielders", "FWD": "forwards"}


def displayed_fixture_rating(player, *, opponent=True):
    """Read the same current-GW Dynamic FDR available to the forecast."""
    dynamic_key = "dynamic_opponent_fdr_by_gw" if opponent else "dynamic_team_fdr_by_gw"
    legacy_key = "team_fdr" if opponent else "fdr"
    ratings = player.get(dynamic_key)
    try:
        gw = int(player.get("next_gameweek"))
    except (ValueError, TypeError, OverflowError):
        gw = None
    rating = ratings.get(f"GW{gw}") if isinstance(ratings, dict) else None
    for value in (rating, player.get(legacy_key), player.get("fdr")):
        try:
            value = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(value) and 1 <= value <= 5:
            return value
    return 3.


@lru_cache(maxsize=16)
def _venue_matchups(root, before_gw, stamps):
    fixtures = json.loads((root / "fixture_prediction_history.json").read_bytes())
    events = json.loads((root / "fpl_live_event_history_26_27.json").read_bytes())
    cutoff = gameweek_cutoff(fixtures.get(str(before_gw), {}))
    # Upcoming weeks can lack an actual kickoff. Completed earlier, dated matches
    # are still available, but a known archived cutoff always takes precedence.
    samples = {}
    for key, bucket in fixtures.items():
        if not key.isdigit() or int(key) >= before_gw:
            continue
        for row in bucket.values():
            actual = row.get("actual") or {}
            kickoff = utc_time(actual.get("kickoff_time"))
            fid = actual.get("fixture_id")
            if not actual.get("finished") or not kickoff or fid is None:
                continue
            if cutoff and kickoff + timedelta(hours=3) >= cutoff:
                continue
            samples[key, fid] = actual
    matches = defaultdict(list)
    for key, bucket in events.items():
        for player in bucket.values():
            if player.get("event_complete"):
                matches[key, player.get("fixture_id")].append(player)
    totals = defaultdict(lambda: [0, 0, 0.0])
    for match_key, actual in samples.items():
        for attacking_home in (True, False):
            side = [p for p in matches[match_key] if p.get("was_home") is attacking_home]
            if sum(float((p.get("stats") or {}).get("minutes") or 0) for p in side) < 850:
                continue
            team = normalize_team_name(actual["home_team" if attacking_home else "away_team"])
            opponent = normalize_team_name(actual["away_team" if attacking_home else "home_team"])
            for position in (*FPL_POSITION_LABELS, "TEAM"):
                players = [p["stats"] for p in side if (p.get("stats") or {}).get("minutes")
                           and (position == "TEAM" or p.get("position") == position)]
                if any(s.get("expected_goals") is None for s in players):
                    continue
                key = ((team, attacking_home, position) if position == "TEAM"
                       else (opponent, not attacking_home, position))
                row = totals[key]
                row[0] += 1
                row[1] += sum(int(s.get("goals_scored") or 0) for s in players)
                row[2] += sum(float(s["expected_goals"]) for s in players)
    return dict(totals)


def venue_position_matchup(opponent, before_gw, opponent_home, position, root=Path(".")):
    """Earlier venue results: xG conceded to a position, or team xG created."""
    root = Path(root).resolve()
    try:
        stamps = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (
            root / "fixture_prediction_history.json", root / "fpl_live_event_history_26_27.json"
        ))
        return _venue_matchups(root, int(before_gw), stamps).get(
            (normalize_team_name(opponent), opponent_home, position)
        )
    except (OSError, ValueError, TypeError, KeyError):
        return None


def forward_matchup(opponent, before_gw, opponent_home, root=Path(".")):
    return venue_position_matchup(opponent, before_gw, opponent_home, "FWD", root)


def opponent_position_summary(opponent, before_gw, opponent_home, root=Path(".")):
    """Completed venue sample for every registered position on the opposing side."""
    return {
        position: sample for position in FPL_POSITION_LABELS
        if (sample := venue_position_matchup(opponent, before_gw, opponent_home, position, root))
    }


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


def attacking_matchup_history(records, before_gw):
    """Summarize the defences faced using only completed prior gameweeks."""
    conceded = defaultdict(list)
    opponents = {}
    for gw, home, away, _, _, home_xg, away_xg in sorted(records, key=lambda row: row[0]):
        if gw >= before_gw or home_xg is None or away_xg is None:
            continue
        conceded[home].append((True, away_xg))
        conceded[away].append((False, home_xg))
        opponents[gw, home] = away
        opponents[gw, away] = home

    def shrunk_xgc(rows):
        return (sum(xgc for _, xgc in rows) + 4 * 1.4) / (len(rows) + 4)

    weakness = {}
    for team, rows in conceded.items():
        recent = shrunk_xgc(rows[-5:])
        for home in (True, False):
            venue = [row for row in rows if row[0] == home]
            if len(venue) >= 2:
                weakness[team, home] = .60 * shrunk_xgc(venue) + .40 * recent
    return opponents, weakness


def attacking_matchup_factor(history, team, opponent_display, before_gw, matchup_history):
    """Reduce confidence in an isolated xGI haul against a weaker defence."""
    if not opponent_display.endswith((' (H)', ' (A)')):
        return 1.0
    appearances = sorted(
        (row for row in history if isinstance(row, dict)
         and 0 < int(row.get('round') or 0) < before_gw
         and float(row.get('minutes') or 0) >= 45),
        key=lambda row: int(row['round']),
    )[-5:]
    if len(appearances) < 4:
        return 1.0
    chances = [
        float(row.get('expected_goals') or 0) + float(row.get('expected_assists') or 0)
        for row in appearances
    ]
    total = sum(chances)
    if total < .60:
        return 1.0
    peak = appearances[chances.index(max(chances))]
    if not isinstance(peak.get('was_home'), bool):
        return 1.0
    opponents, weakness = matchup_history
    previous_team = opponents.get((int(peak['round']), normalize_team_name(team)))
    previous = weakness.get((previous_team, not peak['was_home']))
    upcoming_team = normalize_team_name(opponent_display.rsplit(' (', 1)[0])
    # The model's stored opponent label uses the opponent's venue.
    upcoming = weakness.get((upcoming_team, opponent_display.endswith(' (H)')))
    if previous is None or upcoming is None:
        return 1.0
    concentration = max(0.0, min(1.0, (max(chances) / total - .40) / .35))
    step_up = max(0.0, min(1.0, (previous - upcoming) / .45))
    return 1.0 - .20 * concentration * step_up


def attacking_venue_factors(history, before_gw, at_home):
    """Bound the goal and bonus carryover when the matching venue is weaker."""
    if not isinstance(history, list) or not isinstance(at_home, bool):
        return 1.0, 1.0

    played = sorted(
        (row for row in history if isinstance(row, dict)
         and 0 < int(row.get("round") or 0) < before_gw
         and float(row.get("minutes") or 0) >= 60
         and isinstance(row.get("was_home"), bool)),
        key=lambda row: int(row["round"]),
    )
    same = [row for row in played if row["was_home"] is at_home]
    other = [row for row in played if row["was_home"] is not at_home]

    def xg_per_90(rows):
        return 90 * sum(float(row["expected_goals"]) for row in rows) / sum(
            float(row["minutes"]) for row in rows
        )

    goal_factor = 1.0
    if min(len(same), len(other)) >= 5 and all(row.get("expected_goals") is not None for row in played):
        same_rate = xg_per_90(same)
        other_rate = xg_per_90(other)
        if (other_rate >= .25 and same_rate < .70 * other_rate
                and xg_per_90(same[-3:]) < .80 * xg_per_90(other[-3:])):
            ratio = (same_rate + .12) / (xg_per_90(played) + .12)
            sample_weight = len(same) / (len(same) + 5)
            goal_factor -= max(0.0, min(.22, (1 - ratio) * sample_weight))

    recent = played[-7:]
    recent_same = [row for row in recent if row["was_home"] is at_home]
    bonus_factor = 1.0
    if 3 <= len(recent_same) < len(recent) and all(row.get("bonus") is not None for row in recent):
        mean_bonus = sum(float(row["bonus"]) for row in recent) / len(recent)
        if mean_bonus > 0:
            same_bonus = sum(float(row["bonus"]) for row in recent_same)
            bonus_factor = max(.50, min(1.0, (same_bonus / mean_bonus + 4) / (len(recent_same) + 4)))
    return goal_factor, bonus_factor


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
    opponent_recent = team_record(records, opp, gw, last=5)
    if not own['played'] or not other['played']:
        return ''
    venue = 'home' if home else 'away'
    opponent_venue = 'away' if home else 'home'
    position = str(player.get("position") or
                   {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}.get(player.get("element_type"), ""))
    positional = venue_position_matchup(opp, gw, not home, position, root) if position in FPL_POSITION_LABELS else None
    position_note = ""
    if positional:
        games, goals, xg = positional
        position_note = (
            f" Listed {FPL_POSITION_LABELS[position]} scored {goals} goals from {xg:.2f} xG "
            f"in {games} matches against {opp} {opponent_venue}."
        )
    return (f"Venue evidence before GW{gw}: {team} {venue}, {own['played']} matches, "
            f"{own['gf']} scored/{own['ga']} conceded; {opp} {opponent_venue}, "
            f"{other['played']} matches, {other['ga']} conceded, {other['cs']} clean sheets."
            f"{position_note} In their last {recent['played']} overall, {team} won {recent['wins']} "
            f"and conceded {recent['ga']:.0f}. In their last {opponent_recent['played']}, {opp} won "
            f"{opponent_recent['wins']}, conceded {opponent_recent['ga']:.0f} and kept "
            f"{opponent_recent['cs']} clean sheets.")
