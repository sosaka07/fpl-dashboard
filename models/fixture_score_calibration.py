"""Chronological calibration of draw and total-goal groups in the fixture grid."""

from datetime import timedelta
import json
from pathlib import Path

import numpy as np

from utils.prediction_archive import select_fixture_snapshot, utc_time
from dynamic_fdr import normalize_team_name


SCORE_SELECTION = 'rounded_grid_xg_v1'
VERSION = 'fixture_score_bands_v1'
VENUE_VERSION = 'venue_goal_tilt_v1'
CHANCE_SELECTION = 'recent_chance_score_v1'


def chance_history(root, matches):
    from models.fixture_chances import chance_targets
    try:
        actual = json.loads((Path(root) / 'fpl_actual_history_26_27.json').read_text(encoding='utf8'))
        season = [m for m in matches if m['season'] == 1]
        return chance_targets(season, actual, 1., mark_coverage=True)[0]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def recent_chances(history, gw, cutoff, home, away):
    """Use five completed matches for each club. Never substitute goals for missing xG."""
    context = []
    for team in map(normalize_team_name, (home, away)):
        games = sorted((m for m in history if m['gw'] < gw and team in (m['home'], m['away'])
                        and utc_time(m['date']) + timedelta(hours=3) <= cutoff),
                       key=lambda m: utc_time(m['date']))[-5:]
        if len(games) != 5 or not all(m['has_xg'] for m in games):
            return None
        pairs = [(m['hg'], m['ag']) if m['home'] == team else (m['ag'], m['hg']) for m in games]
        context.append([round(sum(values)/5, 6) for values in zip(*pairs)])
    return context


def chance_score(grid, score, context, *, protect_three_goal_pick=False):
    """Resolve close wins using attack/defence form and marginal event support."""
    if context is None or sorted(score) != [1, 2]:
        return score
    winner = int(score[1] > score[0])
    attack, defence = context[winner]
    opposition, conceded = context[1-winner]
    oriented = grid.T if winner else grid
    clean = oriented[:, 0].sum() >= .25 and (defence < 1 or (opposition < 1 and defence < 1.5))
    high = oriented[3:, :].sum() >= .25 and min(attack, conceded) > 1.75
    pick = (3 if high else 2, 0 if clean else 1)
    if (protect_three_goal_pick and high
            and oriented[pick] < .60 * oriented[2, pick[1]]):
        # Compare scores with the same result and clean-sheet status.
        pick = (2, pick[1])
    if oriented[pick] <= 0:
        return score
    return pick[::-1] if winner else pick


def venue_evidence(matches, gw, cutoff, home, away):
    """Pool home attack vs away defence and the reverse, counting each match once."""
    home, away = normalize_team_name(home), normalize_team_name(away)
    sample = [m for m in matches if m['season'] == 1 and m['gw'] < gw
              and (m['home'] == home or m['away'] == away)
              and utc_time(m['date']) + timedelta(hours=3) <= cutoff]
    return dict(matches=len(sample), home_goals=sum(m['hg'] for m in sample),
                away_goals=sum(m['ag'] for m in sample))


def venue_grid(grid, evidence):
    """Shrink venue rates toward the forecast with 30 match equivalents.

    Tilt each goal axis as for Poisson rate changes, preserving joint dependence.
    """
    n = evidence['matches']
    if not n:
        return grid
    h, a = np.indices(grid.shape)
    adjusted = grid
    for axis, key in ((h, 'home_goals'), (a, 'away_goals')):
        mean = float((grid * axis).sum())
        if mean > 0:
            ratio = (30 + evidence[key] / mean) / (30 + n)
            adjusted = adjusted * ratio ** axis
    return adjusted / adjusted.sum()


def score_bands(shape):
    home, away = np.indices(shape)
    total, draw = home + away, home == away
    return [draw & (total == 0), draw & (total == 2), draw & (total >= 4),
            ~draw & (total <= 1), ~draw & (total == 2), ~draw & (total == 3),
            ~draw & (total >= 4)]


def apply_score_bands(grid, factors):
    factors = np.asarray(factors, dtype=float)
    if factors.shape != (7,) or not np.isfinite(factors).all() or np.any((factors < .5) | (factors > 2)):
        raise ValueError('Invalid score-band factors')
    adjusted = np.zeros_like(grid)
    for mask, factor in zip(score_bands(grid.shape), factors):
        adjusted[mask] = grid[mask] * factor
    return adjusted / adjusted.sum()


def fit_score_bands(rows):
    masks = score_bands((13, 13))
    # Six pseudo-results in each group shrink small-sample ratios toward one.
    expected = [sum(row[2][mask].sum() for row in rows) for mask in masks]
    observed = [sum(bool(mask[row[3]]) for row in rows) for mask in masks]
    return np.clip((np.asarray(observed) + 6) / (np.asarray(expected) + 6), .5, 2).tolist()


def archived_score_grids(root, target_gw, cutoff):
    try:
        history = json.loads((Path(root) / 'fixture_prediction_history.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    rows = []
    for gw, bucket in history.items():
        if not gw.isdigit() or int(gw) >= target_gw:
            continue
        for record in bucket.values():
            actual = record.get('actual') or {}
            kickoff = utc_time(actual.get('kickoff_time'))
            if not actual.get('finished') or not kickoff or kickoff + timedelta(hours=3) > cutoff:
                continue
            prediction, _ = select_fixture_snapshot(record)
            if not prediction:
                continue
            grid = np.asarray(prediction.get('fixture_pre_score_calibration_grid',
                                             prediction.get('fixture_joint_score_grid')), dtype=float)
            if grid.shape != (13, 13) or not np.isfinite(grid).all() or (grid < 0).any() or not np.isclose(grid.sum(), 1):
                continue
            try:
                goals = (int(actual['home_goals']), int(actual['away_goals']))
                baseline_score = prediction.get('fixture_pre_score_calibration_score',
                                                prediction['final_predicted_score'])
                issued = tuple(map(int, baseline_score.split('-')))
            except (KeyError, TypeError, ValueError):
                continue
            if any(goal < 0 or goal >= 13 for goal in goals) or len(issued) != 2:
                continue
            rows.append((int(gw), kickoff, grid / grid.sum(), goals, issued, utc_time(prediction['saved_at_utc']),
                         record['home_team'], record['away_team']))
    return rows


COMPONENT_VERSION = 'fixture_components_v2'
FORM_SELECTION = 'conditioned_chance_score_v1'
GUARDED_FORM_SELECTION = 'conditioned_chance_score_v2'
COMPONENTS = ('bands', 'venue', 'rounding', 'form')


def selection_method(policy, default, context):
    flags = policy['components']
    if flags['form'] and context is not None:
        if not flags['rounding'] and (policy.get('three_goal_guard') or {}).get('active'):
            return GUARDED_FORM_SELECTION
        return CHANCE_SELECTION if flags['rounding'] else FORM_SELECTION
    return SCORE_SELECTION if flags['rounding'] else default


def improves(candidate, control):
    """Require more exact scores without buying them with worse forecasts."""
    return (candidate['exact'] > control['exact']
            and all(candidate[k] >= control[k] for k in
                    ('outcomes', 'recent_exact', 'recent_outcomes', 'clean_hits'))
            and candidate['clean_hits'] * control['clean_calls'] >=
                control['clean_hits'] * candidate['clean_calls']
            and all(candidate[k] <= control[k] + 1e-9 for k in
                    ('xg_error', 'score_loss', 'outcome_loss')))


def score_band_policy(root, target_gw, cutoff, matches=None, chances=None):
    rows = archived_score_grids(root, int(target_gw), cutoff)
    weeks = sorted({r[0] for r in rows if sum(x[0] == r[0] for x in rows) >= 10})
    if len(weeks) < 6:
        return None
    policy = validate_components(rows, weeks[-6:], matches or [], chances or [])
    policy['training_through_gw'] = max(r[0] for r in rows)
    policy['factors'] = fit_score_bands(rows) if policy['components']['bands'] else None
    if policy['components'] == dict(bands=False, venue=False, rounding=False, form=True):
        policy['three_goal_guard'] = validate_three_goal_guard(rows, weeks[-6:], chances or [])
    return policy


def validate_three_goal_guard(rows, weeks, chances):
    from models.fixture_strength import summarize

    baseline = dict(exact=0, goal_error=0)
    guarded = dict(exact=0, goal_error=0)
    count = changed = 0
    for gw, _, grid, actual, _, saved, home, away in rows:
        if gw not in weeks:
            continue
        context = recent_chances(chances, gw, saved, home, away)
        plain = tuple(summarize(grid)['score'])
        old = chance_score(grid, plain, context)
        new = chance_score(grid, plain, context, protect_three_goal_pick=True)
        count += 1
        changed += int(old != new)
        for totals, score in ((baseline, old), (guarded, new)):
            totals['exact'] += int(score == actual)
            totals['goal_error'] += sum(abs(predicted - observed) for predicted, observed in zip(score, actual))
    active = (count >= 60 and changed > 0 and guarded['exact'] >= baseline['exact']
              and guarded['goal_error'] < baseline['goal_error'])
    return dict(active=active, fixtures=count, changed=changed, baseline=baseline, candidate=guarded)


def validate_components(rows, weeks, matches, chances):
    """Replay every subset on the same games. A disabled band fit cannot veto form."""
    from models.fixture_strength import summarize

    totals = [dict(exact=0, outcomes=0, recent_exact=0, recent_outcomes=0,
                   clean_hits=0, clean_calls=0, xg_error=0., score_loss=0., outcome_loss=0.)
              for _ in range(16)]
    targets = {(m['gw'], m['home'], m['away']): (m['hg'], m['ag'])
               for m in chances if m.get('has_xg')}
    count = known = contexts = band_games = 0
    for gw in weeks:
        testing = [r for r in rows if r[0] == gw]
        first = min(r[5] for r in testing)
        prior = [r for r in rows if r[0] < gw and r[1] + timedelta(hours=3) <= first]
        factors = fit_score_bands(prior) if len(prior) >= 30 else None
        for _, _, grid, actual, _, saved, home, away in testing:
            target = targets.get((gw, normalize_team_name(home), normalize_team_name(away)))
            evidence = venue_evidence(matches, gw, saved, home, away)
            context = recent_chances(chances, gw, saved, home, away)
            count += 1
            known += int(target is not None)
            contexts += int(context is not None)
            band_games += int(factors is not None)
            bands = apply_score_bands(grid, factors) if factors else grid
            grids = (grid, bands, venue_grid(grid, evidence), venue_grid(bands, evidence))
            for i, candidate in enumerate(grids):
                for rounded in (0, 4):
                    stats = summarize(candidate, *actual, score_selection=(
                        SCORE_SELECTION if rounded else 'outcome_conditioned'))
                    base = tuple(stats['score'])
                    for form in (0, 8):
                        entry = totals[i + rounded + form]
                        pick = chance_score(candidate, base, context) if form else base
                        hit = int(np.sign(pick[0]-pick[1]) == np.sign(actual[0]-actual[1]))
                        entry['exact'] += int(pick == actual)
                        entry['outcomes'] += hit
                        entry['clean_calls'] += pick.count(0)
                        entry['clean_hits'] += sum(u == v == 0 for u, v in zip(pick, actual))
                        if gw in weeks[-3:]:
                            entry['recent_exact'] += int(pick == actual)
                            entry['recent_outcomes'] += hit
                        if target is not None:
                            entry['xg_error'] += (abs(stats['home_xg']-target[0])
                                                  + abs(stats['away_xg']-target[1])) / 2
                        entry['score_loss'] += stats['score_log_loss']
                        entry['outcome_loss'] += stats['log_loss']
    eligible = [0]
    for mask, candidate in enumerate(totals):
        if count < 60 or not improves(candidate, totals[0]):
            continue
        if (mask & 3 and known != count) or (mask & 1 and band_games < 30) or (mask & 8 and contexts < 50):
            continue
        # Each enabled component must add value in the selected combination.
        if all(improves(candidate, totals[mask ^ bit]) for bit in (1, 2, 4, 8) if mask & bit):
            eligible.append(mask)
    best = max(eligible, key=lambda i: (totals[i]['exact'], totals[i]['outcomes'], -i.bit_count()))
    flags = {name: bool(best & (1 << i)) for i, name in enumerate(COMPONENTS)}
    return dict(version=COMPONENT_VERSION, active=bool(best), components=flags,
                holdout_gameweeks=weeks, holdout_fixtures=count, xg_fixtures=known,
                form_fixtures=contexts, band_fixtures=band_games,
                validation=dict(baseline=totals[0], candidate=totals[best]))
