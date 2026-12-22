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


def chance_score(grid, score, context):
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


def score_band_policy(root, target_gw, cutoff, matches=None, chances=None):
    """Test fixed settings on three later weeks, each fit using earlier results."""
    from models.fixture_strength import summarize

    rows = archived_score_grids(root, int(target_gw), cutoff)
    weeks = sorted({row[0] for row in rows if sum(r[0] == row[0] for r in rows) >= 10})
    if len(weeks) < 6:
        return None
    holdout_weeks = weeks[-3:]
    totals = {name: {'exact': 0, 'outcomes': 0, 'score_loss': 0., 'outcome_loss': 0.}
              for name in ('baseline', 'candidate')}
    count = 0
    for gw in holdout_weeks:
        testing = [row for row in rows if row[0] == gw]
        first_forecast = min(row[5] for row in testing)
        training = [row for row in rows if row[0] < gw and row[1] + timedelta(hours=3) <= first_forecast]
        if len(training) < 30:
            return None
        factors = fit_score_bands(training)
        for _, _, grid, actual, issued, *_ in testing:
            before = summarize(grid, *actual)
            after = summarize(apply_score_bands(grid, factors), *actual, score_selection=SCORE_SELECTION)
            for name, stats, score in (('baseline', before, issued), ('candidate', after, after['score'])):
                totals[name]['exact'] += tuple(score) == actual
                totals[name]['outcomes'] += int(np.sign(score[0] - score[1]) == np.sign(actual[0] - actual[1]))
                totals[name]['score_loss'] += stats['score_log_loss']
                totals[name]['outcome_loss'] += stats['log_loss']
            count += 1
    before, after = totals['baseline'], totals['candidate']
    passed = (after['exact'] > before['exact'] and after['outcomes'] >= before['outcomes']
              and after['score_loss'] < before['score_loss'] and after['outcome_loss'] <= before['outcome_loss'])
    policy = {'version': VERSION, 'active': passed, 'training_through_gw': max(row[0] for row in rows),
            'holdout_gameweeks': holdout_weeks, 'holdout_fixtures': count,
            'validation': totals, 'factors': fit_score_bands(rows) if passed else None}
    if passed and matches is not None:
        policy['venue'] = validate_venue(rows, weeks[-6:], matches, chances)
    return policy


def validate_venue(rows, weeks, matches, chances=None):
    """Compare paired forecasts. The first weeks may lack enough data for bands."""
    from models.fixture_strength import summarize

    totals = {k: dict(exact=0, outcomes=0, score_loss=0., outcome_loss=0.,
                      recent_exact=0, recent_outcomes=0) for k in ('control', 'venue')}
    count = 0
    trial = dict(eligible=0, changed=0, exact=0, recent_exact=0, clean_calls=0,
                 clean_hits=0, high_calls=0, high_hits=0)
    for gw in weeks:
        testing = [r for r in rows if r[0] == gw]
        first = min(r[5] for r in testing)
        prior = [r for r in rows if r[0] < gw and r[1] + timedelta(hours=3) <= first]
        factors = fit_score_bands(prior) if len(prior) >= 30 else None
        for _, _, grid, actual, _, saved, home, away in testing:
            if factors is not None:
                grid = apply_score_bands(grid, factors)
            evidence = venue_evidence(matches, gw, saved, home, away)
            for key, candidate in [('control', grid), ('venue', venue_grid(grid, evidence))]:
                stats = summarize(candidate, *actual, score_selection=SCORE_SELECTION)
                h, a = stats['score']
                hit = int(np.sign(h-a) == np.sign(actual[0]-actual[1]))
                entry = totals[key]
                entry['exact'] += stats['exact']
                entry['outcomes'] += hit
                if gw in weeks[-3:]:
                    entry['recent_exact'] += stats['exact']
                    entry['recent_outcomes'] += hit
                entry['score_loss'] += stats['score_log_loss']
                entry['outcome_loss'] += stats['log_loss']
                if key == 'venue' and chances:
                    context = recent_chances(chances, gw, saved, home, away)
                    pick = chance_score(candidate, (h, a), context)
                    trial['eligible'] += int(context is not None)
                    trial['changed'] += int(pick != (h, a))
                    trial['exact'] += int(pick == actual)
                    trial['recent_exact'] += int(gw in weeks[-3:] and pick == actual)
                    for i, goal in enumerate(pick):
                        if goal == (h, a)[i]:
                            continue
                        kind = 'clean' if goal == 0 else 'high'
                        trial[kind + '_calls'] += 1
                        trial[kind + '_hits'] += int(actual[i] == 0 if goal == 0 else actual[i] >= 3)
            count += 1
    old, new = totals['control'], totals['venue']
    passed = (count >= 60 and new['exact'] > old['exact'] and new['outcomes'] > old['outcomes']
              and all(new[k] >= old[k] for k in ('recent_exact', 'recent_outcomes'))
              and all(new[k] <= old[k] for k in ('score_loss', 'outcome_loss')))
    trial['active'] = (passed and trial['eligible'] >= 50 and trial['exact'] > new['exact']
                       and trial['recent_exact'] >= new['recent_exact'])
    return dict(version=VENUE_VERSION, active=passed, weeks=weeks, fixtures=count, validation=totals,
                chance_selection=trial)
