"""Evaluate fixture predictions against completed historical matches.

This stage is calibration/audit infrastructure. It must use only completed
fixtures and must not introduce target leakage into the current Gameweek."""

# ==============================================================================
# STEP 6 — FIXTURE MODEL CALIBRATION / AUDIT
# ==============================================================================
# PURPOSE
# -------
# Compare archived pre-match fixture predictions against official completed
# Premier League scorelines stored in fixture_prediction_history.json.
#
# This file is DIAGNOSTIC ONLY. It does NOT change predict_fixtures.py weights.
#
# Causal rule:
# - calibration only evaluates fixtures that already contain an `actual` result;
# - prediction values come from the archived pre-match snapshot;
# - if a fixture was re-run before kickoff, the most recent rerun is evaluated;
# - no target fixture can influence its own prediction retroactively.
# ==============================================================================

import json
import math
import os
import re
import unicodedata
import requests
from datetime import datetime, timezone
from utils.common import safe_float

HISTORY_FILE = 'fixture_prediction_history.json'
OUTPUT_FILE = 'fixture_model_calibration.json'
FPL_BOOTSTRAP_URL = 'https://fantasy.premierleague.com/api/bootstrap-static/'
FPL_FIXTURES_URL = 'https://fantasy.premierleague.com/api/fixtures/'


# ==============================================================================
# PROGRESSIVE FIXTURE CALIBRATION
# ==============================================================================
PROGRESSIVE_FIXTURE_CALIBRATION_ENABLED = True
PROGRESSIVE_MIN_XG_FIXTURES = 10
PROGRESSIVE_MAX_FACTOR_DEVIATION = 0.05
PROGRESSIVE_BASE_MAX_DEVIATION = 0.01
PROGRESSIVE_PER_10_FIXTURES_DEVIATION = 0.01
PROGRESSIVE_RATIO_SHRINK_FIXTURES = 20.0



def normalise_team_name(value):
    """Accent/punctuation-insensitive team matcher for archived vs official names."""
    value = str(value or '').strip().lower()
    value = unicodedata.normalize('NFKD', value)
    value = ''.join(ch for ch in value if not unicodedata.combining(ch))
    value = value.replace('&', ' and ')
    value = re.sub(r'[^a-z0-9]+', ' ', value)
    value = re.sub(r'\b(fc|afc|football club)\b', ' ', value)
    value = re.sub(r'\s+', ' ', value).strip()

    aliases = {
        'manchester city': 'man city',
        'manchester united': 'man utd',
        'tottenham hotspur': 'spurs',
        'nottingham forest': 'nott m forest',
        'brighton and hove albion': 'brighton',
        'newcastle united': 'newcastle',
        'leeds united': 'leeds',
    }
    return aliases.get(value, value)


def fetch_official_completed_results():
    """
    Pull actual Premier League results directly from the official FPL API.

    Completion policy:
      - finished, OR
      - finished_provisional, OR
      - started and official minutes >= 90,
    with both scores present.
    """
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'FPL-Predictor-Fixture-Calibrator/1.0',
        'Accept': 'application/json',
    })

    boot = session.get(FPL_BOOTSTRAP_URL, timeout=(10, 30))
    boot.raise_for_status()
    boot_json = boot.json()
    team_map = {
        int(t['id']): t.get('name', '')
        for t in boot_json.get('teams', [])
        if t.get('id') is not None
    }

    resp = session.get(FPL_FIXTURES_URL, timeout=(10, 30))
    resp.raise_for_status()
    fixtures = resp.json()

    results = {}
    for f in fixtures if isinstance(fixtures, list) else []:
        event = f.get('event')
        hg = f.get('team_h_score')
        ag = f.get('team_a_score')
        if event is None or hg is None or ag is None:
            continue

        finished = bool(f.get('finished', False))
        provisional = bool(f.get('finished_provisional', False))
        started = bool(f.get('started', False))
        mins = safe_float(f.get('minutes'), 0.0)

        if not (finished or provisional or (started and mins >= 90.0)):
            continue

        home = team_map.get(f.get('team_h'), '')
        away = team_map.get(f.get('team_a'), '')
        if not home or not away:
            continue

        key = (
            int(event),
            normalise_team_name(home),
            normalise_team_name(away),
        )
        results[key] = {
            'fixture_id': f.get('id'),
            'event': int(event),
            'home_team': home,
            'away_team': away,
            'home_goals': int(hg),
            'away_goals': int(ag),
            'score': f'{int(hg)}-{int(ag)}',
            'finished': finished,
            'finished_provisional': provisional,
            'minutes': f.get('minutes'),
            'started': started,
            'kickoff_time': f.get('kickoff_time'),
        }

    return results


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def mae(errors):
    return mean([abs(x) for x in errors])


def rmse(errors):
    vals = [float(x) for x in errors if x is not None]
    if not vals:
        return None
    return math.sqrt(sum(x * x for x in vals) / len(vals))


def pct(value):
    """Convert either 0-1 or 0-100 probability to 0-1; preserve missing as None."""
    p = safe_float(value, None)
    if p is None:
        return None
    if p > 1.0:
        p /= 100.0
    return max(0.0, min(1.0, p))


def outcome_label(home_goals, away_goals):
    if home_goals > away_goals:
        return 'H'
    if home_goals < away_goals:
        return 'A'
    return 'D'


def predicted_outcome(pred):
    """
    Prefer archived 1X2 probabilities when all three exist.

    Legacy GW1 backfill only contains representative scorelines for some
    fixtures. In that case derive H/D/A from predicted_score instead of
    fabricating 0% probabilities.
    """
    probs = {
        'H': pct(pred.get('home_win_prob')),
        'D': pct(pred.get('draw_prob')),
        'A': pct(pred.get('away_win_prob')),
    }

    if all(probs[k] is not None for k in ('H', 'D', 'A')):
        return max(probs, key=probs.get), probs, 'probabilities'

    score = parse_score(pred.get('final_predicted_score'))
    if score is not None:
        return outcome_label(score[0], score[1]), None, 'predicted_score'

    return None, None, 'unavailable'


def latest_prediction(record):
    """
    Use the most recent archived rerun if one exists; otherwise canonical.

    `prediction` remains immutable audit history, while prediction_reruns records
    later pre-deadline model updates.
    """
    reruns = record.get('prediction_reruns')
    if isinstance(reruns, list) and reruns:
        for item in reversed(reruns):
            if isinstance(item, dict):
                return item, 'latest_rerun'

    pred = record.get('prediction')
    if isinstance(pred, dict):
        return pred, 'canonical'

    return None, None


def parse_score(score):
    if not isinstance(score, str) or '-' not in score:
        return None
    try:
        left, right = score.split('-', 1)
        return int(left.strip()), int(right.strip())
    except (TypeError, ValueError):
        return None


def round_or_none(value, digits=4):
    return round(value, digits) if value is not None else None


def poisson_pmf(k, lam):
    lam = max(0.0, float(lam))
    if k < 0:
        return 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def negative_binomial_pmf(k, mean_goal, alpha):
    """
    NB2 parameterisation:
        Var(Y) = mu + alpha * mu^2

    alpha -> 0 converges to Poisson. This matches the dispersion convention
    used by the fixture score engine closely enough for diagnostic marginals.
    """
    mu = max(0.0, float(mean_goal))
    alpha = max(0.0, float(alpha or 0.0))

    if alpha <= 1e-9 or mu <= 1e-12:
        return poisson_pmf(k, mu)

    r = 1.0 / alpha
    p = r / (r + mu)
    # log form is stable for fractional r.
    log_prob = (
        math.lgamma(k + r)
        - math.lgamma(r)
        - math.lgamma(k + 1)
        + r * math.log(p)
        + k * math.log(1.0 - p)
    )
    return math.exp(log_prob)


def goal_pmf(lam, alpha=None, max_goals=12):
    """
    Marginal goal PMF from archived pre-match lambda/dispersion.

    Older archived predictions may not contain NB dispersion. Those rows use
    Poisson for diagnostics rather than inventing a historical alpha.
    """
    lam = safe_float(lam, None)
    if lam is None:
        return None

    alpha = safe_float(alpha, 0.0)
    probs = [
        negative_binomial_pmf(k, lam, alpha)
        for k in range(max_goals + 1)
    ]

    # Keep the finite grid numerically well behaved. The omitted >max_goals tail
    # is tiny at PL-scale lambdas; fold it into the last bucket.
    total = sum(probs)
    if total < 1.0:
        probs[-1] += max(0.0, 1.0 - total)
    elif total > 0:
        probs = [p / total for p in probs]

    return probs


def score_matrix_probabilities(home_lam, away_lam, home_alpha=None, away_alpha=None, max_goals=12):
    home = goal_pmf(home_lam, home_alpha, max_goals=max_goals)
    away = goal_pmf(away_lam, away_alpha, max_goals=max_goals)
    if home is None or away is None:
        return None

    matrix = []
    for hg, hp in enumerate(home):
        for ag, ap in enumerate(away):
            matrix.append((hg, ag, hp * ap))

    total = sum(p for _, _, p in matrix)
    if total > 0:
        matrix = [(hg, ag, p / total) for hg, ag, p in matrix]
    return matrix


def brier_binary(probability, actual):
    p = pct(probability)
    if p is None:
        return None
    return (p - float(actual)) ** 2


def probability_of_total_over(matrix, line):
    if matrix is None:
        return None
    return sum(p for hg, ag, p in matrix if (hg + ag) > line)


def probability_of_margin_bucket(matrix, bucket):
    if matrix is None:
        return None

    total = 0.0
    for hg, ag, p in matrix:
        diff = abs(hg - ag)
        if bucket == 'draw' and diff == 0:
            total += p
        elif bucket == 'one_goal' and diff == 1:
            total += p
        elif bucket == 'two_goal' and diff == 2:
            total += p
        elif bucket == 'three_plus' and diff >= 3:
            total += p
    return total


def bucket_goal_count(goals):
    if goals <= 0:
        return '0'
    if goals == 1:
        return '1'
    if goals == 2:
        return '2'
    if goals == 3:
        return '3'
    return '4+'


def bucket_total_goals(total):
    if total <= 1:
        return '0-1'
    if total == 2:
        return '2'
    if total == 3:
        return '3'
    if total == 4:
        return '4'
    return '5+'


def source_xg_metrics(rows, home_key, away_key):
    home_errors = []
    away_errors = []
    total_errors = []
    margin_errors = []

    for r in rows:
        hg = r['actual_home_goals']
        ag = r['actual_away_goals']
        ph = safe_float(r.get(home_key), None)
        pa = safe_float(r.get(away_key), None)

        if ph is not None:
            home_errors.append(ph - hg)
        if pa is not None:
            away_errors.append(pa - ag)
        if ph is not None and pa is not None:
            total_errors.append((ph + pa) - (hg + ag))
            margin_errors.append((ph - pa) - (hg - ag))

    return {
        'sample_count': len(total_errors),
        'home_mae': round_or_none(mae(home_errors)),
        'home_bias_pred_minus_actual': round_or_none(mean(home_errors)),
        'away_mae': round_or_none(mae(away_errors)),
        'away_bias_pred_minus_actual': round_or_none(mean(away_errors)),
        'total_goals_mae': round_or_none(mae(total_errors)),
        'total_goals_bias_pred_minus_actual': round_or_none(mean(total_errors)),
        'goal_difference_mae': round_or_none(mae(margin_errors)),
        'goal_difference_bias_pred_minus_actual': round_or_none(mean(margin_errors)),
    }


def calibration_bucket_summary(items):
    """
    items: list[(predicted_probability, actual_0_or_1)]
    """
    if not items:
        return {
            'sample_count': 0,
            'mean_predicted_probability': None,
            'observed_rate': None,
            'calibration_gap_pred_minus_actual': None,
            'brier': None,
        }

    preds = [p for p, _ in items]
    actuals = [a for _, a in items]
    return {
        'sample_count': len(items),
        'mean_predicted_probability': round_or_none(mean(preds)),
        'observed_rate': round_or_none(mean(actuals)),
        'calibration_gap_pred_minus_actual': round_or_none(mean(preds) - mean(actuals)),
        'brier': round_or_none(mean([(p - a) ** 2 for p, a in items])),
    }


def build_advanced_metrics(rows):
    """
    Extra diagnostic-only calibration detail.

    No value produced here is fed back into fixture predictions. The purpose is
    to accumulate enough evidence to identify WHAT is persistently wrong before
    changing any locked coefficient.
    """
    if not rows:
        return {
            'representative_score': {},
            'goal_distribution': {},
            'totals': {},
            'margins': {},
            'favourite_calibration': {},
            'source_comparison': {},
        }

    # Representative-score diagnostics (selector itself, not xG mean).
    score_home_errors = []
    score_away_errors = []
    score_total_errors = []
    score_margin_errors = []

    # Distribution calibration.
    team_goal_actual = {k: 0 for k in ('0', '1', '2', '3', '4+')}
    team_goal_expected = {k: 0.0 for k in ('0', '1', '2', '3', '4+')}
    team_goal_samples = 0

    total_actual = {k: 0 for k in ('0-1', '2', '3', '4', '5+')}
    total_expected = {k: 0.0 for k in ('0-1', '2', '3', '4', '5+')}
    total_samples = 0

    over25 = []
    over35 = []
    margin_briers = {k: [] for k in ('draw', 'one_goal', 'two_goal', 'three_plus')}
    observed_margin = {k: 0 for k in ('draw', 'one_goal', 'two_goal', 'three_plus')}
    expected_margin = {k: 0.0 for k in ('draw', 'one_goal', 'two_goal', 'three_plus')}

    # Favourite calibration.
    favourite_buckets = {
        '40-50': [],
        '50-60': [],
        '60-70': [],
        '70+': [],
    }
    favourite_side = {'home': [], 'away': []}
    balanced = []

    for r in rows:
        hg = int(r['actual_home_goals'])
        ag = int(r['actual_away_goals'])

        # Representative score.
        pred_score = parse_score(r.get('predicted_score'))
        if pred_score is not None:
            sh, sa = pred_score
            score_home_errors.append(sh - hg)
            score_away_errors.append(sa - ag)
            score_total_errors.append((sh + sa) - (hg + ag))
            score_margin_errors.append((sh - sa) - (hg - ag))

        # Goal-distribution diagnostics from archived final lambdas.
        matrix = score_matrix_probabilities(
            r.get('predicted_home_xg'),
            r.get('predicted_away_xg'),
            r.get('home_goal_dispersion_alpha'),
            r.get('away_goal_dispersion_alpha'),
        )
        home_pmf = goal_pmf(
            r.get('predicted_home_xg'),
            r.get('home_goal_dispersion_alpha'),
        )
        away_pmf = goal_pmf(
            r.get('predicted_away_xg'),
            r.get('away_goal_dispersion_alpha'),
        )

        if home_pmf is not None and away_pmf is not None:
            for goals, pmf in ((hg, home_pmf), (ag, away_pmf)):
                team_goal_actual[bucket_goal_count(goals)] += 1
                team_goal_expected['0'] += pmf[0]
                team_goal_expected['1'] += pmf[1]
                team_goal_expected['2'] += pmf[2]
                team_goal_expected['3'] += pmf[3]
                team_goal_expected['4+'] += sum(pmf[4:])
                team_goal_samples += 1

        if matrix is not None:
            total = hg + ag
            total_actual[bucket_total_goals(total)] += 1
            for mh, ma, p in matrix:
                total_expected[bucket_total_goals(mh + ma)] += p
            total_samples += 1

            p_over25 = probability_of_total_over(matrix, 2.5)
            p_over35 = probability_of_total_over(matrix, 3.5)
            over25.append((p_over25, 1.0 if total >= 3 else 0.0))
            over35.append((p_over35, 1.0 if total >= 4 else 0.0))

            actual_diff = abs(hg - ag)
            actual_margin_bucket = (
                'draw' if actual_diff == 0
                else 'one_goal' if actual_diff == 1
                else 'two_goal' if actual_diff == 2
                else 'three_plus'
            )
            observed_margin[actual_margin_bucket] += 1

            for bucket in margin_briers:
                p_bucket = probability_of_margin_bucket(matrix, bucket)
                expected_margin[bucket] += p_bucket
                margin_briers[bucket].append(
                    (p_bucket - (1.0 if bucket == actual_margin_bucket else 0.0)) ** 2
                )

        # Favourite calibration from archived final 1X2 probabilities.
        probs = r.get('outcome_probs')
        if isinstance(probs, dict) and all(probs.get(k) is not None for k in ('H', 'D', 'A')):
            side = max(('H', 'D', 'A'), key=lambda k: probs[k])
            fav_prob = probs[side]
            actual = 1.0 if r['actual_outcome'] == side else 0.0

            # Draw favourites are rare; keep them in "balanced" rather than home/away.
            if side == 'D' or fav_prob < 0.40:
                balanced.append((fav_prob, actual))
            else:
                if fav_prob < 0.50:
                    band = '40-50'
                elif fav_prob < 0.60:
                    band = '50-60'
                elif fav_prob < 0.70:
                    band = '60-70'
                else:
                    band = '70+'
                favourite_buckets[band].append((fav_prob, actual))

                if side == 'H':
                    favourite_side['home'].append((fav_prob, actual))
                elif side == 'A':
                    favourite_side['away'].append((fav_prob, actual))

    # Convert goal buckets to comparable expected/actual rates.
    goal_distribution = {
        'team_goals': {
            'sample_count': team_goal_samples,
            'buckets': {},
        },
        'match_total_goals': {
            'sample_count': total_samples,
            'buckets': {},
        },
        'note': (
            'Expected bucket rates are reconstructed from archived final lambdas. '
            'If an archived row lacks dispersion alpha, Poisson is used for that '
            'historical diagnostic row rather than inventing an alpha.'
        ),
    }

    for bucket in team_goal_actual:
        goal_distribution['team_goals']['buckets'][bucket] = {
            'expected_rate': round_or_none(
                team_goal_expected[bucket] / team_goal_samples
                if team_goal_samples else None
            ),
            'actual_rate': round_or_none(
                team_goal_actual[bucket] / team_goal_samples
                if team_goal_samples else None
            ),
            'rate_gap_expected_minus_actual': round_or_none(
                (team_goal_expected[bucket] - team_goal_actual[bucket]) / team_goal_samples
                if team_goal_samples else None
            ),
            'actual_count': team_goal_actual[bucket],
        }

    for bucket in total_actual:
        goal_distribution['match_total_goals']['buckets'][bucket] = {
            'expected_rate': round_or_none(
                total_expected[bucket] / total_samples if total_samples else None
            ),
            'actual_rate': round_or_none(
                total_actual[bucket] / total_samples if total_samples else None
            ),
            'rate_gap_expected_minus_actual': round_or_none(
                (total_expected[bucket] - total_actual[bucket]) / total_samples
                if total_samples else None
            ),
            'actual_count': total_actual[bucket],
        }

    totals = {
        'over_2_5': calibration_bucket_summary(over25),
        'over_3_5': calibration_bucket_summary(over35),
    }

    margins = {
        'sample_count': total_samples,
        'buckets': {},
    }
    for bucket in margin_briers:
        margins['buckets'][bucket] = {
            'expected_rate': round_or_none(
                expected_margin[bucket] / total_samples if total_samples else None
            ),
            'actual_rate': round_or_none(
                observed_margin[bucket] / total_samples if total_samples else None
            ),
            'rate_gap_expected_minus_actual': round_or_none(
                (expected_margin[bucket] - observed_margin[bucket]) / total_samples
                if total_samples else None
            ),
            'brier': round_or_none(mean(margin_briers[bucket])),
            'actual_count': observed_margin[bucket],
        }

    favourite_calibration = {
        'probability_bands': {
            band: calibration_bucket_summary(items)
            for band, items in favourite_buckets.items()
        },
        'home_favourites': calibration_bucket_summary(favourite_side['home']),
        'away_favourites': calibration_bucket_summary(favourite_side['away']),
        'balanced_or_draw_favourite': calibration_bucket_summary(balanced),
        'note': (
            'Favourite bands audit calibration, not only winner hit-rate. '
            'A 60% favourite should win about 60% of comparable fixtures over a '
            'large sample; single-Gameweek deviations are noise.'
        ),
    }

    representative_score = {
        'sample_count': len(score_total_errors),
        'home_goal_mae': round_or_none(mae(score_home_errors)),
        'home_goal_bias_pred_minus_actual': round_or_none(mean(score_home_errors)),
        'away_goal_mae': round_or_none(mae(score_away_errors)),
        'away_goal_bias_pred_minus_actual': round_or_none(mean(score_away_errors)),
        'total_goals_mae': round_or_none(mae(score_total_errors)),
        'total_goals_bias_pred_minus_actual': round_or_none(mean(score_total_errors)),
        'goal_difference_mae': round_or_none(mae(score_margin_errors)),
        'goal_difference_bias_pred_minus_actual': round_or_none(mean(score_margin_errors)),
        'note': (
            'Representative-score errors evaluate the displayed headline score. '
            'They are separate from lambda/xG calibration and remain diagnostic.'
        ),
    }

    source_comparison = {
        'final_blended': source_xg_metrics(
            rows, 'predicted_home_xg', 'predicted_away_xg'
        ),
        'market_only': source_xg_metrics(
            rows, 'market_home_xg', 'market_away_xg'
        ),
        'independent_model': source_xg_metrics(
            rows, 'independent_home_xg', 'independent_away_xg'
        ),
        'note': (
            'Compare only rows where each source existed pre-kickoff. '
            'This helps determine whether the independent model adds value over '
            'the market before any market/model weight is reconsidered.'
        ),
    }

    return {
        'representative_score': representative_score,
        'goal_distribution': goal_distribution,
        'totals': totals,
        'margins': margins,
        'favourite_calibration': favourite_calibration,
        'source_comparison': source_comparison,
    }



def build_metrics(rows):
    if not rows:
        return {
            'fixture_count': 0,
            'xg': {},
            'goals': {},
            'outcomes': {},
            'clean_sheets': {},
            'exact_score': {},
            'advanced': build_advanced_metrics([]),
        }

    home_errors = []
    away_errors = []
    total_errors = []
    margin_errors = []
    brier_1x2 = []
    home_cs_brier = []
    away_cs_brier = []

    result_rows = 0
    correct_outcomes = 0
    exact_hits = 0

    for r in rows:
        hg = r['actual_home_goals']
        ag = r['actual_away_goals']
        ph = r.get('predicted_home_xg')
        pa = r.get('predicted_away_xg')

        if ph is not None:
            home_errors.append(ph - hg)
        if pa is not None:
            away_errors.append(pa - ag)
        if ph is not None and pa is not None:
            total_errors.append((ph + pa) - (hg + ag))
            margin_errors.append((ph - pa) - (hg - ag))

        actual_outcome = r['actual_outcome']
        pred_outcome = r.get('predicted_outcome')

        if pred_outcome is not None:
            result_rows += 1
            if pred_outcome == actual_outcome:
                correct_outcomes += 1

        probs = r.get('outcome_probs')
        if isinstance(probs, dict) and all(
            probs.get(k) is not None for k in ('H', 'D', 'A')
        ):
            target = {
                'H': 1.0 if actual_outcome == 'H' else 0.0,
                'D': 1.0 if actual_outcome == 'D' else 0.0,
                'A': 1.0 if actual_outcome == 'A' else 0.0,
            }
            brier_1x2.append(
                sum((probs[k] - target[k]) ** 2 for k in ('H', 'D', 'A'))
            )

        home_cs_prob = r.get('home_cs_prob')
        away_cs_prob = r.get('away_cs_prob')

        if home_cs_prob is not None:
            actual_home_cs = 1.0 if ag == 0 else 0.0
            home_cs_brier.append((home_cs_prob - actual_home_cs) ** 2)

        if away_cs_prob is not None:
            actual_away_cs = 1.0 if hg == 0 else 0.0
            away_cs_brier.append((away_cs_prob - actual_away_cs) ** 2)

        if r.get('exact_score_hit'):
            exact_hits += 1

    return {
        'fixture_count': len(rows),

        'xg': {
            'home_sample_count': len(home_errors),
            'home_mae': round_or_none(mae(home_errors)),
            'home_rmse': round_or_none(rmse(home_errors)),
            'home_bias_pred_minus_actual': round_or_none(mean(home_errors)),

            'away_sample_count': len(away_errors),
            'away_mae': round_or_none(mae(away_errors)),
            'away_rmse': round_or_none(rmse(away_errors)),
            'away_bias_pred_minus_actual': round_or_none(mean(away_errors)),
        },

        'goals': {
            'sample_count': len(total_errors),
            'total_goals_mae': round_or_none(mae(total_errors)),
            'total_goals_rmse': round_or_none(rmse(total_errors)),
            'total_goals_bias_pred_minus_actual': round_or_none(mean(total_errors)),
            'goal_difference_mae': round_or_none(mae(margin_errors)),
            'goal_difference_rmse': round_or_none(rmse(margin_errors)),
            'goal_difference_bias_pred_minus_actual': round_or_none(mean(margin_errors)),
        },

        'outcomes': {
            'result_sample_count': result_rows,
            'correct_result_count': correct_outcomes,
            'result_accuracy': (
                round(correct_outcomes / result_rows, 4)
                if result_rows else None
            ),
            'brier_sample_count': len(brier_1x2),
            'multiclass_brier_score': round_or_none(mean(brier_1x2)),
        },

        'clean_sheets': {
            'home_cs_sample_count': len(home_cs_brier),
            'home_cs_brier': round_or_none(mean(home_cs_brier)),
            'away_cs_sample_count': len(away_cs_brier),
            'away_cs_brier': round_or_none(mean(away_cs_brier)),
            'combined_cs_sample_count': len(home_cs_brier) + len(away_cs_brier),
            'combined_cs_brier': round_or_none(
                mean(home_cs_brier + away_cs_brier)
            ),
        },

        'exact_score': {
            'sample_count': len(rows),
            'hits': exact_hits,
            'hit_rate': round(exact_hits / len(rows), 4),
            'note': (
                'Exact score is audit-only; do not tune the model to maximize '
                'exact-score hits.'
            ),
        },

        'advanced': build_advanced_metrics(rows),
    }


def readiness(completed_fixture_count):
    """
    Conservative readiness guidance. The file remains diagnostic-only in Step 6.
    """
    if completed_fixture_count < 40:
        stage = 'COLLECT_ONLY'
    elif completed_fixture_count < 80:
        stage = 'BOUNDED_CALIBRATION_CANDIDATE'
    else:
        stage = 'WEIGHT_REVIEW_READY'

    return {
        'stage': stage,
        'completed_fixtures': completed_fixture_count,
        'automatic_adjustments_enabled': False,
        'guidance': (
            'Use current metrics to diagnose persistent bias. Do not retune locked '
            'fixture weights from a small sample or from exact-score misses.'
        ),
    }



def progressive_max_deviation(sample_count):
    n = max(0, int(sample_count or 0))
    if n < PROGRESSIVE_MIN_XG_FIXTURES:
        return 0.0
    blocks = n // 10
    return min(
        PROGRESSIVE_MAX_FACTOR_DEVIATION,
        PROGRESSIVE_BASE_MAX_DEVIATION
        + PROGRESSIVE_PER_10_FIXTURES_DEVIATION * blocks,
    )


def bounded_progressive_factor(mean_predicted, mean_actual, sample_count):
    pred = safe_float(mean_predicted, None)
    actual = safe_float(mean_actual, None)
    n = max(0, int(sample_count or 0))
    max_dev = progressive_max_deviation(n)

    if (
        not PROGRESSIVE_FIXTURE_CALIBRATION_ENABLED
        or n < PROGRESSIVE_MIN_XG_FIXTURES
        or pred is None
        or actual is None
        or pred <= 0.05
    ):
        return {
            'factor': 1.0,
            'candidate_ratio': None if pred is None or actual is None or pred <= 0 else round(actual / pred, 4),
            'shrunken_ratio': 1.0,
            'max_deviation': round(max_dev, 4),
            'sample_count': n,
            'active': False,
        }

    candidate = actual / pred
    authority = n / (n + PROGRESSIVE_RATIO_SHRINK_FIXTURES)
    shrunken = 1.0 + authority * (candidate - 1.0)
    factor = max(1.0 - max_dev, min(1.0 + max_dev, shrunken))

    return {
        'factor': round(factor, 4),
        'candidate_ratio': round(candidate, 4),
        'shrunken_ratio': round(shrunken, 4),
        'max_deviation': round(max_dev, 4),
        'sample_count': n,
        'authority': round(authority, 4),
        'active': True,
    }


def build_progressive_fixture_calibration(rows):
    xg_rows = [
        r for r in rows
        if safe_float(r.get('predicted_home_xg'), None) is not None
        and safe_float(r.get('predicted_away_xg'), None) is not None
    ]

    n = len(xg_rows)
    mean_pred_h = mean([r.get('predicted_home_xg') for r in xg_rows])
    mean_pred_a = mean([r.get('predicted_away_xg') for r in xg_rows])
    mean_actual_h = mean([r.get('actual_home_goals') for r in xg_rows])
    mean_actual_a = mean([r.get('actual_away_goals') for r in xg_rows])

    return {
        'version': 'fixture_progressive_lambda_v1',
        'enabled': PROGRESSIVE_FIXTURE_CALIBRATION_ENABLED,
        'scope': 'population_level_home_away_lambda',
        'changes_structural_weights': False,
        'player_specific': False,
        'team_specific': False,
        'fixture_specific': False,
        'xg_fixture_sample_count': n,
        'gameweeks_with_xg': sorted({
            int(r.get('gameweek'))
            for r in xg_rows
            if r.get('gameweek') is not None
        }),
        'home_lambda': {
            **bounded_progressive_factor(mean_pred_h, mean_actual_h, n),
            'mean_predicted': round_or_none(mean_pred_h),
            'mean_actual': round_or_none(mean_actual_h),
        },
        'away_lambda': {
            **bounded_progressive_factor(mean_pred_a, mean_actual_a, n),
            'mean_predicted': round_or_none(mean_pred_a),
            'mean_actual': round_or_none(mean_actual_a),
        },
        'guidance': (
            'Applied only to the next fixture prediction after completed historical '
            'results are audited. Generic, shrunk and bounded; structural weights stay locked.'
        ),
    }


def build_fixture_calibration_impact(rows):
    eligible = [
        r for r in rows
        if safe_float(r.get('raw_predicted_home_xg'), None) is not None
        and safe_float(r.get('raw_predicted_away_xg'), None) is not None
        and safe_float(r.get('predicted_home_xg'), None) is not None
        and safe_float(r.get('predicted_away_xg'), None) is not None
    ]
    if not eligible:
        return {
            'sample_count': 0,
            'note': 'No archived raw-vs-calibrated fixture predictions are available yet.'
        }

    def _metrics(hk, ak):
        eh, ea, et, ed = [], [], [], []
        for r in eligible:
            ph = float(r[hk])
            pa = float(r[ak])
            hg = float(r['actual_home_goals'])
            ag = float(r['actual_away_goals'])
            eh.append(ph - hg)
            ea.append(pa - ag)
            et.append((ph + pa) - (hg + ag))
            ed.append((ph - pa) - (hg - ag))
        return {
            'home_mae': round_or_none(mae(eh)),
            'away_mae': round_or_none(mae(ea)),
            'total_goals_mae': round_or_none(mae(et)),
            'goal_difference_mae': round_or_none(mae(ed)),
            'home_bias': round_or_none(mean(eh)),
            'away_bias': round_or_none(mean(ea)),
        }

    raw = _metrics('raw_predicted_home_xg', 'raw_predicted_away_xg')
    calibrated = _metrics('predicted_home_xg', 'predicted_away_xg')
    return {
        'sample_count': len(eligible),
        'raw': raw,
        'calibrated': calibrated,
        'change': {
            'total_goals_mae_delta': round_or_none(
                calibrated['total_goals_mae'] - raw['total_goals_mae']
            ),
            'goal_difference_mae_delta': round_or_none(
                calibrated['goal_difference_mae'] - raw['goal_difference_mae']
            ),
        },
        'note': 'Negative MAE delta means progressive fixture calibration improved the archived prediction.'
    }



def main():
    if not os.path.exists(HISTORY_FILE):
        raise FileNotFoundError(f'Missing {HISTORY_FILE}')

    with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
        history = json.load(f)

    try:
        official_results = fetch_official_completed_results()
        print(f"[Official FPL API] Loaded {len(official_results)} completed/provisional results.")
    except Exception as exc:
        official_results = {}
        print(f"[Warning] Could not fetch official FPL results: {exc}")
        print('[Warning] Falling back to actual blocks already archived locally.')

    rows = []
    by_gw = {}
    skipped_no_actual = 0
    skipped_no_prediction = 0

    for gw_key, gw_store in history.items():
        if not isinstance(gw_store, dict):
            continue

        gw_rows = []

        for fixture_key, record in gw_store.items():
            if not isinstance(record, dict):
                continue

            # ACTUAL RESULT — OFFICIAL API FIRST, LOCAL ARCHIVE FALLBACK
            try:
                gw_int = int(gw_key)
            except (TypeError, ValueError):
                gw_int = None

            home_archived = record.get('home_team')
            away_archived = record.get('away_team')

            api_key = None
            if gw_int is not None and home_archived and away_archived:
                api_key = (
                    gw_int,
                    normalise_team_name(home_archived),
                    normalise_team_name(away_archived),
                )

            actual = official_results.get(api_key) if api_key else None
            actual_source = 'official_fpl_api' if actual is not None else None

            if actual is None:
                local_actual = record.get('actual')
                if isinstance(local_actual, dict):
                    local_finished = bool(local_actual.get('finished', False))
                    local_provisional = bool(local_actual.get('finished_provisional', False))
                    local_started = bool(local_actual.get('started', False))
                    local_mins = safe_float(local_actual.get('minutes'), 0.0)
                    local_has_score = (
                        local_actual.get('home_goals') is not None
                        and local_actual.get('away_goals') is not None
                    )
                    if local_has_score and (
                        local_finished
                        or local_provisional
                        or (local_started and local_mins >= 90.0)
                    ):
                        actual = local_actual
                        actual_source = 'local_fixture_history'

            if not isinstance(actual, dict):
                skipped_no_actual += 1
                continue

            hg = actual.get('home_goals')
            ag = actual.get('away_goals')
            if hg is None or ag is None:
                skipped_no_actual += 1
                continue

            try:
                hg = int(hg)
                ag = int(ag)
            except (TypeError, ValueError):
                skipped_no_actual += 1
                continue

            pred, snapshot_source = latest_prediction(record)
            if not isinstance(pred, dict):
                skipped_no_prediction += 1
                continue

            ph = safe_float(pred.get('predicted_home_xg'))
            pa = safe_float(pred.get('predicted_away_xg'))
            pred_outcome, probs, outcome_prediction_source = predicted_outcome(pred)
            actual_outcome = outcome_label(hg, ag)

            score_tuple = parse_score(pred.get('final_predicted_score'))
            exact_hit = bool(score_tuple == (hg, ag)) if score_tuple else False

            row = {
                'gameweek': int(actual.get('event') or gw_key),
                'fixture_key': fixture_key,
                'home_team': actual.get('home_team') or record.get('home_team'),
                'away_team': actual.get('away_team') or record.get('away_team'),
                'prediction_snapshot_source': snapshot_source,
                'actual_result_source': actual_source,
                'predicted_home_xg': ph,
                'predicted_away_xg': pa,
                'raw_predicted_home_xg': safe_float(pred.get('raw_predicted_home_xg'), None),
                'raw_predicted_away_xg': safe_float(pred.get('raw_predicted_away_xg'), None),
                'fixture_calibration_home_factor': safe_float(pred.get('fixture_calibration_home_factor'), 1.0),
                'fixture_calibration_away_factor': safe_float(pred.get('fixture_calibration_away_factor'), 1.0),
                'predicted_score': pred.get('final_predicted_score'),
                'actual_home_goals': hg,
                'actual_away_goals': ag,
                'actual_score': f'{hg}-{ag}',
                'predicted_outcome': pred_outcome,
                'predicted_outcome_source': outcome_prediction_source,
                'actual_outcome': actual_outcome,
                'outcome_correct': pred_outcome == actual_outcome,
                'outcome_probs': probs,
                'home_cs_prob': pct(pred.get('home_cs_prob')),
                'away_cs_prob': pct(pred.get('away_cs_prob')),
                'exact_score_hit': exact_hit,
                'market_home_xg': safe_float(pred.get('market_lam_h')),
                'market_away_xg': safe_float(pred.get('market_lam_a')),
                'independent_home_xg': safe_float(pred.get('independent_lam_h')),
                'independent_away_xg': safe_float(pred.get('independent_lam_a')),
                'home_goal_dispersion_alpha': safe_float(
                    pred.get('home_goal_dispersion_alpha'), None
                ),
                'away_goal_dispersion_alpha': safe_float(
                    pred.get('away_goal_dispersion_alpha'), None
                ),
                'market_home_win_prob': pct(pred.get('market_home_win_prob')),
                'market_draw_prob': pct(pred.get('market_draw_prob')),
                'market_away_win_prob': pct(pred.get('market_away_win_prob')),
                'live_team_form_matches_used': pred.get('live_team_form_matches_used'),
                'live_home_weight': pred.get('live_home_weight'),
                'live_away_weight': pred.get('live_away_weight'),
            }

            rows.append(row)
            gw_rows.append(row)

        if gw_rows:
            by_gw[str(gw_key)] = {
                'metrics': build_metrics(gw_rows),
                'fixtures': gw_rows,
            }

    rows.sort(key=lambda r: (r['gameweek'], r['home_team'] or '', r['away_team'] or ''))

    output = {
        'version': 'step6_fixture_diagnostic_v4',
        'saved_at_utc': datetime.now(timezone.utc).isoformat(),
        'policy': {
            'mode': 'DIAGNOSTIC_ONLY',
            'changes_predictions': False,
            'changes_locked_fixture_weights': False,
            'player_specific_adjustments': False,
            'team_specific_adjustments': False,
            'automatic_adjustments_enabled': True,
            'structural_weight_adjustments_enabled': False,
            'progressive_lambda_calibration_enabled': True,
            'advanced_distribution_diagnostics': True,
            'source_comparison_enabled': True,
            'representative_score_diagnostics': True,
        },
        'coverage': {
            'completed_fixture_predictions_evaluated': len(rows),
            'skipped_without_completed_actual': skipped_no_actual,
            'skipped_without_prediction': skipped_no_prediction,
            'gameweeks_evaluated': sorted({r['gameweek'] for r in rows}),
            'official_fpl_results_available': len(official_results),
            'actual_result_sources': {
                'official_fpl_api': sum(1 for r in rows if r.get('actual_result_source') == 'official_fpl_api'),
                'local_fixture_history': sum(1 for r in rows if r.get('actual_result_source') == 'local_fixture_history'),
            },
        },
        'season_to_date': build_metrics(rows),
        'progressive_calibration': build_progressive_fixture_calibration(rows),
        'calibration_impact': build_fixture_calibration_impact(rows),
        'readiness': readiness(len(rows)),
        'per_gameweek': by_gw,
    }

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print('=' * 70)
    print('Fixture calibration diagnostic complete')
    print(f"Evaluated completed fixtures: {len(rows)}")
    print(f"Gameweeks: {output['coverage']['gameweeks_evaluated']}")
    print(f"Readiness: {output['readiness']['stage']}")

    st = output['season_to_date']
    if len(rows):
        result_acc = st['outcomes'].get('result_accuracy')
        brier = st['outcomes'].get('multiclass_brier_score')
        total_mae = st['goals'].get('total_goals_mae')
        diff_mae = st['goals'].get('goal_difference_mae')
        exact_rate = st['exact_score'].get('hit_rate')

        print(
            f"Result accuracy: {result_acc:.1%}"
            if result_acc is not None
            else "Result accuracy: unavailable"
        )
        print(
            f"1X2 Brier: {brier}"
            if brier is not None
            else "1X2 Brier: unavailable (legacy archive has no probabilities)"
        )
        print(
            f"Total-goal MAE: {total_mae}"
            if total_mae is not None
            else "Total-goal MAE: unavailable (legacy archive has no xG)"
        )
        print(
            f"Goal-difference MAE: {diff_mae}"
            if diff_mae is not None
            else "Goal-difference MAE: unavailable (legacy archive has no xG)"
        )
        print(f"Exact-score hit rate: {exact_rate:.1%}")

        advanced = st.get('advanced', {})
        rep = advanced.get('representative_score', {})
        sources = advanced.get('source_comparison', {})
        dist = advanced.get('goal_distribution', {})
        totals = advanced.get('totals', {})

        rep_total_mae = rep.get('total_goals_mae')
        rep_margin_mae = rep.get('goal_difference_mae')
        if rep_total_mae is not None:
            print(f"Representative-score total-goal MAE: {rep_total_mae}")
        if rep_margin_mae is not None:
            print(f"Representative-score goal-difference MAE: {rep_margin_mae}")

        market_mae = sources.get('market_only', {}).get('total_goals_mae')
        independent_mae = sources.get('independent_model', {}).get('total_goals_mae')
        final_mae = sources.get('final_blended', {}).get('total_goals_mae')
        print(
            "Source total-goal MAE | "
            f"Market: {market_mae} | Independent: {independent_mae} | Final: {final_mae}"
        )

        over25_brier = totals.get('over_2_5', {}).get('brier')
        over35_brier = totals.get('over_3_5', {}).get('brier')
        print(f"Totals Brier | O2.5: {over25_brier} | O3.5: {over35_brier}")

        team_buckets = dist.get('team_goals', {}).get('buckets', {})
        if team_buckets:
            zero_gap = team_buckets.get('0', {}).get('rate_gap_expected_minus_actual')
            four_gap = team_buckets.get('4+', {}).get('rate_gap_expected_minus_actual')
            print(
                "Goal-distribution gaps (expected - actual) | "
                f"0 goals: {zero_gap} | 4+ goals: {four_gap}"
            )

    progressive = output.get('progressive_calibration', {})
    home_cal = progressive.get('home_lambda', {})
    away_cal = progressive.get('away_lambda', {})
    print(
        "Progressive fixture calibration | "
        f"Home λ ×{home_cal.get('factor', 1.0):.4f} | "
        f"Away λ ×{away_cal.get('factor', 1.0):.4f} | "
        f"xG fixtures: {progressive.get('xg_fixture_sample_count', 0)}"
    )

    impact = output.get('calibration_impact', {})
    if impact.get('sample_count', 0):
        change = impact.get('change', {})
        print(
            "Fixture calibration validation | "
            f"Total-goal MAE Δ: {change.get('total_goals_mae_delta')} | "
            f"Goal-diff MAE Δ: {change.get('goal_difference_mae_delta')}"
        )

    print(f'Saved: {OUTPUT_FILE}')
    print('=' * 70)


if __name__ == '__main__':
    main()
