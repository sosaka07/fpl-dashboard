"""Evaluate fixture predictions against completed historical matches.

This stage is calibration/audit infrastructure. It must use only completed
fixtures and must not introduce target leakage into the current Gameweek."""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text

# ==============================================================================
# STEP 6 — FIXTURE MODEL CALIBRATION / AUDIT
# ==============================================================================
# PURPOSE
# -------
# Compare archived pre-match fixture predictions against official completed
# Premier League scorelines stored in fixture_prediction_history.json.
#
# This file is a GUARDED SELF-CALIBRATION stage. It may update bounded
# population-level calibration values consumed by predict_fixtures.py, while
# structural architecture/weights remain locked unless a dedicated evidence gate
# explicitly promotes them.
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
import argparse
from utils.prediction_archive import select_fixture_snapshot, recover_fixture_diagnostics
from datetime import datetime, timezone
from utils.common import safe_float

HISTORY_FILE = 'fixture_prediction_history.json'
OUTPUT_FILE = 'fixture_model_calibration.json'
CALIBRATION_HISTORY_FILE = 'fixture_calibration_history.json'
FPL_BOOTSTRAP_URL = 'https://fantasy.premierleague.com/api/bootstrap-static/'
FPL_FIXTURES_URL = 'https://fantasy.premierleague.com/api/fixtures/'


# ==============================================================================
# PROGRESSIVE FIXTURE CALIBRATION
# ==============================================================================
PROGRESSIVE_FIXTURE_CALIBRATION_ENABLED = True
PROGRESSIVE_MIN_XG_FIXTURES = 10
PROGRESSIVE_MAX_FACTOR_DEVIATION = 0.10
PROGRESSIVE_BASE_MAX_DEVIATION = 0.01
PROGRESSIVE_PER_10_FIXTURES_DEVIATION = 0.01
PROGRESSIVE_RATIO_SHRINK_FIXTURES = 20.0

# ------------------------------------------------------------------------------
# SELF-CALIBRATING 1X2 PROBABILITY LAYER
# ------------------------------------------------------------------------------
# This layer is deliberately conservative. It learns only population-level
# H/D/A calibration bias from completed fixtures, applies heavy shrinkage, and
# is bounded so one early-season run cannot rewrite the fixture architecture.
# It activates only after the first serious 40-fixture season milestone AND at
# least 30 fixtures with full archived H/D/A probabilities.
OUTCOME_SELF_CALIBRATION_ENABLED = True
OUTCOME_MIN_COMPLETED_FIXTURES = 40
OUTCOME_MIN_PROB_FIXTURES = 30
OUTCOME_RATIO_SHRINK_FIXTURES = 40.0
OUTCOME_BASE_MAX_DEVIATION = 0.10
OUTCOME_PER_20_FIXTURES_DEVIATION = 0.01
OUTCOME_MAX_FACTOR_DEVIATION = 0.15

# Adaptive analytical-vs-Monte-Carlo source weighting. This begins only after
# enough fixtures have archived both source probability vectors. Until then the
# existing 55/45 model blend remains untouched.
SOURCE_WEIGHT_SELF_CALIBRATION_ENABLED = True
SOURCE_WEIGHT_MIN_FIXTURES = 40
SOURCE_WEIGHT_BASE_ANALYTIC = 0.55
SOURCE_WEIGHT_MIN_ANALYTIC = 0.40
SOURCE_WEIGHT_MAX_ANALYTIC = 0.70
SOURCE_WEIGHT_GRID_STEP = 0.025
SOURCE_WEIGHT_SHRINK_FIXTURES = 80.0
SOURCE_WEIGHT_MAX_MOVE_AT_MIN_SAMPLE = 0.05
SOURCE_WEIGHT_MAX_MOVE_MATURE = 0.15

# Self-calibrating market-gating layer.
MARKET_GATE_SELF_CALIBRATION_ENABLED = True
MARKET_GATE_MIN_COMPLETED_FIXTURES = 40
MARKET_GATE_MIN_TOTAL_SAMPLES = 24
MARKET_GATE_MIN_REGIME_SAMPLES = 8
MARKET_GATE_SHRINK_FIXTURES = 60.0
MARKET_GATE_GRID_STEP = 0.025
MARKET_GATE_MAX_MOVE_AT_MIN_SAMPLE = 0.05
MARKET_GATE_MAX_MOVE_MATURE = 0.15
MARKET_GATE_BASE_WEIGHTS = {
    'aligned_full_market': 0.40,
    'form_neutral_reduced_market': 0.20,
    'conflict_market_removed': 0.00,
}
MARKET_GATE_WEIGHT_BOUNDS = {
    'aligned_full_market': (0.20, 0.55),
    'form_neutral_reduced_market': (0.05, 0.35),
    'conflict_market_removed': (0.00, 0.15),
}

# Self-calibrating goal-distribution/totals layer.
# This changes only dispersion shape, not expected-goal means.
TOTALS_DISPERSION_SELF_CALIBRATION_ENABLED = True
TOTALS_DISPERSION_MIN_COMPLETED_FIXTURES = 40
TOTALS_DISPERSION_MIN_SAMPLES = 30
TOTALS_DISPERSION_SHRINK_FIXTURES = 80.0
TOTALS_DISPERSION_GRID_MIN = 0.70
TOTALS_DISPERSION_GRID_MAX = 1.30
TOTALS_DISPERSION_GRID_STEP = 0.05
TOTALS_DISPERSION_MAX_MOVE_AT_MIN_SAMPLE = 0.10
TOTALS_DISPERSION_MAX_MOVE_MATURE = 0.30
TOTALS_DISPERSION_CS_BRIER_TOLERANCE = 0.0025

# Self-calibrating clean-sheet probability layer.
# Conservative because these probabilities feed DEF/GKP player xP.
CLEAN_SHEET_SELF_CALIBRATION_ENABLED = True
CLEAN_SHEET_MIN_COMPLETED_FIXTURES = 40
CLEAN_SHEET_MIN_SIDE_SAMPLES = 30
CLEAN_SHEET_RATIO_SHRINK_SAMPLES = 80.0
CLEAN_SHEET_BASE_MAX_FACTOR_DEVIATION = 0.05
CLEAN_SHEET_MAX_FACTOR_DEVIATION = 0.15

# Confidence calibration affects only displayed/archived outcome confidence.
# It does NOT change H/D/A probabilities, selected outcome, score matrix or xG.
CONFIDENCE_SELF_CALIBRATION_ENABLED = True
CONFIDENCE_MIN_COMPLETED_FIXTURES = 40
CONFIDENCE_MIN_SAMPLES = 30
CONFIDENCE_SHRINK_SAMPLES = 80.0
CONFIDENCE_GRID_MIN_SCALE = 0.55
CONFIDENCE_GRID_MAX_SCALE = 1.20
CONFIDENCE_GRID_STEP = 0.025
CONFIDENCE_MAX_MOVE_AT_MIN_SAMPLE = 0.10
CONFIDENCE_MAX_MOVE_MATURE = 0.30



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


def latest_prediction(record, actual=None):
    """Select only a timestamp-verified forecast strictly before its kickoff."""
    return select_fixture_snapshot(record, actual)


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
        # [KEYWORD: ARCHIVED_JOINT_DISTRIBUTION_DIAGNOSTICS]
        # New forecasts archive their true grid; do not approximate them with
        # independent Poisson marginals and discard learned low-score dependence.
        joint = r.get('fixture_joint_score_grid')
        if isinstance(joint,list) and joint and all(isinstance(line,list) and len(line)==len(joint) for line in joint):
            matrix = [(h,a,float(p)) for h,line in enumerate(joint) for a,p in enumerate(line)]
            home_pmf = [sum(line) for line in joint]
            away_pmf = [sum(line[a] for line in joint) for a in range(len(joint))]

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
    Conservative readiness guidance for guarded automatic calibration.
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
        'automatic_adjustments_enabled': completed_fixture_count >= 40,
        'guidance': (
            'Population-level calibration may update automatically once evidence gates '
            'are met. Structural architecture/weights remain locked.'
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


def outcome_progressive_max_deviation(prob_sample_count):
    """Bound the learned H/D/A correction more tightly in small samples."""
    n = max(0, int(prob_sample_count or 0))
    if n < OUTCOME_MIN_PROB_FIXTURES:
        return 0.0
    extra_blocks = max(0, (n - OUTCOME_MIN_PROB_FIXTURES) // 20)
    return min(
        OUTCOME_MAX_FACTOR_DEVIATION,
        OUTCOME_BASE_MAX_DEVIATION
        + OUTCOME_PER_20_FIXTURES_DEVIATION * extra_blocks,
    )


def _normalise_probability_dict(probs):
    values = [max(0.0, safe_float(probs.get(k), 0.0)) for k in ('H', 'D', 'A')]
    total = sum(values)
    if total <= 0:
        return {'H': 1.0 / 3.0, 'D': 1.0 / 3.0, 'A': 1.0 / 3.0}
    return {k: values[i] / total for i, k in enumerate(('H', 'D', 'A'))}


def _apply_outcome_factors(probs, factors):
    base = _normalise_probability_dict(probs)
    adjusted = {
        k: base[k] * max(0.01, safe_float(factors.get(k), 1.0))
        for k in ('H', 'D', 'A')
    }
    return _normalise_probability_dict(adjusted)


def _multiclass_brier(probs, actual_outcome):
    target = {k: 1.0 if actual_outcome == k else 0.0 for k in ('H', 'D', 'A')}
    return sum((probs[k] - target[k]) ** 2 for k in ('H', 'D', 'A'))


def _source_probability_dict(row, prefix):
    values = {
        'H': row.get(f'{prefix}_home_win_prob'),
        'D': row.get(f'{prefix}_draw_prob'),
        'A': row.get(f'{prefix}_away_win_prob'),
    }
    if not all(values[k] is not None for k in ('H', 'D', 'A')):
        return None
    return _normalise_probability_dict(values)


def _fit_source_weight_calibration(rows):
    """
    Learn the analytical/MC blend only from fixtures that archived BOTH source
    distributions. Existing historical rows without these fields are ignored.
    """
    eligible = []
    for r in rows:
        analytic = _source_probability_dict(r, 'analytic')
        mc = _source_probability_dict(r, 'monte_carlo')
        if analytic is None or mc is None or r.get('actual_outcome') not in ('H', 'D', 'A'):
            continue
        eligible.append((r, analytic, mc))

    n = len(eligible)
    baseline_weight = SOURCE_WEIGHT_BASE_ANALYTIC

    def score_weight(analytic_weight):
        scores = []
        correct = 0
        for r, analytic, mc in eligible:
            probs = {
                k: analytic_weight * analytic[k] + (1.0 - analytic_weight) * mc[k]
                for k in ('H', 'D', 'A')
            }
            probs = _normalise_probability_dict(probs)
            scores.append(_multiclass_brier(probs, r['actual_outcome']))
            if max(probs, key=probs.get) == r['actual_outcome']:
                correct += 1
        return mean(scores), (correct / n if n else None)

    baseline_brier, baseline_accuracy = score_weight(baseline_weight)

    grid = []
    w = SOURCE_WEIGHT_MIN_ANALYTIC
    while w <= SOURCE_WEIGHT_MAX_ANALYTIC + 1e-9:
        brier, accuracy = score_weight(w)
        if brier is not None:
            grid.append((w, brier, accuracy))
        w += SOURCE_WEIGHT_GRID_STEP

    best = min(grid, key=lambda x: x[1]) if grid else (baseline_weight, baseline_brier, baseline_accuracy)
    raw_best_weight = best[0]

    authority = n / (n + SOURCE_WEIGHT_SHRINK_FIXTURES) if n else 0.0
    shrunk_weight = baseline_weight + authority * (raw_best_weight - baseline_weight)

    if n < SOURCE_WEIGHT_MIN_FIXTURES:
        max_move = 0.0
    else:
        maturity = min(1.0, (n - SOURCE_WEIGHT_MIN_FIXTURES) / 120.0)
        max_move = (
            SOURCE_WEIGHT_MAX_MOVE_AT_MIN_SAMPLE
            + maturity * (SOURCE_WEIGHT_MAX_MOVE_MATURE - SOURCE_WEIGHT_MAX_MOVE_AT_MIN_SAMPLE)
        )

    candidate_weight = max(
        baseline_weight - max_move,
        min(baseline_weight + max_move, shrunk_weight),
    )
    candidate_brier, candidate_accuracy = score_weight(candidate_weight)

    active = bool(
        SOURCE_WEIGHT_SELF_CALIBRATION_ENABLED
        and n >= SOURCE_WEIGHT_MIN_FIXTURES
        and candidate_brier is not None
        and baseline_brier is not None
        and candidate_brier < baseline_brier - 0.001
    )

    applied_analytic = candidate_weight if active else baseline_weight
    applied_mc = 1.0 - applied_analytic

    return {
        'version': 'fixture_source_weight_self_calibration_v1',
        'enabled': SOURCE_WEIGHT_SELF_CALIBRATION_ENABLED,
        'active': active,
        'sample_count': n,
        'minimum_sample_count': SOURCE_WEIGHT_MIN_FIXTURES,
        'baseline_analytic_weight': baseline_weight,
        'baseline_monte_carlo_weight': 1.0 - baseline_weight,
        'raw_best_analytic_weight': round(raw_best_weight, 4),
        'authority': round(authority, 4),
        'max_allowed_move': round(max_move, 4),
        'candidate_analytic_weight': round(candidate_weight, 4),
        'candidate_monte_carlo_weight': round(1.0 - candidate_weight, 4),
        'applied_analytic_weight': round(applied_analytic, 4),
        'applied_monte_carlo_weight': round(applied_mc, 4),
        'validation': {
            'metric': 'multiclass_brier',
            'baseline_brier': round_or_none(baseline_brier),
            'candidate_brier': round_or_none(candidate_brier),
            'brier_delta_candidate_minus_baseline': round_or_none(
                candidate_brier - baseline_brier
                if candidate_brier is not None and baseline_brier is not None
                else None
            ),
            'baseline_top_outcome_accuracy': round_or_none(baseline_accuracy),
            'candidate_top_outcome_accuracy': round_or_none(candidate_accuracy),
            'passed': active,
        },
        'guidance': (
            'Uses only archived analytical and independent-MC probability vectors. '
            'The learned weight is shrunk toward 55/45, progressively bounded, '
            'and promoted only when historical Brier score does not worsen.'
        ),
    }


def chronological_calibration_split(eligible, min_train=35, min_holdout=15):
    """Train on earlier complete GWs; test on later complete GWs.

    Never partition one gameweek across train and validation.
    """
    ordered = sorted(eligible, key=lambda r: int(r.get('gameweek') or 0))
    gws = sorted({int(r.get('gameweek') or 0) for r in ordered})
    candidates = []
    for gw in gws[:-1]:
        train = [r for r in ordered if int(r.get('gameweek') or 0) <= gw]
        holdout = [r for r in ordered if int(r.get('gameweek') or 0) > gw]
        if len(train) >= min_train and len(holdout) >= min_holdout:
            candidates.append((train, holdout, gw))
    return candidates[-1] if candidates else ([], [], None)


def build_outcome_probability_calibration(rows):
    """
    Learn a generic H/D/A calibration correction from completed fixtures.

    This does NOT change analytical/MC/market architecture or weights. It only
    corrects persistent population-level probability bias after the existing
    ensemble has produced its final H/D/A distribution.
    """
    eligible = [
        r for r in rows
        if isinstance(r.get('outcome_probs'), dict)
        and all(r['outcome_probs'].get(k) is not None for k in ('H', 'D', 'A'))
        and r.get('actual_outcome') in ('H', 'D', 'A')
    ]

    n_total = len(rows)
    n = len(eligible)
    max_dev = outcome_progressive_max_deviation(n)
    enough_evidence = bool(
        OUTCOME_SELF_CALIBRATION_ENABLED
        and n_total >= OUTCOME_MIN_COMPLETED_FIXTURES
        and n >= OUTCOME_MIN_PROB_FIXTURES
    )

    predicted_means = {}
    observed_rates = {}
    candidate_factors = {}
    raw_ratios = {}
    authority = n / (n + OUTCOME_RATIO_SHRINK_FIXTURES) if n > 0 else 0.0

    for k in ('H', 'D', 'A'):
        predicted_mean = mean([r['outcome_probs'][k] for r in eligible]) if eligible else None
        observed_rate = (
            sum(1.0 for r in eligible if r.get('actual_outcome') == k) / n
            if n else None
        )
        predicted_means[k] = round_or_none(predicted_mean)
        observed_rates[k] = round_or_none(observed_rate)

        if predicted_mean is None or observed_rate is None or predicted_mean <= 0.01:
            raw_ratio = 1.0
            factor = 1.0
        else:
            raw_ratio = observed_rate / predicted_mean
            shrunken = 1.0 + authority * (raw_ratio - 1.0)
            factor = max(1.0 - max_dev, min(1.0 + max_dev, shrunken))

        raw_ratios[k] = round(raw_ratio, 4)
        candidate_factors[k] = round(factor, 4) if enough_evidence else 1.0

    # Fit a *fresh* candidate using earlier gameweeks only. In-sample
    # improvements are never sufficient to promote a calibration factor.
    train, holdout, cutoff = chronological_calibration_split(eligible)
    validation_factors = {'H': 1.0, 'D': 1.0, 'A': 1.0}
    if train:
        train_authority = len(train) / (len(train) + OUTCOME_RATIO_SHRINK_FIXTURES)
        for k in validation_factors:
            pm = mean([r['outcome_probs'][k] for r in train])
            obs = sum(r['actual_outcome'] == k for r in train) / len(train)
            if pm is not None and pm > 0.01:
                val = 1.0 + train_authority * (obs / pm - 1.0)
                validation_factors[k] = round(max(1-max_dev,min(1+max_dev,val)),4)

    raw_briers = []
    candidate_briers = []
    raw_correct = 0
    candidate_correct = 0
    for r in holdout:
        raw = _normalise_probability_dict(r['outcome_probs'])
        candidate = _apply_outcome_factors(raw, validation_factors)
        actual = r['actual_outcome']
        raw_briers.append(_multiclass_brier(raw, actual))
        candidate_briers.append(_multiclass_brier(candidate, actual))
        raw_correct += max(raw, key=raw.get) == actual
        candidate_correct += max(candidate, key=candidate.get) == actual
    raw_brier = mean(raw_briers)
    candidate_brier = mean(candidate_briers)
    brier_delta = (candidate_brier - raw_brier
                   if raw_brier is not None and candidate_brier is not None else None)
    validation_passed = bool(
        enough_evidence and train and len(holdout) >= 15
        and candidate_brier is not None and raw_brier is not None
        and candidate_brier < raw_brier - 0.001
    )
    applied_factors = candidate_factors if validation_passed else {'H':1.0,'D':1.0,'A':1.0}

    return {
        'version': 'fixture_outcome_self_calibration_v2_5gw',
        'enabled': OUTCOME_SELF_CALIBRATION_ENABLED,
        'active': validation_passed,
        'completed_fixture_count': n_total,
        'probability_sample_count': n,
        'minimum_completed_fixtures': OUTCOME_MIN_COMPLETED_FIXTURES,
        'minimum_probability_fixtures': OUTCOME_MIN_PROB_FIXTURES,
        'authority': round(authority, 4),
        'max_factor_deviation': round(max_dev, 4),
        'predicted_mean_rates': predicted_means,
        'observed_rates': observed_rates,
        'raw_observed_to_predicted_ratios': raw_ratios,
        'candidate_factors': candidate_factors,
        'applied_factors': applied_factors,
        'validation': {
            'method': 'chronological_held_out_gameweeks',
            'train_fixture_count': len(train),
            'holdout_fixture_count': len(holdout),
            'train_through_gw': cutoff,
            'held_out_factors': validation_factors,
            'raw_multiclass_brier': round_or_none(raw_brier),
            'candidate_multiclass_brier': round_or_none(candidate_brier),
            'brier_delta_candidate_minus_raw': round_or_none(brier_delta),
            'raw_top_outcome_accuracy': round_or_none(raw_correct / len(holdout) if holdout else None),
            'candidate_top_outcome_accuracy': round_or_none(candidate_correct / len(holdout) if holdout else None),
            'passed': validation_passed,
        },
        'changes_structural_weights': False,
        'player_specific': False,
        'team_specific': False,
        'fixture_specific': False,
        'guidance': (
            'Population-level H/D/A calibration only. Factors are sample-shrunk, '
            'progressively bounded, and applied only when the completed-fixture '
            'replay does not worsen multiclass Brier score.'
        ),
    }



def _blend_probability_dict(model_probs, market_probs, market_weight):
    w = max(0.0, min(1.0, safe_float(market_weight, 0.0)))
    return _normalise_probability_dict({
        k: (1.0 - w) * model_probs[k] + w * market_probs[k]
        for k in ('H', 'D', 'A')
    })


def _fit_market_gate_calibration(rows):
    """Learn market authority within the existing aligned/neutral/conflict regimes."""
    eligible = []
    for r in rows:
        regime = str(r.get('market_form_alignment') or '').strip()
        if regime not in MARKET_GATE_BASE_WEIGHTS:
            continue
        football = _source_probability_dict(r, 'football_model')
        market = _source_probability_dict(r, 'market')
        actual = r.get('actual_outcome')
        if football is None or market is None or actual not in ('H', 'D', 'A'):
            continue
        eligible.append((regime, football, market, actual))

    by_regime = {k: [] for k in MARKET_GATE_BASE_WEIGHTS}
    for item in eligible:
        by_regime[item[0]].append(item)

    total_completed = len(rows)
    total_n = len(eligible)
    regimes = {}
    applied_weights = {}

    for regime, baseline in MARKET_GATE_BASE_WEIGHTS.items():
        items = by_regime[regime]
        n = len(items)
        lower, upper = MARKET_GATE_WEIGHT_BOUNDS[regime]

        def score(weight):
            if not items:
                return None, None
            briers = []
            correct = 0
            for _, football, market, actual in items:
                probs = _blend_probability_dict(football, market, weight)
                briers.append(_multiclass_brier(probs, actual))
                if max(probs, key=probs.get) == actual:
                    correct += 1
            return mean(briers), correct / n

        baseline_brier, baseline_acc = score(baseline)

        grid = []
        w = lower
        while w <= upper + 1e-9:
            brier, acc = score(w)
            if brier is not None:
                grid.append((w, brier, acc))
            w += MARKET_GATE_GRID_STEP

        if grid:
            raw_best_weight, raw_best_brier, raw_best_acc = min(
                grid, key=lambda x: x[1]
            )
        else:
            raw_best_weight, raw_best_brier, raw_best_acc = (
                baseline, baseline_brier, baseline_acc
            )

        authority = n / (n + MARKET_GATE_SHRINK_FIXTURES) if n else 0.0
        shrunk_weight = baseline + authority * (raw_best_weight - baseline)

        if n < MARKET_GATE_MIN_REGIME_SAMPLES:
            max_move = 0.0
        else:
            maturity = min(1.0, (n - MARKET_GATE_MIN_REGIME_SAMPLES) / 80.0)
            max_move = (
                MARKET_GATE_MAX_MOVE_AT_MIN_SAMPLE
                + maturity * (
                    MARKET_GATE_MAX_MOVE_MATURE
                    - MARKET_GATE_MAX_MOVE_AT_MIN_SAMPLE
                )
            )

        candidate = max(
            max(lower, baseline - max_move),
            min(min(upper, baseline + max_move), shrunk_weight),
        )
        candidate_brier, candidate_acc = score(candidate)

        enough = (
            MARKET_GATE_SELF_CALIBRATION_ENABLED
            and total_completed >= MARKET_GATE_MIN_COMPLETED_FIXTURES
            and total_n >= MARKET_GATE_MIN_TOTAL_SAMPLES
            and n >= MARKET_GATE_MIN_REGIME_SAMPLES
        )
        passed = bool(
            enough
            and baseline_brier is not None
            and candidate_brier is not None
            and candidate_brier <= baseline_brier + 1e-12
        )
        applied = candidate if passed else baseline
        applied_weights[regime] = round(applied, 4)

        regimes[regime] = {
            'sample_count': n,
            'baseline_weight': round(baseline, 4),
            'raw_best_weight': round(raw_best_weight, 4),
            'raw_best_brier': round_or_none(raw_best_brier),
            'authority': round(authority, 4),
            'max_allowed_move': round(max_move, 4),
            'candidate_weight': round(candidate, 4),
            'applied_weight': round(applied, 4),
            'active': passed,
            'validation': {
                'metric': 'multiclass_brier',
                'baseline_brier': round_or_none(baseline_brier),
                'candidate_brier': round_or_none(candidate_brier),
                'brier_delta_candidate_minus_baseline': round_or_none(
                    candidate_brier - baseline_brier
                    if candidate_brier is not None and baseline_brier is not None
                    else None
                ),
                'baseline_top_outcome_accuracy': round_or_none(baseline_acc),
                'candidate_top_outcome_accuracy': round_or_none(candidate_acc),
                'passed': passed,
            },
        }

    return {
        'version': 'fixture_market_gate_self_calibration_v1',
        'enabled': MARKET_GATE_SELF_CALIBRATION_ENABLED,
        'active': any(v.get('active') for v in regimes.values()),
        'completed_fixture_count': total_completed,
        'eligible_sample_count': total_n,
        'minimum_completed_fixtures': MARKET_GATE_MIN_COMPLETED_FIXTURES,
        'minimum_total_samples': MARKET_GATE_MIN_TOTAL_SAMPLES,
        'minimum_regime_samples': MARKET_GATE_MIN_REGIME_SAMPLES,
        'applied_weights': applied_weights,
        'regimes': regimes,
        'guidance': (
            'Keeps the existing market/form regime classifier and learns only '
            'market authority within each regime using shrinkage, semantic bounds '
            'and completed-fixture multiclass-Brier validation.'
        ),
    }


def _totals_dispersion_metrics(rows, multiplier):
    total_briers = []
    clean_sheet_briers = []
    n = 0

    for r in rows:
        home_lam = safe_float(r.get('predicted_home_xg'), None)
        away_lam = safe_float(r.get('predicted_away_xg'), None)
        if home_lam is None or away_lam is None:
            continue

        raw_h = safe_float(
            r.get('raw_home_goal_dispersion_alpha'),
            safe_float(r.get('home_goal_dispersion_alpha'), 0.0),
        )
        raw_a = safe_float(
            r.get('raw_away_goal_dispersion_alpha'),
            safe_float(r.get('away_goal_dispersion_alpha'), 0.0),
        )
        matrix = score_matrix_probabilities(
            home_lam,
            away_lam,
            max(0.0, raw_h * multiplier),
            max(0.0, raw_a * multiplier),
        )
        if matrix is None:
            continue

        hg = int(r['actual_home_goals'])
        ag = int(r['actual_away_goals'])
        total_goals = hg + ag

        p25 = probability_of_total_over(matrix, 2.5)
        p35 = probability_of_total_over(matrix, 3.5)
        total_briers.extend([
            (p25 - (1.0 if total_goals >= 3 else 0.0)) ** 2,
            (p35 - (1.0 if total_goals >= 4 else 0.0)) ** 2,
        ])

        p_home_cs = sum(prob for mh, ma, prob in matrix if ma == 0)
        p_away_cs = sum(prob for mh, ma, prob in matrix if mh == 0)
        clean_sheet_briers.extend([
            (p_home_cs - (1.0 if ag == 0 else 0.0)) ** 2,
            (p_away_cs - (1.0 if hg == 0 else 0.0)) ** 2,
        ])
        n += 1

    return {
        'sample_count': n,
        'totals_brier': mean(total_briers),
        'clean_sheet_brier': mean(clean_sheet_briers),
    }


def _fit_totals_dispersion_calibration(rows):
    """
    Learn a conservative multiplier on the existing team-specific dispersion
    alpha. Expected-goal means are unchanged. Promotion requires better totals
    Brier and a clean-sheet do-no-harm guard because CS feeds player xP.
    """
    baseline = _totals_dispersion_metrics(rows, 1.0)
    n = int(baseline.get('sample_count', 0) or 0)

    grid = []
    multiplier = TOTALS_DISPERSION_GRID_MIN
    while multiplier <= TOTALS_DISPERSION_GRID_MAX + 1e-9:
        metrics = _totals_dispersion_metrics(rows, multiplier)
        if metrics.get('totals_brier') is not None:
            grid.append((multiplier, metrics))
        multiplier += TOTALS_DISPERSION_GRID_STEP

    if grid:
        raw_best_multiplier, raw_best_metrics = min(
            grid, key=lambda x: x[1]['totals_brier']
        )
    else:
        raw_best_multiplier, raw_best_metrics = 1.0, baseline

    authority = n / (n + TOTALS_DISPERSION_SHRINK_FIXTURES) if n else 0.0
    shrunk = 1.0 + authority * (raw_best_multiplier - 1.0)

    if n < TOTALS_DISPERSION_MIN_SAMPLES:
        max_move = 0.0
    else:
        maturity = min(1.0, (n - TOTALS_DISPERSION_MIN_SAMPLES) / 120.0)
        max_move = (
            TOTALS_DISPERSION_MAX_MOVE_AT_MIN_SAMPLE
            + maturity * (
                TOTALS_DISPERSION_MAX_MOVE_MATURE
                - TOTALS_DISPERSION_MAX_MOVE_AT_MIN_SAMPLE
            )
        )

    candidate = max(1.0 - max_move, min(1.0 + max_move, shrunk))
    candidate_metrics = _totals_dispersion_metrics(rows, candidate)

    totals_delta = (
        candidate_metrics['totals_brier'] - baseline['totals_brier']
        if candidate_metrics.get('totals_brier') is not None
        and baseline.get('totals_brier') is not None
        else None
    )
    cs_delta = (
        candidate_metrics['clean_sheet_brier'] - baseline['clean_sheet_brier']
        if candidate_metrics.get('clean_sheet_brier') is not None
        and baseline.get('clean_sheet_brier') is not None
        else None
    )

    enough = (
        TOTALS_DISPERSION_SELF_CALIBRATION_ENABLED
        and len(rows) >= TOTALS_DISPERSION_MIN_COMPLETED_FIXTURES
        and n >= TOTALS_DISPERSION_MIN_SAMPLES
    )
    passed = bool(
        enough
        and totals_delta is not None
        and totals_delta < -1e-12
        and cs_delta is not None
        and cs_delta <= TOTALS_DISPERSION_CS_BRIER_TOLERANCE
    )

    applied = candidate if passed else 1.0

    return {
        'version': 'fixture_totals_dispersion_self_calibration_v1',
        'enabled': TOTALS_DISPERSION_SELF_CALIBRATION_ENABLED,
        'active': passed,
        'completed_fixture_count': len(rows),
        'sample_count': n,
        'minimum_completed_fixtures': TOTALS_DISPERSION_MIN_COMPLETED_FIXTURES,
        'minimum_sample_count': TOTALS_DISPERSION_MIN_SAMPLES,
        'raw_best_multiplier': round(raw_best_multiplier, 4),
        'authority': round(authority, 4),
        'max_allowed_move': round(max_move, 4),
        'candidate_multiplier': round(candidate, 4),
        'applied_multiplier': round(applied, 4),
        'validation': {
            'primary_metric': 'mean_binary_brier_over_2_5_and_over_3_5',
            'baseline_totals_brier': round_or_none(baseline.get('totals_brier')),
            'candidate_totals_brier': round_or_none(candidate_metrics.get('totals_brier')),
            'totals_brier_delta_candidate_minus_baseline': round_or_none(totals_delta),
            'clean_sheet_guard_metric': 'mean_home_away_clean_sheet_brier',
            'baseline_clean_sheet_brier': round_or_none(baseline.get('clean_sheet_brier')),
            'candidate_clean_sheet_brier': round_or_none(
                candidate_metrics.get('clean_sheet_brier')
            ),
            'clean_sheet_brier_delta_candidate_minus_baseline': round_or_none(cs_delta),
            'clean_sheet_brier_tolerance': TOTALS_DISPERSION_CS_BRIER_TOLERANCE,
            'passed': passed,
        },
        'guidance': (
            'Changes only goal-count dispersion, not xG means. Promotion requires '
            'better O2.5/O3.5 Brier and a clean-sheet do-no-harm guard.'
        ),
    }




def _binary_brier(probability, actual):
    p = max(0.0, min(1.0, safe_float(probability, 0.0)))
    y = 1.0 if actual else 0.0
    return (p - y) ** 2


def build_clean_sheet_calibration(rows):
    """
    Learn separate home/away clean-sheet probability factors.

    Factors are population-level, heavily shrunk, bounded, and promoted only
    when historical clean-sheet Brier improves for that side.
    """
    result = {}
    active_any = False

    for side in ('home', 'away'):
        prob_key = f'{side}_cs_prob'
        actual_zero_key = 'actual_away_goals' if side == 'home' else 'actual_home_goals'

        eligible = [
            r for r in rows
            if r.get(prob_key) is not None
            and r.get(actual_zero_key) is not None
        ]
        n = len(eligible)

        predicted_mean = mean([r[prob_key] for r in eligible]) if eligible else None
        observed_rate = (
            sum(1.0 for r in eligible if int(r[actual_zero_key]) == 0) / n
            if n else None
        )

        if predicted_mean is None or observed_rate is None or predicted_mean <= 0.01:
            raw_ratio = 1.0
        else:
            raw_ratio = observed_rate / predicted_mean

        authority = n / (n + CLEAN_SHEET_RATIO_SHRINK_SAMPLES) if n else 0.0
        shrunk = 1.0 + authority * (raw_ratio - 1.0)

        if n < CLEAN_SHEET_MIN_SIDE_SAMPLES:
            max_dev = 0.0
        else:
            maturity = min(1.0, (n - CLEAN_SHEET_MIN_SIDE_SAMPLES) / 120.0)
            max_dev = (
                CLEAN_SHEET_BASE_MAX_FACTOR_DEVIATION
                + maturity * (
                    CLEAN_SHEET_MAX_FACTOR_DEVIATION
                    - CLEAN_SHEET_BASE_MAX_FACTOR_DEVIATION
                )
            )

        candidate = max(1.0 - max_dev, min(1.0 + max_dev, shrunk))

        train, holdout, cutoff = chronological_calibration_split(eligible)
        if train:
            p_train = mean([r[prob_key] for r in train])
            actual_train = sum(int(r[actual_zero_key]) == 0 for r in train) / len(train)
            train_authority = len(train) / (len(train) + CLEAN_SHEET_RATIO_SHRINK_SAMPLES)
            train_ratio = actual_train / p_train if p_train and p_train > .01 else 1.0
            heldout_factor = max(1-max_dev, min(1+max_dev,
                                  1 + train_authority * (train_ratio - 1)))
        else:
            heldout_factor = 1.0
        baseline_briers = []
        candidate_briers = []
        for r in holdout:
            actual = int(r[actual_zero_key]) == 0
            raw_p = max(0.0, min(1.0, safe_float(r[prob_key], 0.0)))
            cand_p = max(0.0, min(1.0, raw_p * heldout_factor))
            baseline_briers.append(_binary_brier(raw_p, actual))
            candidate_briers.append(_binary_brier(cand_p, actual))

        baseline_brier = mean(baseline_briers)
        candidate_brier = mean(candidate_briers)
        enough = (
            CLEAN_SHEET_SELF_CALIBRATION_ENABLED
            and len(rows) >= CLEAN_SHEET_MIN_COMPLETED_FIXTURES
            and n >= CLEAN_SHEET_MIN_SIDE_SAMPLES
        )
        passed = bool(
            enough
            and baseline_brier is not None
            and candidate_brier is not None
            and candidate_brier <= baseline_brier + 1e-12
        )
        applied = candidate if passed else 1.0
        active_any = active_any or passed

        result[side] = {
            'sample_count': n,
            'predicted_mean': round_or_none(predicted_mean),
            'observed_rate': round_or_none(observed_rate),
            'raw_ratio': round(raw_ratio, 4),
            'authority': round(authority, 4),
            'max_allowed_factor_deviation': round(max_dev, 4),
            'candidate_factor': round(candidate, 4),
            'applied_factor': round(applied, 4),
            'active': passed,
            'validation': {
                'metric': 'held_out_binary_brier_clean_sheet',
                'train_fixture_count': len(train),
                'holdout_fixture_count': len(holdout),
                'train_through_gw': cutoff,
                'held_out_factor': round(heldout_factor,4),
                'baseline_brier': round_or_none(baseline_brier),
                'candidate_brier': round_or_none(candidate_brier),
                'brier_delta_candidate_minus_baseline': round_or_none(
                    candidate_brier - baseline_brier
                    if candidate_brier is not None and baseline_brier is not None
                    else None
                ),
                'passed': passed,
            },
        }

    return {
        'version': 'fixture_clean_sheet_self_calibration_v2_holdout',
        'enabled': CLEAN_SHEET_SELF_CALIBRATION_ENABLED,
        'active': active_any,
        'completed_fixture_count': len(rows),
        'minimum_completed_fixtures': CLEAN_SHEET_MIN_COMPLETED_FIXTURES,
        'minimum_side_samples': CLEAN_SHEET_MIN_SIDE_SAMPLES,
        'home_factor': result.get('home', {}).get('applied_factor', 1.0),
        'away_factor': result.get('away', {}).get('applied_factor', 1.0),
        'home': result.get('home', {}),
        'away': result.get('away', {}),
        'guidance': (
            'Conservative population-level calibration of final clean-sheet '
            'probabilities. Factors are shrunk, bounded and Brier-validated.'
        ),
    }


def _confidence_scale_probability(probability, scale):
    """
    Calibrate selected-outcome confidence around the neutral 1/3 baseline.
    This changes confidence presentation only, not H/D/A probabilities.
    """
    p = max(0.0, min(1.0, safe_float(probability, 1.0 / 3.0)))
    s = safe_float(scale, 1.0)
    return max(0.0, min(1.0, (1.0 / 3.0) + s * (p - (1.0 / 3.0))))


def _fit_confidence_calibration(rows):
    eligible = []
    for r in rows:
        rep = str(r.get('representative_outcome') or '').strip().lower()
        raw_conf = r.get('raw_outcome_confidence') or r.get('outcome_confidence')
        actual = r.get('actual_outcome')
        if rep not in ('home', 'draw', 'away') or raw_conf is None:
            continue
        expected_actual = {'home': 'H', 'draw': 'D', 'away': 'A'}[rep]
        eligible.append((pct(raw_conf), actual == expected_actual))

    n = len(eligible)

    def score(scale):
        if not eligible:
            return None
        return mean([
            _binary_brier(_confidence_scale_probability(prob, scale), correct)
            for prob, correct in eligible
        ])

    baseline_brier = score(1.0)

    grid = []
    s = CONFIDENCE_GRID_MIN_SCALE
    while s <= CONFIDENCE_GRID_MAX_SCALE + 1e-9:
        b = score(s)
        if b is not None:
            grid.append((s, b))
        s += CONFIDENCE_GRID_STEP

    raw_best_scale, raw_best_brier = (
        min(grid, key=lambda x: x[1])
        if grid else (1.0, baseline_brier)
    )

    authority = n / (n + CONFIDENCE_SHRINK_SAMPLES) if n else 0.0
    shrunk = 1.0 + authority * (raw_best_scale - 1.0)

    if n < CONFIDENCE_MIN_SAMPLES:
        max_move = 0.0
    else:
        maturity = min(1.0, (n - CONFIDENCE_MIN_SAMPLES) / 120.0)
        max_move = (
            CONFIDENCE_MAX_MOVE_AT_MIN_SAMPLE
            + maturity * (
                CONFIDENCE_MAX_MOVE_MATURE
                - CONFIDENCE_MAX_MOVE_AT_MIN_SAMPLE
            )
        )

    candidate = max(1.0 - max_move, min(1.0 + max_move, shrunk))
    candidate_brier = score(candidate)

    enough = (
        CONFIDENCE_SELF_CALIBRATION_ENABLED
        and len(rows) >= CONFIDENCE_MIN_COMPLETED_FIXTURES
        and n >= CONFIDENCE_MIN_SAMPLES
    )
    passed = bool(
        enough
        and baseline_brier is not None
        and candidate_brier is not None
        and candidate_brier <= baseline_brier + 1e-12
    )
    applied = candidate if passed else 1.0

    return {
        'version': 'fixture_confidence_self_calibration_v1',
        'enabled': CONFIDENCE_SELF_CALIBRATION_ENABLED,
        'active': passed,
        'completed_fixture_count': len(rows),
        'sample_count': n,
        'minimum_completed_fixtures': CONFIDENCE_MIN_COMPLETED_FIXTURES,
        'minimum_sample_count': CONFIDENCE_MIN_SAMPLES,
        'raw_best_scale': round(raw_best_scale, 4),
        'authority': round(authority, 4),
        'max_allowed_move': round(max_move, 4),
        'candidate_scale': round(candidate, 4),
        'applied_scale': round(applied, 4),
        'validation': {
            'metric': 'binary_brier_selected_outcome_confidence',
            'baseline_brier': round_or_none(baseline_brier),
            'candidate_brier': round_or_none(candidate_brier),
            'brier_delta_candidate_minus_baseline': round_or_none(
                candidate_brier - baseline_brier
                if candidate_brier is not None and baseline_brier is not None
                else None
            ),
            'passed': passed,
        },
        'guidance': (
            'Calibrates only displayed/archived selected-outcome confidence. '
            'It never changes H/D/A probabilities or fixture selection.'
        ),
    }



def _fit_progressive_fixture_calibration(rows):
    xg_rows = [
        r for r in rows
        if safe_float(r.get('predicted_home_xg'), None) is not None
        and safe_float(r.get('predicted_away_xg'), None) is not None
    ]

    n = len(xg_rows)
    mean_pred_h = mean([r.get('raw_predicted_home_xg') or r['predicted_home_xg'] for r in xg_rows])
    mean_pred_a = mean([r.get('raw_predicted_away_xg') or r['predicted_away_xg'] for r in xg_rows])
    mean_actual_h = mean([r.get('actual_home_goals') for r in xg_rows])
    mean_actual_a = mean([r.get('actual_away_goals') for r in xg_rows])

    home_candidate = bounded_progressive_factor(mean_pred_h, mean_actual_h, n)
    away_candidate = bounded_progressive_factor(mean_pred_a, mean_actual_a, n)

    candidate_home_factor = safe_float(home_candidate.get('factor'), 1.0)
    candidate_away_factor = safe_float(away_candidate.get('factor'), 1.0)

    current_abs_errors = []
    candidate_abs_errors = []
    current_total_errors = []
    candidate_total_errors = []
    current_margin_errors = []
    candidate_margin_errors = []

    for r in xg_rows:
        ph = safe_float(r.get('predicted_home_xg'), None)
        pa = safe_float(r.get('predicted_away_xg'), None)
        hg = safe_float(r.get('actual_home_goals'), None)
        ag = safe_float(r.get('actual_away_goals'), None)
        if None in (ph, pa, hg, ag):
            continue

        ch = (r.get('raw_predicted_home_xg') or ph) * candidate_home_factor
        ca = (r.get('raw_predicted_away_xg') or pa) * candidate_away_factor

        current_abs_errors.extend([abs(ph - hg), abs(pa - ag)])
        candidate_abs_errors.extend([abs(ch - hg), abs(ca - ag)])
        current_total_errors.append(abs((ph + pa) - (hg + ag)))
        candidate_total_errors.append(abs((ch + ca) - (hg + ag)))
        current_margin_errors.append(abs((ph - pa) - (hg - ag)))
        candidate_margin_errors.append(abs((ch - ca) - (hg - ag)))

    current_goal_mae = mean(current_abs_errors)
    candidate_goal_mae = mean(candidate_abs_errors)
    current_total_mae = mean(current_total_errors)
    candidate_total_mae = mean(candidate_total_errors)
    current_margin_mae = mean(current_margin_errors)
    candidate_margin_mae = mean(candidate_margin_errors)

    validation_passed = bool(
        home_candidate.get('active')
        and away_candidate.get('active')
        and candidate_goal_mae is not None
        and current_goal_mae is not None
        and candidate_goal_mae <= current_goal_mae + 1e-12
    )

    if not validation_passed:
        home_candidate['factor'] = 1.0
        away_candidate['factor'] = 1.0

    return {
        'version': 'fixture_progressive_lambda_v2_guarded',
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
            **home_candidate,
            'mean_predicted': round_or_none(mean_pred_h),
            'mean_actual': round_or_none(mean_actual_h),
        },
        'away_lambda': {
            **away_candidate,
            'mean_predicted': round_or_none(mean_pred_a),
            'mean_actual': round_or_none(mean_actual_a),
        },
        'validation': {
            'method': 'completed_fixture_incremental_xg_replay_guard',
            'current_goal_mae': round_or_none(current_goal_mae),
            'candidate_goal_mae': round_or_none(candidate_goal_mae),
            'goal_mae_delta_candidate_minus_current': round_or_none(
                candidate_goal_mae - current_goal_mae
                if candidate_goal_mae is not None and current_goal_mae is not None
                else None
            ),
            'current_total_goals_mae': round_or_none(current_total_mae),
            'candidate_total_goals_mae': round_or_none(candidate_total_mae),
            'current_goal_difference_mae': round_or_none(current_margin_mae),
            'candidate_goal_difference_mae': round_or_none(candidate_margin_mae),
            'passed': validation_passed,
        },
        'guidance': (
            'Applied only to the next fixture prediction after completed historical '
            'results are audited. Generic, shrunk, progressively bounded, and '
            'promoted only when incremental historical xG replay does not worsen '
            'per-team goal MAE. Structural weights stay locked.'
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



def append_calibration_history(output):
    """Persist an auditable calibration checkpoint without duplicating reruns."""
    coverage = output.get('coverage', {}) if isinstance(output, dict) else {}
    progressive = output.get('progressive_calibration', {}) if isinstance(output, dict) else {}
    outcome = output.get('outcome_probability_calibration', {}) if isinstance(output, dict) else {}
    source = output.get('source_weight_calibration', {}) if isinstance(output, dict) else {}
    market_gate = output.get('market_gate_calibration', {}) if isinstance(output, dict) else {}
    totals_dispersion = output.get('totals_dispersion_calibration', {}) if isinstance(output, dict) else {}
    clean_sheet = output.get('clean_sheet_calibration', {}) if isinstance(output, dict) else {}
    confidence = output.get('confidence_calibration', {}) if isinstance(output, dict) else {}

    checkpoint = {
        'saved_at_utc': output.get('saved_at_utc'),
        'completed_fixture_count': coverage.get('completed_fixture_predictions_evaluated', 0),
        'gameweeks_evaluated': coverage.get('gameweeks_evaluated', []),
        'home_lambda_factor': (progressive.get('home_lambda', {}) or {}).get('factor', 1.0),
        'away_lambda_factor': (progressive.get('away_lambda', {}) or {}).get('factor', 1.0),
        'lambda_validation_passed': (progressive.get('validation', {}) or {}).get('passed', False),
        'outcome_calibration_active': outcome.get('active', False),
        'outcome_factors': outcome.get('applied_factors', {'H': 1.0, 'D': 1.0, 'A': 1.0}),
        'outcome_brier': (outcome.get('validation', {}) or {}).get('candidate_multiclass_brier'),
        'source_weight_active': source.get('active', False),
        'analytic_weight': source.get('applied_analytic_weight', SOURCE_WEIGHT_BASE_ANALYTIC),
        'monte_carlo_weight': source.get('applied_monte_carlo_weight', 1.0 - SOURCE_WEIGHT_BASE_ANALYTIC),
        'market_gate_active': market_gate.get('active', False),
        'market_gate_weights': market_gate.get('applied_weights', {}),
        'totals_dispersion_active': totals_dispersion.get('active', False),
        'totals_dispersion_multiplier': totals_dispersion.get('applied_multiplier', 1.0),
        'clean_sheet_active': clean_sheet.get('active', False),
        'home_clean_sheet_factor': clean_sheet.get('home_factor', 1.0),
        'away_clean_sheet_factor': clean_sheet.get('away_factor', 1.0),
        'confidence_active': confidence.get('active', False),
        'confidence_scale': confidence.get('applied_scale', 1.0),
        'readiness_stage': (output.get('readiness', {}) or {}).get('stage'),
    }

    signature = {
        k: checkpoint[k]
        for k in (
            'completed_fixture_count',
            'home_lambda_factor',
            'away_lambda_factor',
            'outcome_calibration_active',
            'outcome_factors',
            'source_weight_active',
            'analytic_weight',
            'monte_carlo_weight',
            'market_gate_active',
            'market_gate_weights',
            'totals_dispersion_active',
            'totals_dispersion_multiplier',
            'clean_sheet_active',
            'home_clean_sheet_factor',
            'away_clean_sheet_factor',
            'confidence_active',
            'confidence_scale',
        )
    }

    history = []
    if os.path.exists(CALIBRATION_HISTORY_FILE):
        try:
            with open(CALIBRATION_HISTORY_FILE, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    if history:
        last = history[-1]
        last_signature = {k: last.get(k) for k in signature}
        if last_signature == signature:
            return False

    history.append(checkpoint)
    _atomic_write_json(CALIBRATION_HISTORY_FILE, history, indent=2, ensure_ascii=False)
    return True


# ==============================================================================
# [KEYWORD: CHRONOLOGICAL_CALIBRATION_GATES]
# Keep public builders stable; private fitters cannot authorize production changes.
# The shared gate fits on earlier GWs and checks later GWs before promotion.
# ==============================================================================
def _guarded_calibration(family, rows):
    import sys
    from utils.calibration_validation import guard_calibration
    return guard_calibration(sys.modules[__name__], family, rows)


def build_source_weight_calibration(rows):
    return _guarded_calibration('source_weight', rows)


def build_market_gate_calibration(rows):
    return _guarded_calibration('market_gate', rows)


def build_totals_dispersion_calibration(rows):
    return _guarded_calibration('totals_dispersion', rows)


def build_confidence_calibration(rows):
    return _guarded_calibration('confidence', rows)


def build_progressive_fixture_calibration(rows):
    return _guarded_calibration('progressive_fixture', rows)


def main(local_only=False, before_gw=None):
    if not os.path.exists(HISTORY_FILE):
        raise FileNotFoundError(f'Missing {HISTORY_FILE}')

    with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
        history = json.load(f)

    try:
        official_results = {} if local_only else fetch_official_completed_results()
        print("[Local-only] Using archived results; HTTP disabled." if local_only else f"[Official FPL API] Loaded {len(official_results)} completed/provisional results.")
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

        if before_gw is not None and int(gw_key) >= int(before_gw):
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

            pred, snapshot_source = latest_prediction(record, actual)
            if not isinstance(pred, dict):
                skipped_no_prediction += 1
                continue

            # [KEYWORD: RECOVER_ARCHIVED_DIAGNOSTICS] Enrich evaluation only.
            pred = recover_fixture_diagnostics(pred, actual)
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
                'fixture_model_version': pred.get('fixture_model_version'),
                'fixture_joint_score_grid': pred.get('fixture_joint_score_grid'),
                'diagnostic_recovery_source': pred.get('diagnostic_recovery_source'),
                'prediction_saved_at_utc': pred.get('saved_at_utc'),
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
                'representative_outcome': pred.get('representative_outcome'),
                'outcome_confidence': pct(pred.get('outcome_confidence')),
                'raw_outcome_confidence': pct(pred.get('raw_outcome_confidence')),
                'confidence_label': pred.get('confidence_label'),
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
                'analytic_home_win_prob': pct(pred.get('analytic_home_win_prob')),
                'analytic_draw_prob': pct(pred.get('analytic_draw_prob')),
                'analytic_away_win_prob': pct(pred.get('analytic_away_win_prob')),
                'monte_carlo_home_win_prob': pct(pred.get('monte_carlo_home_win_prob')),
                'monte_carlo_draw_prob': pct(pred.get('monte_carlo_draw_prob')),
                'monte_carlo_away_win_prob': pct(pred.get('monte_carlo_away_win_prob')),
                'football_model_home_win_prob': pct(pred.get('football_model_home_win_prob')),
                'football_model_draw_prob': pct(pred.get('football_model_draw_prob')),
                'football_model_away_win_prob': pct(pred.get('football_model_away_win_prob')),
                'pre_outcome_calibration_home_win_prob': pct(
                    pred.get('pre_outcome_calibration_home_win_prob')
                ),
                'pre_outcome_calibration_draw_prob': pct(
                    pred.get('pre_outcome_calibration_draw_prob')
                ),
                'pre_outcome_calibration_away_win_prob': pct(
                    pred.get('pre_outcome_calibration_away_win_prob')
                ),
                'market_form_alignment': pred.get('market_form_alignment'),
                'effective_market_weight': safe_float(
                    pred.get('effective_market_weight'), None
                ),
                'raw_home_goal_dispersion_alpha': safe_float(
                    pred.get('raw_home_goal_dispersion_alpha'), None
                ),
                'raw_away_goal_dispersion_alpha': safe_float(
                    pred.get('raw_away_goal_dispersion_alpha'), None
                ),
                'totals_dispersion_calibration_factor': safe_float(
                    pred.get('totals_dispersion_calibration_factor'), 1.0
                ),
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
            'mode': 'SELF_CALIBRATING_GUARDED',
            'changes_predictions': True,
            'changes_locked_fixture_weights': False,
            'player_specific_adjustments': False,
            'team_specific_adjustments': False,
            'automatic_adjustments_enabled': True,
            'structural_weight_adjustments_enabled': False,
            'outcome_probability_self_calibration_enabled': True,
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
        'outcome_probability_calibration': build_outcome_probability_calibration(rows),
        'source_weight_calibration': build_source_weight_calibration(rows),
        'market_gate_calibration': build_market_gate_calibration(rows),
        'totals_dispersion_calibration': build_totals_dispersion_calibration(rows),
        'clean_sheet_calibration': build_clean_sheet_calibration(rows),
        'confidence_calibration': build_confidence_calibration(rows),
        'calibration_impact': build_fixture_calibration_impact(rows),
        'readiness': readiness(len(rows)),
        'per_gameweek': by_gw,
    }

    _atomic_write_json(OUTPUT_FILE, output, indent=2, ensure_ascii=False)

    history_updated = append_calibration_history(output)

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

    outcome_cal = output.get('outcome_probability_calibration', {})
    outcome_factors = outcome_cal.get('applied_factors', {}) or {}
    outcome_validation = outcome_cal.get('validation', {}) or {}
    print(
        "Outcome self-calibration | "
        f"active={outcome_cal.get('active', False)} | "
        f"H ×{safe_float(outcome_factors.get('H'), 1.0):.4f} | "
        f"D ×{safe_float(outcome_factors.get('D'), 1.0):.4f} | "
        f"A ×{safe_float(outcome_factors.get('A'), 1.0):.4f} | "
        f"prob fixtures={outcome_cal.get('probability_sample_count', 0)} | "
        f"Brier Δ={outcome_validation.get('brier_delta_candidate_minus_raw')}"
    )

    source_cal = output.get('source_weight_calibration', {})
    source_validation = source_cal.get('validation', {}) or {}
    print(
        "Source-weight self-calibration | "
        f"active={source_cal.get('active', False)} | "
        f"analytic={source_cal.get('applied_analytic_weight', SOURCE_WEIGHT_BASE_ANALYTIC):.4f} | "
        f"MC={source_cal.get('applied_monte_carlo_weight', 1.0 - SOURCE_WEIGHT_BASE_ANALYTIC):.4f} | "
        f"source fixtures={source_cal.get('sample_count', 0)} | "
        f"Brier Δ={source_validation.get('brier_delta_candidate_minus_baseline')}"
    )

    market_gate = output.get('market_gate_calibration', {})
    market_weights = market_gate.get('applied_weights', {}) or {}
    print(
        "Market-gate self-calibration | "
        f"active={market_gate.get('active', False)} | "
        f"aligned={safe_float(market_weights.get('aligned_full_market'), 0.40):.4f} | "
        f"neutral={safe_float(market_weights.get('form_neutral_reduced_market'), 0.20):.4f} | "
        f"conflict={safe_float(market_weights.get('conflict_market_removed'), 0.0):.4f} | "
        f"samples={market_gate.get('eligible_sample_count', 0)}"
    )

    totals_cal = output.get('totals_dispersion_calibration', {})
    totals_validation = totals_cal.get('validation', {}) or {}
    print(
        "Totals/dispersion self-calibration | "
        f"active={totals_cal.get('active', False)} | "
        f"alpha ×{safe_float(totals_cal.get('applied_multiplier'), 1.0):.4f} | "
        f"samples={totals_cal.get('sample_count', 0)} | "
        f"Totals Brier Δ={totals_validation.get('totals_brier_delta_candidate_minus_baseline')} | "
        f"CS Brier Δ={totals_validation.get('clean_sheet_brier_delta_candidate_minus_baseline')}"
    )

    cs_cal = output.get('clean_sheet_calibration', {})
    print(
        "Clean-sheet self-calibration | "
        f"active={cs_cal.get('active', False)} | "
        f"Home CS ×{safe_float(cs_cal.get('home_factor'), 1.0):.4f} | "
        f"Away CS ×{safe_float(cs_cal.get('away_factor'), 1.0):.4f} | "
        f"home samples={(cs_cal.get('home', {}) or {}).get('sample_count', 0)} | "
        f"away samples={(cs_cal.get('away', {}) or {}).get('sample_count', 0)}"
    )

    conf_cal = output.get('confidence_calibration', {})
    conf_validation = conf_cal.get('validation', {}) or {}
    print(
        "Confidence self-calibration | "
        f"active={conf_cal.get('active', False)} | "
        f"scale ×{safe_float(conf_cal.get('applied_scale'), 1.0):.4f} | "
        f"samples={conf_cal.get('sample_count', 0)} | "
        f"Brier Δ={conf_validation.get('brier_delta_candidate_minus_baseline')}"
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
    print(f"Calibration history: {CALIBRATION_HISTORY_FILE} ({'updated' if history_updated else 'unchanged'})")
    print('=' * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-only', action='store_true', help='Never fetch results; use archived actuals')
    parser.add_argument('--before-gw', type=int, help='Exclude target and later gameweeks')
    args = parser.parse_args()
    main(local_only=args.local_only, before_gw=args.before_gw)
