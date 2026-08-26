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

HISTORY_FILE = 'fixture_prediction_history.json'
OUTPUT_FILE = 'fixture_model_calibration.json'
FPL_BOOTSTRAP_URL = 'https://fantasy.premierleague.com/api/bootstrap-static/'
FPL_FIXTURES_URL = 'https://fantasy.premierleague.com/api/fixtures/'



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


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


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


def build_metrics(rows):
    if not rows:
        return {
            'fixture_count': 0,
            'xg': {},
            'goals': {},
            'outcomes': {},
            'clean_sheets': {},
            'exact_score': {},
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
        'version': 'step6_fixture_diagnostic_v3',
        'saved_at_utc': datetime.now(timezone.utc).isoformat(),
        'policy': {
            'mode': 'DIAGNOSTIC_ONLY',
            'changes_predictions': False,
            'changes_locked_fixture_weights': False,
            'player_specific_adjustments': False,
            'team_specific_adjustments': False,
            'automatic_adjustments_enabled': False,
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

    print(f'Saved: {OUTPUT_FILE}')
    print('=' * 70)


if __name__ == '__main__':
    main()
