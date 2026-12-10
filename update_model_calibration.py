"""Evaluate archived player predictions against completed FPL Gameweeks.

This module creates population-level calibration diagnostics from pre-deadline
predictions and official actuals. Early-season evidence is deliberately gated so
one or two Gameweeks cannot aggressively retune the model."""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text


import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from utils.prediction_archive import select_player_snapshot


PREDICTION_HISTORY_FILE = "player_prediction_history.json"
ACTUAL_HISTORY_FILE = "fpl_actual_history_26_27.json"
FIXTURE_HISTORY_FILE = "fixture_prediction_history.json"
OUTPUT_FILE = "model_calibration.json"

# Final/deadline-near prediction is the correct version for model evaluation.
PREDICTION_SNAPSHOT = "latest"

# We calculate metrics for everyone whose Gameweek result exists.
# Separate "played" metrics are also produced for players with >0 actual minutes.
MIN_PLAYED_MINUTES = 1


# ==============================================================================
# JSON / NORMALISATION HELPERS
# ==============================================================================

def load_json(path, default=None):
    if default is None:
        default = {}

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing required file: {path}"
        )

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def normalise_text(value):
    """
    Accent-insensitive, punctuation-insensitive normalisation.

    Used ONLY as a fallback when a stable FPL player ID is unavailable.
    """
    text = str(value or "")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def name_team_key(player):
    return (
        normalise_text(player.get("web_name")),
        normalise_text(player.get("team_name")),
    )


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def explain_point_components(explain):
    """Aggregate official FPL event-live ``explain`` points by identifier."""
    totals = defaultdict(float)
    if not isinstance(explain, list):
        return {}

    for fixture_block in explain:
        if not isinstance(fixture_block, dict):
            continue
        stats = fixture_block.get("stats") or []
        if not isinstance(stats, list):
            continue
        for item in stats:
            if not isinstance(item, dict):
                continue
            identifier = str(item.get("identifier") or "").strip()
            if not identifier:
                continue
            totals[identifier] += safe_float(item.get("points"), 0.0) or 0.0

    return {key: round(value, 4) for key, value in totals.items()}


# ==============================================================================
# FIXTURE COMPLETION FILTER
# ==============================================================================
def normalise_team_name(value):
    """
    Normalize club names only for joining fixture-history results to player rows.
    This avoids treating harmless display-name variants as different clubs.
    """
    return normalise_text(value)


def completed_teams_for_gameweek(fixture_history, actual_history, gw):
    """
    Determine which clubs are safe to evaluate for a Gameweek.

    PRIMARY SOURCE
    --------------
    fixture_prediction_history.json -> record["actual"]["finished"] == True

    FALLBACK SOURCE
    ---------------
    fpl_actual_history_26_27.json

    Some historical fixture files may contain the prediction rows but not yet
    contain attached `actual` objects. In that case, a club is considered
    completed only when the official FPL player-history archive contains at
    least one player from that club with >0 minutes in that Gameweek.

    This fallback is intentionally conservative:
      - a finished PL team must have players who logged minutes;
      - an unplayed fixture will have no genuine >0-minute player rows;
      - therefore Chelsea/Fulham remain excluded until their match is played.

    Returns fixture/team coverage metadata together with the completed-team set.
    """
    gw_key = str(int(gw))
    gw_store = fixture_history.get(gw_key, {})
    completed = set()
    fixture_count = 0
    completed_fixture_count = 0
    fixture_source_available = False

    iterator = gw_store.values() if isinstance(gw_store, dict) else (
        gw_store if isinstance(gw_store, list) else []
    )

    for record in iterator:
        if not isinstance(record, dict):
            continue

        home = record.get("home_team")
        away = record.get("away_team")

        prediction = record.get("prediction") or {}
        home = home or prediction.get("home_team")
        away = away or prediction.get("away_team")

        if not home or not away:
            continue

        fixture_count += 1

        actual = record.get("actual")
        if not isinstance(actual, dict):
            continue

        fixture_source_available = True

        finished = bool(actual.get("finished"))
        home_goals = actual.get("home_goals")
        away_goals = actual.get("away_goals")

        if (
            finished
            and home_goals is not None
            and away_goals is not None
        ):
            completed_fixture_count += 1
            completed.add(normalise_team_name(home))
            completed.add(normalise_team_name(away))

    # --------------------------------------------------------------------------
    # Fallback: infer completed clubs from genuine >0-minute official player rows
    # if fixture history does not yet contain usable attached result objects.
    # --------------------------------------------------------------------------
    completion_source = "fixture_prediction_history"

    if not completed:
        actual_bucket = actual_history.get(gw_key, {})
        teams_with_minutes = set()

        if isinstance(actual_bucket, dict):
            for actual_player in actual_bucket.values():
                if not isinstance(actual_player, dict):
                    continue

                mins = safe_float(actual_player.get("minutes"), 0.0) or 0.0
                team_name = normalise_team_name(actual_player.get("team_name"))

                if mins > 0 and team_name:
                    teams_with_minutes.add(team_name)

        if teams_with_minutes:
            completed = teams_with_minutes
            completion_source = "actual_player_minutes_fallback"

            # EPL has two clubs per fixture. This is only reporting coverage;
            # player eligibility is driven by the completed-team set itself.
            completed_fixture_count = len(completed) // 2

            # If the fixture archive contains 10 prediction records, preserve that
            # denominator. Otherwise infer the expected count from unique teams.
            if fixture_count <= 0:
                fixture_count = max(completed_fixture_count, 10)

    return {
        "completed_teams": completed,
        "fixture_count": fixture_count,
        "completed_fixture_count": completed_fixture_count,
        "completion_source": completion_source,
    }


# ==============================================================================
# MATCHING PREDICTIONS TO ACTUAL FPL RESULTS
# ==============================================================================

def build_actual_indexes(actual_bucket):
    """
    Build two indexes:
      1. exact FPL ID;
      2. normalised (name, team) fallback.

    The ID path is preferred whenever possible.
    """
    by_id = {}
    by_name_team = {}

    if not isinstance(actual_bucket, dict):
        return by_id, by_name_team

    for key, actual in actual_bucket.items():
        if not isinstance(actual, dict):
            continue

        pid = actual.get("id")
        if pid is not None:
            by_id[str(pid)] = actual

        fallback = name_team_key(actual)
        if fallback != ("", ""):
            by_name_team[fallback] = actual

    return by_id, by_name_team


def match_actual(prediction_key, predicted_player, by_id, by_name_team):
    """
    Robust player join.

    Order:
      1. archived player's own FPL ID;
      2. prediction dictionary key if it is numeric;
      3. normalised player name + team.

    This means Step 2 still works with the current GW2 archive where some
    prediction rows have `id: null`.
    """
    pid = predicted_player.get("id")

    if pid is not None and str(pid) in by_id:
        return by_id[str(pid)], "id"

    key_string = str(prediction_key)
    if key_string.isdigit() and key_string in by_id:
        return by_id[key_string], "key_id"

    fallback = name_team_key(predicted_player)
    if fallback in by_name_team:
        return by_name_team[fallback], "name_team"

    return None, None


# ==============================================================================
# METRIC HELPERS
# ==============================================================================

def mean(values):
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def mae(predicted, actual):
    pairs = [
        (float(p), float(a))
        for p, a in zip(predicted, actual)
        if p is not None and a is not None
    ]
    if not pairs:
        return None
    return sum(abs(p - a) for p, a in pairs) / len(pairs)


def rmse(predicted, actual):
    pairs = [
        (float(p), float(a))
        for p, a in zip(predicted, actual)
        if p is not None and a is not None
    ]
    if not pairs:
        return None
    return math.sqrt(
        sum((p - a) ** 2 for p, a in pairs) / len(pairs)
    )


def bias(predicted, actual):
    """
    Mean predicted - actual.

    Positive = model over-predicted.
    Negative = model under-predicted.
    """
    pairs = [
        (float(p), float(a))
        for p, a in zip(predicted, actual)
        if p is not None and a is not None
    ]
    if not pairs:
        return None
    return sum(p - a for p, a in pairs) / len(pairs)


def correlation(predicted, actual):
    pairs = [
        (float(p), float(a))
        for p, a in zip(predicted, actual)
        if p is not None and a is not None
    ]

    if len(pairs) < 3:
        return None

    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]

    x_mean = mean(xs)
    y_mean = mean(ys)

    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in pairs
    )
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)

    denominator = math.sqrt(x_var * y_var)
    if denominator <= 0:
        return None

    return numerator / denominator


def rounded(value, digits=4):
    if value is None:
        return None
    return round(float(value), digits)


def metric_block(rows):
    """
    Core xP/minutes/xG/xA evaluation for one collection of matched players.
    """
    xp_pred = [r["predicted_xp"] for r in rows]
    xp_act = [r["actual_points"] for r in rows]

    mins_pred = [r["expected_minutes"] for r in rows]
    mins_act = [r["actual_minutes"] for r in rows]

    xg_pred = [r["predicted_xg"] for r in rows]
    xg_act = [r["actual_xg"] for r in rows]

    xa_pred = [r["predicted_xa"] for r in rows]
    xa_act = [r["actual_xa"] for r in rows]

    xdc_rows = [
        r for r in rows
        if r.get("predicted_xdc") is not None
        and r.get("actual_defcon") is not None
        and str(r.get("position", "")).upper() != "GKP"
    ]
    xdc_pred = [r["predicted_xdc"] for r in xdc_rows]
    xdc_act = [r["actual_defcon"] for r in xdc_rows]

    return {
        "sample_size": len(rows),

        "xp": {
            "mean_predicted": rounded(mean(xp_pred)),
            "mean_actual": rounded(mean(xp_act)),
            "mae": rounded(mae(xp_pred, xp_act)),
            "rmse": rounded(rmse(xp_pred, xp_act)),
            "bias_predicted_minus_actual": rounded(bias(xp_pred, xp_act)),
            "correlation": rounded(correlation(xp_pred, xp_act)),
        },

        "minutes": {
            "mean_expected": rounded(mean(mins_pred)),
            "mean_actual": rounded(mean(mins_act)),
            "mae": rounded(mae(mins_pred, mins_act)),
            "rmse": rounded(rmse(mins_pred, mins_act)),
            "bias_expected_minus_actual": rounded(bias(mins_pred, mins_act)),
            "correlation": rounded(correlation(mins_pred, mins_act)),
        },

        "xg": {
            "mean_predicted": rounded(mean(xg_pred)),
            "mean_actual": rounded(mean(xg_act)),
            "mae": rounded(mae(xg_pred, xg_act)),
            "rmse": rounded(rmse(xg_pred, xg_act)),
            "bias_predicted_minus_actual": rounded(bias(xg_pred, xg_act)),
            "correlation": rounded(correlation(xg_pred, xg_act)),
        },

        "xa": {
            "mean_predicted": rounded(mean(xa_pred)),
            "mean_actual": rounded(mean(xa_act)),
            "mae": rounded(mae(xa_pred, xa_act)),
            "rmse": rounded(rmse(xa_pred, xa_act)),
            "bias_predicted_minus_actual": rounded(bias(xa_pred, xa_act)),
            "correlation": rounded(correlation(xa_pred, xa_act)),
        },

        "xdc": {
            "sample_size": len(xdc_rows),
            "mean_predicted": rounded(mean(xdc_pred)),
            "mean_actual": rounded(mean(xdc_act)),
            "mae": rounded(mae(xdc_pred, xdc_act)),
            "rmse": rounded(rmse(xdc_pred, xdc_act)),
            "bias_predicted_minus_actual": rounded(bias(xdc_pred, xdc_act)),
            "correlation": rounded(correlation(xdc_pred, xdc_act)),
            "source": "official_defensive_contribution",
        },
    }



def component_points_block(rows):
    """Compare archived model xP components with official FPL explain points.

    Existing GW1-5 snapshots predate component archiving, so their actual
    component mix is still reported but predicted-vs-actual component metrics
    become available prospectively from GW6 onward.
    """
    identifiers = [
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "goals_conceded",
        "saves",
        "defensive_contribution",
        "bonus",
        "yellow_cards",
        "red_cards",
        "own_goals",
        "penalties_saved",
        "penalties_missed",
    ]
    actual_totals = {key: 0.0 for key in identifiers}
    explain_rows = 0

    # Map official explain identifiers to the model's archived component names.
    model_map = {
        "minutes": "appearance",
        "goals_scored": "goal",
        "assists": "assist",
        "clean_sheets": "clean_sheet",
        "goals_conceded": "goals_conceded_penalty",
        "saves": "saves",
        "defensive_contribution": "defcon",
    }
    comparisons = {key: [] for key in model_map}

    for row in rows:
        actual_components = row.get("actual_point_components")
        if not isinstance(actual_components, dict):
            continue
        explain_rows += 1
        for key in identifiers:
            actual_totals[key] += safe_float(actual_components.get(key), 0.0) or 0.0

        predicted_components = row.get("predicted_xp_components")
        if not isinstance(predicted_components, dict) or not predicted_components:
            continue
        for actual_key, predicted_key in model_map.items():
            pred_val = safe_float(predicted_components.get(predicted_key), None)
            if pred_val is None:
                continue
            # The model archives goals_conceded_penalty as a positive penalty
            # magnitude, while official FPL explain records goals_conceded as
            # negative points. Compare like-for-like signs in the audit.
            if actual_key == "goals_conceded":
                pred_val = -abs(pred_val)
            act_val = safe_float(actual_components.get(actual_key), 0.0) or 0.0
            comparisons[actual_key].append((pred_val, act_val))

    actual_mean = {
        key: rounded(value / explain_rows) if explain_rows else None
        for key, value in actual_totals.items()
    }

    predicted_vs_actual = {}
    for key, pairs in comparisons.items():
        pred = [a for a, _ in pairs]
        act = [b for _, b in pairs]
        predicted_vs_actual[key] = {
            "sample_size": len(pairs),
            "mean_predicted_points": rounded(mean(pred)),
            "mean_actual_points": rounded(mean(act)),
            "mae": rounded(mae(pred, act)),
            "bias_predicted_minus_actual": rounded(bias(pred, act)),
        }

    return {
        "explain_row_count": explain_rows,
        "actual_component_mean_points_per_player_gw": actual_mean,
        "predicted_vs_actual": predicted_vs_actual,
        "note": (
            "Predicted component comparisons are prospective from snapshots that "
            "archive xp_components; older snapshots remain actual-only."
        ),
    }


def calibration_impact_metric_block(rows):
    """Score archived raw xP versus archived calibrated xP after actuals arrive."""
    eligible = [r for r in rows if r.get("raw_predicted_xp") is not None]
    if not eligible:
        return {
            "sample_size": 0,
            "changed_prediction_count": 0,
            "status": "raw_snapshot_unavailable",
            "raw": {},
            "calibrated": {},
            "change": {},
        }

    raw = [r["raw_predicted_xp"] for r in eligible]
    calibrated = [r["predicted_xp"] for r in eligible]
    actual = [r["actual_points"] for r in eligible]

    raw_mae = mae(raw, actual)
    cal_mae = mae(calibrated, actual)
    raw_rmse = rmse(raw, actual)
    cal_rmse = rmse(calibrated, actual)
    raw_bias = bias(raw, actual)
    cal_bias = bias(calibrated, actual)
    changed_n = sum(
        1 for r in eligible
        if abs(r["predicted_xp"] - r["raw_predicted_xp"]) > 1e-9
    )

    return {
        "sample_size": len(eligible),
        "changed_prediction_count": changed_n,
        "status": "calibration_applied" if changed_n else "neutral_or_pre_calibration_snapshot",
        "raw": {
            "mean_predicted": rounded(mean(raw)),
            "mae": rounded(raw_mae),
            "rmse": rounded(raw_rmse),
            "bias_predicted_minus_actual": rounded(raw_bias),
        },
        "calibrated": {
            "mean_predicted": rounded(mean(calibrated)),
            "mae": rounded(cal_mae),
            "rmse": rounded(cal_rmse),
            "bias_predicted_minus_actual": rounded(cal_bias),
        },
        "change": {
            "mae_delta_calibrated_minus_raw": rounded(cal_mae - raw_mae),
            "rmse_delta_calibrated_minus_raw": rounded(cal_rmse - raw_rmse),
            "absolute_bias_delta": rounded(abs(cal_bias) - abs(raw_bias)),
            "mae_improved": bool(cal_mae < raw_mae),
            "rmse_improved": bool(cal_rmse < raw_rmse),
            "absolute_bias_improved": bool(abs(cal_bias) < abs(raw_bias)),
        },
    }


def calibration_impact_breakdown(rows, key_func):
    buckets = defaultdict(list)
    for row in rows:
        key = key_func(row)
        if key is not None:
            buckets[str(key)].append(row)
    return {k: calibration_impact_metric_block(v) for k, v in buckets.items()}


def calibration_impact_by_position(rows):
    return calibration_impact_breakdown(
        rows, lambda r: str(r.get("position") or "UNKNOWN").upper()
    )


def calibration_impact_by_predicted_xp(rows):
    def bucket(row):
        value = safe_float(row.get("raw_predicted_xp"), None)
        if value is None:
            return None
        if value < 2: return "0-1.99"
        if value < 4: return "2-3.99"
        if value < 6: return "4-5.99"
        if value < 8: return "6-7.99"
        return "8+"
    return calibration_impact_breakdown(rows, bucket)


def calibration_impact_by_expected_minutes(rows):
    def bucket(row):
        value = safe_float(row.get("expected_minutes"), None)
        if value is None:
            return None
        if value < 30: return "0-29"
        if value < 60: return "30-59"
        if value < 75: return "60-74"
        return "75-90"
    return calibration_impact_breakdown(rows, bucket)


def position_breakdown(rows):
    groups = defaultdict(list)

    for row in rows:
        position = str(row.get("position") or "UNKNOWN").upper()
        groups[position].append(row)

    return {
        position: metric_block(group)
        for position, group in sorted(groups.items())
    }


def minute_bucket(row):
    expected = safe_float(row.get("expected_minutes"), 0.0) or 0.0

    if expected < 30:
        return "0-29"
    if expected < 60:
        return "30-59"
    if expected < 75:
        return "60-74"
    return "75-90"


def expected_minute_breakdown(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[minute_bucket(row)].append(row)

    ordered = ["0-29", "30-59", "60-74", "75-90"]

    return {
        bucket: metric_block(groups[bucket])
        for bucket in ordered
        if groups[bucket]
    }


def minute_error_bucket(row):
    """
    Classify how close expected minutes were to actual minutes.

    This is diagnostic only. It separates xP misses caused by role/minutes
    uncertainty from misses that occurred even when playing time was predicted
    reasonably well.
    """
    expected = safe_float(row.get("expected_minutes"), 0.0) or 0.0
    actual = safe_float(row.get("actual_minutes"), 0.0) or 0.0
    gap = abs(expected - actual)

    if gap <= 10:
        return "Within 10"
    if gap <= 25:
        return "11-25"
    if gap <= 45:
        return "26-45"
    return "46+"


def minute_error_breakdown(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[minute_error_bucket(row)].append(row)

    ordered = ["Within 10", "11-25", "26-45", "46+"]

    return {
        bucket: metric_block(groups[bucket])
        for bucket in ordered
        if groups[bucket]
    }


def role_vs_football_breakdown(rows):
    """
    Two broad diagnostic cohorts:

    - minutes_close: expected minutes within 15 of actual minutes
    - minutes_miss: expected minutes more than 15 away from actual minutes

    Comparing xP MAE/bias between these groups helps identify whether model error
    is primarily role/minutes uncertainty or football-event variance.
    """
    close = []
    miss = []

    for row in rows:
        expected = safe_float(row.get("expected_minutes"), 0.0) or 0.0
        actual = safe_float(row.get("actual_minutes"), 0.0) or 0.0

        if abs(expected - actual) <= 15:
            close.append(row)
        else:
            miss.append(row)

    return {
        "minutes_close": metric_block(close),
        "minutes_miss": metric_block(miss),
    }


def predicted_xp_bucket(row):
    """Diagnostic-only bucket based on archived pre-deadline xP."""
    xp = safe_float(row.get("predicted_xp"), 0.0) or 0.0

    if xp < 2.0:
        return "0-1.99"
    if xp < 4.0:
        return "2-3.99"
    if xp < 6.0:
        return "4-5.99"
    if xp < 8.0:
        return "6-7.99"
    return "8+"


def predicted_xp_breakdown(rows):
    """Group xP error by prediction band without changing calibration."""
    groups = defaultdict(list)

    for row in rows:
        groups[predicted_xp_bucket(row)].append(row)

    ordered = ["0-1.99", "2-3.99", "4-5.99", "6-7.99", "8+"]

    return {
        bucket: metric_block(groups[bucket])
        for bucket in ordered
        if groups[bucket]
    }


def price_bucket(row):
    raw = safe_float(row.get("price"), None)

    if raw is None:
        return "unknown"

    # Actual FPL history stores tenths, archived predictions may store either.
    price_m = raw / 10.0 if raw > 20 else raw

    if price_m < 5.0:
        return "<5.0"
    if price_m < 6.5:
        return "5.0-6.4"
    if price_m < 8.0:
        return "6.5-7.9"
    if price_m < 10.0:
        return "8.0-9.9"
    return "10.0+"


def price_breakdown(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[price_bucket(row)].append(row)

    ordered = [
        "<5.0",
        "5.0-6.4",
        "6.5-7.9",
        "8.0-9.9",
        "10.0+",
        "unknown",
    ]

    return {
        bucket: metric_block(groups[bucket])
        for bucket in ordered
        if groups[bucket]
    }


def biggest_misses(rows, n=20):
    """
    Pure audit table. No player-specific correction is generated from this.
    """
    ranked = sorted(
        rows,
        key=lambda r: abs(r["xp_error"]),
        reverse=True,
    )

    output = []

    for row in ranked[:n]:
        output.append({
            "player": row["web_name"],
            "team": row["team_name"],
            "position": row["position"],
            "predicted_xp": rounded(row["predicted_xp"], 2),
            "actual_points": rounded(row["actual_points"], 2),
            "error_predicted_minus_actual": rounded(row["xp_error"], 2),
            "expected_minutes": rounded(row["expected_minutes"], 1),
            "actual_minutes": rounded(row["actual_minutes"], 1),
            "predicted_xg": rounded(row["predicted_xg"], 3),
            "actual_xg": rounded(row["actual_xg"], 3),
            "predicted_xa": rounded(row["predicted_xa"], 3),
            "actual_xa": rounded(row["actual_xa"], 3),
        })

    return output


def directional_xp_misses(rows, direction, n=20):
    """
    Separate overprediction and underprediction audit tables.

    xp_error follows the existing convention:
        predicted_xP - actual_points

    direction="over":
        largest positive errors (predicted well, returned less)

    direction="under":
        most negative errors (predicted low, returned more)

    Diagnostic only; never creates player-specific corrections.
    """
    if direction == "over":
        candidates = [r for r in rows if r["xp_error"] > 0]
        ranked = sorted(candidates, key=lambda r: r["xp_error"], reverse=True)
    elif direction == "under":
        candidates = [r for r in rows if r["xp_error"] < 0]
        ranked = sorted(candidates, key=lambda r: r["xp_error"])
    else:
        raise ValueError("direction must be 'over' or 'under'")

    output = []

    for row in ranked[:n]:
        output.append({
            "player": row["web_name"],
            "team": row["team_name"],
            "position": row["position"],
            "predicted_xp": rounded(row["predicted_xp"], 2),
            "actual_points": rounded(row["actual_points"], 2),
            "error_predicted_minus_actual": rounded(row["xp_error"], 2),
            "expected_minutes": rounded(row["expected_minutes"], 1),
            "actual_minutes": rounded(row["actual_minutes"], 1),
            "predicted_xg": rounded(row["predicted_xg"], 3),
            "actual_xg": rounded(row["actual_xg"], 3),
            "predicted_xa": rounded(row["predicted_xa"], 3),
            "actual_xa": rounded(row["actual_xa"], 3),
        })

    return output


# ==============================================================================
# GAMEWEEK CALIBRATION
# ==============================================================================

def evaluate_gameweek(gw, prediction_history, actual_history, fixture_history):
    gw_key = str(int(gw))

    prediction_store = prediction_history.get(gw_key, {})
    if not isinstance(prediction_store, dict):
        return None

    # [KEYWORD: PLAYER_CALIBRATION_CAUSALITY] Unknown/post-cutoff rows are excluded.
    snapshot = select_player_snapshot(prediction_store, fixture_history.get(gw_key, {}))

    if not isinstance(snapshot, dict):
        return None

    predicted_players = snapshot.get("players", {})
    actual_bucket = actual_history.get(gw_key, {})

    if not isinstance(predicted_players, dict):
        return None

    if not isinstance(actual_bucket, dict) or not actual_bucket:
        # Prediction exists, but the GW has no official player outcomes yet.
        return {
            "gameweek": int(gw),
            "status": "awaiting_actual_data",
            "prediction_snapshot": PREDICTION_SNAPSHOT,
            "prediction_saved_at_utc": snapshot.get("saved_at_utc"),
            "predicted_player_count": len(predicted_players),
            "matched_player_count": 0,
        }

    by_id, by_name_team = build_actual_indexes(actual_bucket)

    completion = completed_teams_for_gameweek(
        fixture_history,
        actual_history,
        gw,
    )
    completed_teams = completion["completed_teams"]

    matched_rows = []
    pending_fixture_predictions = []
    match_methods = defaultdict(int)
    unmatched_predictions = []

    for prediction_key, pred in predicted_players.items():
        if not isinstance(pred, dict):
            continue

        pred_team = normalise_team_name(pred.get("team_name"))

        # Do not judge a player until that club's fixture is officially finished.
        if pred_team not in completed_teams:
            pending_fixture_predictions.append({
                "key": str(prediction_key),
                "player": pred.get("web_name"),
                "team": pred.get("team_name"),
            })
            continue

        actual, method = match_actual(
            prediction_key,
            pred,
            by_id,
            by_name_team,
        )

        if actual is None:
            unmatched_predictions.append({
                "key": str(prediction_key),
                "player": pred.get("web_name"),
                "team": pred.get("team_name"),
            })
            continue

        match_methods[method] += 1

        predicted_xp = safe_float(pred.get("predicted_xp"), 0.0) or 0.0
        raw_predicted_xp = safe_float(pred.get("raw_predicted_xp"), predicted_xp)
        if raw_predicted_xp is None:
            raw_predicted_xp = predicted_xp
        actual_points = safe_float(actual.get("total_points"), 0.0) or 0.0

        row = {
            "prediction_key": str(prediction_key),
            "id": actual.get("id", pred.get("id")),
            "web_name": pred.get("web_name") or actual.get("web_name"),
            "team_name": pred.get("team_name") or actual.get("team_name"),
            "position": (
                pred.get("position")
                or actual.get("position")
                or "UNKNOWN"
            ),

            "predicted_xp": predicted_xp,
            "raw_predicted_xp": raw_predicted_xp,
            "actual_points": actual_points,
            "xp_error": predicted_xp - actual_points,
            "raw_xp_error": raw_predicted_xp - actual_points,

            "expected_minutes": safe_float(
                pred.get("expected_minutes"),
                0.0,
            ) or 0.0,
            "actual_minutes": safe_float(
                actual.get("minutes"),
                0.0,
            ) or 0.0,

            "predicted_xg": safe_float(pred.get("predicted_xg"), 0.0),
            "raw_predicted_xg": safe_float(pred.get("raw_predicted_xg"), pred.get("predicted_xg")),
            "actual_xg": safe_float(actual.get("expected_goals"), 0.0),

            "predicted_xa": safe_float(pred.get("predicted_xa"), 0.0),
            "raw_predicted_xa": safe_float(pred.get("raw_predicted_xa"), pred.get("predicted_xa")),
            "actual_xa": safe_float(actual.get("expected_assists"), 0.0),

            "predicted_xdc": safe_float(pred.get("predicted_xdc"), None),
            "predicted_dc_xp": safe_float(pred.get("predicted_dc_xp"), None),
            "predicted_xp_components": (
                pred.get("xp_components", {})
                if isinstance(pred.get("xp_components", {}), dict)
                else {}
            ),
            "actual_defcon": safe_float(
                actual.get("defensive_contribution"), None
            ),
            "actual_point_components": explain_point_components(
                actual.get("explain")
            ),

            "price": (
                pred.get("now_cost_m")
                if pred.get("now_cost_m") is not None
                else actual.get("value", pred.get("now_cost"))
            ),

            "team_fdr": pred.get("team_fdr"),
            "opponent_fdr": pred.get("opponent_fdr"),
            "fixture_cs_prob": pred.get("fixture_cs_prob"),
            "fixture_team_xg": pred.get("fixture_team_xg"),
            "fixture_opponent_xg": pred.get("fixture_opponent_xg"),

            "actual_goals": safe_int(actual.get("goals_scored")),
            "actual_assists": safe_int(actual.get("assists")),
            "actual_clean_sheet": safe_int(actual.get("clean_sheets")),
            "actual_bonus": safe_int(actual.get("bonus")),
            "actual_bps": safe_int(actual.get("bps")),
            "actual_started": safe_int(actual.get("starts")),
        }

        matched_rows.append(row)

    played_rows = [
        r for r in matched_rows
        if r["actual_minutes"] >= MIN_PLAYED_MINUTES
    ]

    return {
        "gameweek": int(gw),
        "status": "evaluated",
        "prediction_snapshot": PREDICTION_SNAPSHOT,
        "prediction_saved_at_utc": snapshot.get("saved_at_utc"),
        "prediction_run_count": prediction_store.get("run_count"),

        "coverage": {
            "predicted_player_count": len(predicted_players),
            "actual_player_rows": len(actual_bucket),

            "fixture_count": completion["fixture_count"],
            "completed_fixture_count": completion["completed_fixture_count"],
            "pending_fixture_count": max(
                0,
                completion["fixture_count"] - completion["completed_fixture_count"],
            ),
            "completion_source": completion["completion_source"],

            "eligible_player_count": len(matched_rows) + len(unmatched_predictions),
            "pending_fixture_player_count": len(pending_fixture_predictions),

            "matched_player_count": len(matched_rows),
            "played_matched_player_count": len(played_rows),
            "unmatched_prediction_count": len(unmatched_predictions),

            "match_methods": dict(match_methods),
            "unmatched_predictions_sample": unmatched_predictions[:20],
            "pending_fixture_players_sample": pending_fixture_predictions[:20],
        },

        # Everybody with an official GW history row. This includes genuine
        # non-appearances, which matter because expected-minutes errors should be
        # penalised rather than silently removed.
        "all_matched_players": metric_block(matched_rows),

        # Useful secondary view that isolates on-pitch performance from selection
        # / availability misses.
        "players_who_played": metric_block(played_rows),
        "point_components": component_points_block(matched_rows),

        "by_position": position_breakdown(matched_rows),
        "by_predicted_xp": predicted_xp_breakdown(matched_rows),
        "by_expected_minutes": expected_minute_breakdown(matched_rows),
        "by_minute_error": minute_error_breakdown(matched_rows),
        "role_vs_football": role_vs_football_breakdown(matched_rows),
        "by_price": price_breakdown(matched_rows),

        "calibration_impact": {
            "overall": calibration_impact_metric_block(matched_rows),
            "by_position": calibration_impact_by_position(matched_rows),
            "by_predicted_xp": calibration_impact_by_predicted_xp(matched_rows),
            "by_expected_minutes": calibration_impact_by_expected_minutes(matched_rows),
            "note": "Raw and calibrated xP were both archived before the Gameweek finished.",
        },

        "largest_xp_misses": biggest_misses(matched_rows, n=20),
        "largest_overpredictions": directional_xp_misses(matched_rows, "over", n=20),
        "largest_underpredictions": directional_xp_misses(matched_rows, "under", n=20),

    }


# ==============================================================================
# SEASON-TO-DATE AGGREGATION
# ==============================================================================

def rebuild_rows_for_season(prediction_history, actual_history, fixture_history):
    """
    Rebuild matched player rows across all Gameweeks so season-level diagnostics
    are calculated from raw observations rather than averaging GW averages.
    """
    season_rows = []
    completed_gws = []

    for gw_key in sorted(
        prediction_history.keys(),
        key=lambda x: int(x) if str(x).isdigit() else 999,
    ):
        if not str(gw_key).isdigit():
            continue

        snapshot_store = prediction_history.get(str(gw_key), {})
        if not isinstance(snapshot_store, dict):
            continue

        snapshot = select_player_snapshot(snapshot_store, fixture_history.get(str(gw_key), {}))

        actual_bucket = actual_history.get(str(gw_key), {})
        if (
            not isinstance(snapshot, dict)
            or not isinstance(actual_bucket, dict)
            or not actual_bucket
        ):
            continue

        predicted_players = snapshot.get("players", {})
        if not isinstance(predicted_players, dict):
            continue

        by_id, by_name_team = build_actual_indexes(actual_bucket)

        completion = completed_teams_for_gameweek(
            fixture_history,
            actual_history,
            int(gw_key),
        )
        completed_teams = completion["completed_teams"]

        gw_rows = []

        for prediction_key, pred in predicted_players.items():
            if not isinstance(pred, dict):
                continue

            if normalise_team_name(pred.get("team_name")) not in completed_teams:
                continue

            actual, _ = match_actual(
                prediction_key,
                pred,
                by_id,
                by_name_team,
            )

            if actual is None:
                continue

            pred_xp = safe_float(pred.get("predicted_xp"), 0.0) or 0.0
            raw_pred_xp = safe_float(pred.get("raw_predicted_xp"), pred_xp)
            if raw_pred_xp is None:
                raw_pred_xp = pred_xp
            act_pts = safe_float(actual.get("total_points"), 0.0) or 0.0

            gw_rows.append({
                "gameweek": int(gw_key),
                "web_name": pred.get("web_name") or actual.get("web_name"),
                "team_name": pred.get("team_name") or actual.get("team_name"),
                "position": pred.get("position") or actual.get("position") or "UNKNOWN",
                "predicted_xp": pred_xp,
                "raw_predicted_xp": raw_pred_xp,
                "actual_points": act_pts,
                "xp_error": pred_xp - act_pts,
                "raw_xp_error": raw_pred_xp - act_pts,
                "expected_minutes": safe_float(pred.get("expected_minutes"), 0.0) or 0.0,
                "actual_minutes": safe_float(actual.get("minutes"), 0.0) or 0.0,
                "predicted_xg": safe_float(pred.get("predicted_xg"), 0.0),
                "raw_predicted_xg": safe_float(pred.get("raw_predicted_xg"), pred.get("predicted_xg")),
                "actual_xg": safe_float(actual.get("expected_goals"), 0.0),
                "predicted_xa": safe_float(pred.get("predicted_xa"), 0.0),
                "raw_predicted_xa": safe_float(pred.get("raw_predicted_xa"), pred.get("predicted_xa")),
                "actual_xa": safe_float(actual.get("expected_assists"), 0.0),
                "predicted_xdc": safe_float(pred.get("predicted_xdc"), None),
                "predicted_dc_xp": safe_float(pred.get("predicted_dc_xp"), None),
                "predicted_xp_components": (
                    pred.get("xp_components", {})
                    if isinstance(pred.get("xp_components", {}), dict)
                    else {}
                ),
                "actual_defcon": safe_float(
                    actual.get("defensive_contribution"), None
                ),
                "actual_point_components": explain_point_components(
                    actual.get("explain")
                ),
                "price": (
                    pred.get("now_cost_m")
                    if pred.get("now_cost_m") is not None
                    else actual.get("value", pred.get("now_cost"))
                ),
            })

        if gw_rows:
            completed_gws.append(int(gw_key))
            season_rows.extend(gw_rows)

    return season_rows, completed_gws


def calibration_readiness(completed_gws, rows):
    """
    Describe how much authority historical residual calibration currently has.

    Important distinction:
    - learning starts after the first completed Gameweek;
    - early learning is deliberately tiny and heavily shrunk;
    - GW6 is the full bounded-calibration gate, not the first point at which
      historical information is allowed to influence the model.
    """
    gw_count = len(completed_gws)
    observation_count = len(rows)

    if gw_count <= 0:
        stage = "NO_COMPLETED_GWS"
        note = (
            "No completed Gameweek is available, so residual calibration is neutral."
        )
        automatic_enabled = False
    elif gw_count < 3:
        stage = "EARLY_PROGRESSIVE_CALIBRATION"
        note = (
            "Historical residuals are influencing the next prediction with extremely "
            "low authority and strong shrinkage. Live role/minutes evidence remains "
            "the dominant current-season learning signal."
        )
        automatic_enabled = True
    elif gw_count < 6:
        stage = "PROGRESSIVE_CALIBRATION"
        note = (
            "Multiple completed Gameweeks are available. Residual calibration gains "
            "authority gradually, but remains more conservative than the normal "
            "GW6+ bounded layer."
        )
        automatic_enabled = True
    elif gw_count < 10:
        stage = "BOUNDED_CALIBRATION"
        note = (
            "The normal bounded calibration gate has been reached. Universal "
            "population-level corrections may operate within the established caps."
        )
        automatic_enabled = True
    else:
        stage = "MATURE_BOUNDED_CALIBRATION"
        note = (
            "A larger season sample is available. Bounded residual calibration is "
            "active, while broader weight changes should still require validation."
        )
        automatic_enabled = True

    return {
        "stage": stage,
        "completed_gameweeks": gw_count,
        "matched_player_observations": observation_count,
        "automatic_adjustments_enabled": automatic_enabled,
        "full_bounded_gate_gameweeks": 6,
        "note": note,
    }


# ==============================================================================
# STEP 7 — BOUNDED PLAYER CALIBRATION RECOMMENDATIONS
# ==============================================================================
# IMPORTANT
# ---------
# These are population-level corrections only.
#
# NEVER:
#   - reward an individual player for hauling;
#   - punish an individual player for blanking;
#   - create club-specific corrections;
#   - create fixture-specific corrections.
#
# Corrections are learned from broad groups and strongly shrunk toward neutral.
# ==============================================================================

# Residual learning starts after GW1, but with tiny authority.
# GW6 remains the point where the normal bounded caps are reached.
CALIBRATION_MIN_GWS_TO_APPLY = 1
CALIBRATION_FULL_GATE_GW = 6

# Minimum position sample required before any residual factor can act.
# Reliability is still separately shrunk toward 1.0 using the larger target
# samples below, so early small groups cannot dominate.
CALIBRATION_MIN_EARLY_POSITION_SAMPLE = 12
CALIBRATION_MIN_PLAYED_POSITION_SAMPLE = 40
CALIBRATION_MIN_XP_POSITION_SAMPLE = 50

# Progressive caps. These are maximum deviations BEFORE sample-size shrinkage.
# Therefore the realised change is usually smaller, especially in early GWs.
CALIBRATION_XG_XA_MAX_DEVIATION_GW1 = 0.015
CALIBRATION_XG_XA_MAX_DEVIATION_GW2 = 0.025
CALIBRATION_XG_XA_MAX_DEVIATION_GW3 = 0.040
CALIBRATION_XG_XA_MAX_DEVIATION_GW4 = 0.055
CALIBRATION_XG_XA_MAX_DEVIATION_GW5 = 0.070
CALIBRATION_XG_XA_MAX_DEVIATION_GW6_9 = 0.080
CALIBRATION_XG_XA_MAX_DEVIATION_GW10_PLUS = 0.120

CALIBRATION_XP_MAX_DEVIATION_GW1 = 0.0075
CALIBRATION_XP_MAX_DEVIATION_GW2 = 0.0125
CALIBRATION_XP_MAX_DEVIATION_GW3 = 0.0200
CALIBRATION_XP_MAX_DEVIATION_GW4 = 0.0275
CALIBRATION_XP_MAX_DEVIATION_GW5 = 0.0350
CALIBRATION_XP_MAX_DEVIATION_GW6_9 = 0.0400
CALIBRATION_XP_MAX_DEVIATION_GW10_PLUS = 0.0700


def _mean(values):
    values = [
        safe_float(v, None)
        for v in values
    ]
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def _bounded_ratio(actual_mean, predicted_mean, max_deviation):
    """
    Convert mean actual / mean predicted into a conservative multiplicative
    correction. Tiny denominators are ignored rather than amplified.
    """
    if actual_mean is None or predicted_mean is None:
        return 1.0

    if abs(predicted_mean) < 0.01:
        return 1.0

    raw = actual_mean / predicted_mean
    lo = 1.0 - max_deviation
    hi = 1.0 + max_deviation
    return max(lo, min(hi, raw))


def _shrink_factor(raw_factor, sample_size, target_sample):
    """
    Shrink factor back toward 1.0 until the group has a useful sample.
    """
    if sample_size <= 0:
        return 1.0

    reliability = max(
        0.0,
        min(1.0, float(sample_size) / float(max(1, target_sample))),
    )
    return 1.0 + ((raw_factor - 1.0) * reliability)


def build_bounded_calibration(season_rows, completed_gws):
    """
    Build universal player-model corrections.

    xG/xA:
      - learned only from players who actually played;
      - grouped by position;
      - prevents role/nonappearance misses from contaminating per-appearance
        attacking-rate calibration.

    xP:
      - also learned from played players and grouped by position;
      - deliberately much smaller than xG/xA corrections because FPL points are
        noisy and contain goals, assists, bonus, cards and clean-sheet variance.

    Progressive authority:
      - GW0: neutral
      - GW1: extremely small residual correction
      - GW2-GW5: authority rises gradually
      - GW6-GW9: normal bounded calibration
      - GW10+: slightly wider, still conservative bounds

    This means every completed Gameweek can help the next prediction without
    allowing one noisy week to rewrite the football model.
    """
    gw_count = len(completed_gws)

    if gw_count >= 10:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW10_PLUS
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW10_PLUS
    elif gw_count >= 6:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW6_9
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW6_9
    elif gw_count == 5:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW5
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW5
    elif gw_count == 4:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW4
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW4
    elif gw_count == 3:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW3
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW3
    elif gw_count == 2:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW2
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW2
    elif gw_count == 1:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW1
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW1
    else:
        x_rate_cap = 0.0
        xp_cap = 0.0

    enabled = gw_count >= CALIBRATION_MIN_GWS_TO_APPLY

    played_rows = [
        r for r in season_rows
        if safe_float(r.get("actual_minutes"), 0.0) >= MIN_PLAYED_MINUTES
    ]

    by_position = {}
    positions = ["GKP", "DEF", "MID", "FWD"]

    for position in positions:
        rows = [
            r for r in played_rows
            if str(r.get("position", "")).upper() == position
        ]

        n = len(rows)

        pred_xg = _mean(r.get("predicted_xg") for r in rows)
        act_xg = _mean(r.get("actual_xg") for r in rows)
        pred_xa = _mean(r.get("predicted_xa") for r in rows)
        act_xa = _mean(r.get("actual_xa") for r in rows)
        pred_xp = _mean(r.get("predicted_xp") for r in rows)
        act_xp = _mean(r.get("actual_points") for r in rows)

        xg_raw = _bounded_ratio(act_xg, pred_xg, x_rate_cap)
        xa_raw = _bounded_ratio(act_xa, pred_xa, x_rate_cap)
        xp_raw = _bounded_ratio(act_xp, pred_xp, xp_cap)

        xg_factor = _shrink_factor(
            xg_raw,
            n,
            CALIBRATION_MIN_PLAYED_POSITION_SAMPLE,
        )
        xa_factor = _shrink_factor(
            xa_raw,
            n,
            CALIBRATION_MIN_PLAYED_POSITION_SAMPLE,
        )
        xp_factor = _shrink_factor(
            xp_raw,
            n,
            CALIBRATION_MIN_XP_POSITION_SAMPLE,
        )

        # Goalkeepers do not use attacking xG/xA calibration.
        if position == "GKP":
            xg_factor = 1.0
            xa_factor = 1.0

        # Progressive residual learning can begin early once a position has a
        # modest sample. The factor itself is still shrunk using the larger
        # 40/50-player reliability targets, and the early-GW caps are tiny.
        attack_group_ready = (
            enabled
            and n >= CALIBRATION_MIN_EARLY_POSITION_SAMPLE
        )
        xp_group_ready = (
            enabled
            and n >= CALIBRATION_MIN_EARLY_POSITION_SAMPLE
        )

        by_position[position] = {
            "played_sample_size": n,

            "xg": {
                "mean_predicted": round(pred_xg, 4) if pred_xg is not None else None,
                "mean_actual": round(act_xg, 4) if act_xg is not None else None,
                "factor": round(xg_factor if attack_group_ready else 1.0, 4),
                "candidate_factor": round(xg_factor, 4),
                "ready": bool(attack_group_ready),
            },

            "xa": {
                "mean_predicted": round(pred_xa, 4) if pred_xa is not None else None,
                "mean_actual": round(act_xa, 4) if act_xa is not None else None,
                "factor": round(xa_factor if attack_group_ready else 1.0, 4),
                "candidate_factor": round(xa_factor, 4),
                "ready": bool(attack_group_ready),
            },

            "xp": {
                "mean_predicted": round(pred_xp, 4) if pred_xp is not None else None,
                "mean_actual": round(act_xp, 4) if act_xp is not None else None,
                "factor": round(xp_factor if xp_group_ready else 1.0, 4),
                "candidate_factor": round(xp_factor, 4),
                "ready": bool(xp_group_ready),
            },
        }

    return {
        "version": "step7_progressive_population_v2",
        "enabled": bool(enabled),
        "completed_gameweeks": gw_count,
        "minimum_gameweeks_to_apply": CALIBRATION_MIN_GWS_TO_APPLY,
        "full_bounded_gate_gameweeks": CALIBRATION_FULL_GATE_GW,

        "scope": {
            "player_specific": False,
            "team_specific": False,
            "fixture_specific": False,
            "grouping": "position",
            "xg_xa_source": "players_who_played",
            "xp_source": "players_who_played",
        },

        "bounds": {
            "xg_xa_max_deviation": x_rate_cap,
            "xp_max_deviation": xp_cap,
        },

        "by_position": by_position,

        "note": (
            "Residual calibration starts after the first completed Gameweek with "
            "very low authority, then increases progressively toward the normal "
            "GW6+ bounded caps. Role/minutes also continue to learn directly from "
            "live starts, appearances and minutes."
        ),
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=== Step 2: Player Model Calibration Audit ===")

    prediction_history = load_json(PREDICTION_HISTORY_FILE)
    actual_history = load_json(ACTUAL_HISTORY_FILE)
    fixture_history = load_json(FIXTURE_HISTORY_FILE)

    prediction_gws = sorted(
        int(k)
        for k in prediction_history.keys()
        if str(k).isdigit()
    )

    if not prediction_gws:
        raise RuntimeError(
            "No Gameweeks found in player_prediction_history.json."
        )

    per_gameweek = {}

    for gw in prediction_gws:
        result = evaluate_gameweek(
            gw,
            prediction_history,
            actual_history,
            fixture_history,
        )

        if result is None:
            continue

        per_gameweek[str(gw)] = result

        if result.get("status") == "evaluated":
            coverage = result["coverage"]
            xp = result["all_matched_players"]["xp"]

            print(
                f"GW{gw}: fixtures "
                f"{coverage['completed_fixture_count']}/{coverage['fixture_count']} complete | "
                f"matched {coverage['matched_player_count']} players | "
                f"pending players {coverage['pending_fixture_player_count']} | "
                f"xP MAE {xp['mae']} | "
                f"xP bias {xp['bias_predicted_minus_actual']}"
            )
        else:
            print(f"GW{gw}: awaiting actual data")

    season_rows, completed_gws = rebuild_rows_for_season(
        prediction_history,
        actual_history,
        fixture_history,
    )

    season_played_rows = [
        r for r in season_rows
        if r["actual_minutes"] >= MIN_PLAYED_MINUTES
    ]

    season_to_date = {
        "completed_gameweeks_used": completed_gws,
        "all_matched_players": metric_block(season_rows),
        "players_who_played": metric_block(season_played_rows),
        "point_components": component_points_block(season_rows),
        "by_position": position_breakdown(season_rows),
        "by_predicted_xp": predicted_xp_breakdown(season_rows),
        "by_expected_minutes": expected_minute_breakdown(season_rows),

        # Pass 5F diagnostic-only error-source views.
        "by_minute_error": minute_error_breakdown(season_rows),
        "role_vs_football": role_vs_football_breakdown(season_rows),

        "by_price": price_breakdown(season_rows),

        "calibration_impact": {
            "overall": calibration_impact_metric_block(season_rows),
            "by_position": calibration_impact_by_position(season_rows),
            "by_predicted_xp": calibration_impact_by_predicted_xp(season_rows),
            "by_expected_minutes": calibration_impact_by_expected_minutes(season_rows),
        },

        "largest_xp_misses": biggest_misses(season_rows, n=30),

        # Keep overprediction and underprediction separate at season level too.
        # History reads these season-to-date keys.
        "largest_overpredictions": directional_xp_misses(
            season_rows,
            "over",
            n=20,
        ),
        "largest_underpredictions": directional_xp_misses(
            season_rows,
            "under",
            n=20,
        ),

        "readiness": calibration_readiness(
            completed_gws,
            season_rows,
        ),

        # Step 7: machine-readable, bounded correction layer consumed by
        # generate_predictions.py. At GW1 this is present but disabled.
        "bounded_calibration": build_bounded_calibration(
            season_rows,
            completed_gws,
        ),
    }

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_version": "step7_bounded_feedback_v1",
        "prediction_snapshot_used": PREDICTION_SNAPSHOT,

        "policy": {
            "mode": (
                "BOUNDED_POPULATION_CALIBRATION"
                if season_to_date["bounded_calibration"].get("enabled", False)
                else "DIAGNOSTIC_ONLY"
            ),
            "changes_predictions": bool(
                season_to_date["bounded_calibration"].get("enabled", False)
            ),
            "changes_fixture_model": False,
            "player_specific_adjustments": False,
            "automatic_adjustments_enabled": bool(
                season_to_date["bounded_calibration"].get("enabled", False)
            ),
            "explanation": (
                "Calibration diagnostics are measured from archived predictions. "
                "When the bounded population gate is enabled, universal position-"
                "level xG/xA factors are consumed by generate_predictions.py within "
                "the established caps; no player/team-specific correction is used."
            ),
        },

        "per_gameweek": per_gameweek,
        "season_to_date": season_to_date,
    }

    from utils.captaincy_tracking import learn_captaincy_policy
    target_gw=max(completed_gws,default=0)+1
    output['captaincy_learning']=learn_captaincy_policy(target_gw)
    from utils.prediction_review import learn_bench_policy
    output['bench_learning']=learn_bench_policy(target_gw)
    print('Bench policy:',output['bench_learning']['selected_bench_policy'],
          '|',output['bench_learning']['reason'])
    print('Captaincy policy:',output['captaincy_learning']['selected_policy'],
          '|',output['captaincy_learning']['reason'])
    _atomic_write_json(OUTPUT_FILE, output, indent=2, ensure_ascii=False)

    print()
    print(f"Saved calibration audit -> {OUTPUT_FILE}")
    print(
        "Readiness:",
        season_to_date["readiness"]["stage"],
    )
    print(
        "Automatic model adjustments:",
        "ENABLED"
        if season_to_date["readiness"]["automatic_adjustments_enabled"]
        else "DISABLED",
    )


if __name__ == "__main__":
    main()
