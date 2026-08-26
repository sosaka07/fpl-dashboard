"""
STEP 2 — PLAYER MODEL CALIBRATION / AUDIT
=========================================

This script compares archived PRE-DEADLINE player predictions with official
current-season FPL outcomes.

INPUT FILES
-----------
1. player_prediction_history.json
   - Created by generate_predictions.py.
   - Stores each Gameweek's `canonical` and `latest` full-player snapshots.
   - Calibration uses `latest` by default because that is the final model view
     closest to the deadline.

2. fpl_actual_history_26_27.json
   - Created by fetch_fpl_data.py.
   - Stores official per-player, per-Gameweek FPL outcomes.

OUTPUT FILE
-----------
model_calibration.json

IMPORTANT
---------
This script is DIAGNOSTIC ONLY in Step 2.

It DOES NOT:
- modify generate_predictions.py;
- modify predicted xP/xG/xA/xDC;
- change any fixture-model weight;
- boost or punish individual players;
- use one Gameweek to retune the model.

The goal is to build a clean evidence base first. Later, after enough completed
Gameweeks exist, the calibration file can support small universal adjustments.
"""

import json
import math
import os
import re
import statistics
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone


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
    }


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


# ==============================================================================
# GAMEWEEK CALIBRATION
# ==============================================================================

def evaluate_gameweek(gw, prediction_history, actual_history, fixture_history):
    gw_key = str(int(gw))

    prediction_store = prediction_history.get(gw_key, {})
    if not isinstance(prediction_store, dict):
        return None

    snapshot = prediction_store.get(PREDICTION_SNAPSHOT)
    if not isinstance(snapshot, dict):
        snapshot = prediction_store.get("canonical")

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
            "actual_points": actual_points,
            "xp_error": predicted_xp - actual_points,

            "expected_minutes": safe_float(
                pred.get("expected_minutes"),
                0.0,
            ) or 0.0,
            "actual_minutes": safe_float(
                actual.get("minutes"),
                0.0,
            ) or 0.0,

            "predicted_xg": safe_float(pred.get("predicted_xg"), 0.0),
            "actual_xg": safe_float(actual.get("expected_goals"), 0.0),

            "predicted_xa": safe_float(pred.get("predicted_xa"), 0.0),
            "actual_xa": safe_float(actual.get("expected_assists"), 0.0),

            "predicted_xdc": safe_float(pred.get("predicted_xdc"), None),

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

        "by_position": position_breakdown(matched_rows),
        "by_expected_minutes": expected_minute_breakdown(matched_rows),
        "by_price": price_breakdown(matched_rows),

        "largest_xp_misses": biggest_misses(matched_rows, n=20),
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

        snapshot = snapshot_store.get(PREDICTION_SNAPSHOT)
        if not isinstance(snapshot, dict):
            snapshot = snapshot_store.get("canonical")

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
            act_pts = safe_float(actual.get("total_points"), 0.0) or 0.0

            gw_rows.append({
                "gameweek": int(gw_key),
                "web_name": pred.get("web_name") or actual.get("web_name"),
                "team_name": pred.get("team_name") or actual.get("team_name"),
                "position": pred.get("position") or actual.get("position") or "UNKNOWN",
                "predicted_xp": pred_xp,
                "actual_points": act_pts,
                "xp_error": pred_xp - act_pts,
                "expected_minutes": safe_float(pred.get("expected_minutes"), 0.0) or 0.0,
                "actual_minutes": safe_float(actual.get("minutes"), 0.0) or 0.0,
                "predicted_xg": safe_float(pred.get("predicted_xg"), 0.0),
                "actual_xg": safe_float(actual.get("expected_goals"), 0.0),
                "predicted_xa": safe_float(pred.get("predicted_xa"), 0.0),
                "actual_xa": safe_float(actual.get("expected_assists"), 0.0),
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
    Step 2 deliberately does not apply corrections.

    These labels are informational thresholds for future work:
      <4 GWs  -> collect only;
      4-5     -> diagnostics becoming useful;
      6-9     -> bounded calibration can be considered;
      10+     -> stronger model-weight review becomes reasonable.
    """
    gw_count = len(completed_gws)
    observation_count = len(rows)

    if gw_count < 4:
        stage = "COLLECT_ONLY"
        note = (
            "Too little season data for global retuning. Use live player evidence "
            "inside the existing model, but do not apply calibration multipliers."
        )
    elif gw_count < 6:
        stage = "DIAGNOSTIC"
        note = (
            "Persistent biases can now be monitored, but automatic correction "
            "should remain disabled."
        )
    elif gw_count < 10:
        stage = "BOUNDED_CALIBRATION_CANDIDATE"
        note = (
            "If the same bias persists across several Gameweeks, small universal "
            "bounded corrections may be justified."
        )
    else:
        stage = "WEIGHT_REVIEW_READY"
        note = (
            "There is now enough season evidence to evaluate broader model "
            "weights alongside out-of-sample performance."
        )

    return {
        "stage": stage,
        "completed_gameweeks": gw_count,
        "matched_player_observations": observation_count,
        "automatic_adjustments_enabled": False,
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

CALIBRATION_MIN_GWS_TO_APPLY = 6
CALIBRATION_MIN_PLAYED_POSITION_SAMPLE = 40
CALIBRATION_MIN_XP_POSITION_SAMPLE = 50

# Bounded authority. Even after enough data, calibration remains a small layer
# on top of the football model rather than replacing it.
CALIBRATION_XG_XA_MAX_DEVIATION_GW6_9 = 0.08
CALIBRATION_XG_XA_MAX_DEVIATION_GW10_PLUS = 0.12
CALIBRATION_XP_MAX_DEVIATION_GW6_9 = 0.04
CALIBRATION_XP_MAX_DEVIATION_GW10_PLUS = 0.07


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

    Application gate:
      - <6 completed GWs: OFF
      - 6-9 completed GWs: very small bounded corrections
      - 10+ completed GWs: slightly wider, still conservative bounds
    """
    gw_count = len(completed_gws)

    if gw_count >= 10:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW10_PLUS
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW10_PLUS
    else:
        x_rate_cap = CALIBRATION_XG_XA_MAX_DEVIATION_GW6_9
        xp_cap = CALIBRATION_XP_MAX_DEVIATION_GW6_9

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

        # No group is allowed to apply until both the season-level gate and
        # group-level minimum sample are satisfied.
        attack_group_ready = (
            enabled
            and n >= CALIBRATION_MIN_PLAYED_POSITION_SAMPLE
        )
        xp_group_ready = (
            enabled
            and n >= CALIBRATION_MIN_XP_POSITION_SAMPLE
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
        "version": "step7_bounded_population_v1",
        "enabled": bool(enabled),
        "completed_gameweeks": gw_count,
        "minimum_gameweeks_to_apply": CALIBRATION_MIN_GWS_TO_APPLY,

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
            "Factors are applied only after enough completed Gameweeks and enough "
            "played observations exist. Role/minutes continue to learn separately "
            "from live starts, appearances and minutes."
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
        "by_position": position_breakdown(season_rows),
        "by_expected_minutes": expected_minute_breakdown(season_rows),
        "by_price": price_breakdown(season_rows),
        "largest_xp_misses": biggest_misses(season_rows, n=30),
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
            "mode": "DIAGNOSTIC_ONLY",
            "changes_predictions": False,
            "changes_fixture_model": False,
            "player_specific_adjustments": False,
            "automatic_adjustments_enabled": False,
            "explanation": (
                "Step 2 measures prediction error. It does not alter any model "
                "coefficient. Future corrections must be universal, bounded and "
                "supported by a meaningful multi-Gameweek sample."
            ),
        },

        "per_gameweek": per_gameweek,
        "season_to_date": season_to_date,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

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
