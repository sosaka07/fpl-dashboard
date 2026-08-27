"""Player prediction history archiving.

Stores pre-deadline prediction snapshots for later calibration/audit. This module
does not calculate or modify xP, xG, xA, xDC, expected minutes, availability,
fixture context or optimizer values."""


import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from utils.text import clean_player_name, clean_string


PLAYER_PREDICTION_HISTORY_FILE = "player_prediction_history.json"


def _history_safe_value(value):
    """
    Convert numpy/pandas values into plain JSON-safe Python values.

    This keeps the archive robust even when dataframe columns contain numpy
    scalar types or NaN/NaT values.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    return value

def _player_history_id(row, fallback_index):
    """
    Stable player key for the history archive.

    FPL player ID is preferred. Name + team is only a fallback so two players
    with similar display names cannot normally collide.
    """
    for key in ("id", "element", "player_id"):
        value = row.get(key)
        if value is not None:
            try:
                if not pd.isna(value):
                    return str(int(value))
            except (TypeError, ValueError):
                return str(value)

    return (
        f"name_team:"
        f"{clean_player_name(row.get('web_name', 'player'))}|"
        f"{clean_string(row.get('team_name', 'team'))}|"
        f"{fallback_index}"
    )

def _resolved_player_id(row, archive_key=None):
    """
    Return the official numeric FPL player ID when available.

    Primary source is the dataframe identity propagated from bootstrap-static.
    As a defensive fallback, a numeric archive key is also accepted. Name/team
    fallback keys are NEVER converted into fake IDs.
    """
    for key in ("id", "element", "player_id"):
        value = row.get(key)
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        try:
            return int(value)
        except (TypeError, ValueError):
            continue

    if archive_key is not None:
        try:
            text_key = str(archive_key).strip()
            if text_key.isdigit():
                return int(text_key)
        except Exception:
            pass

    return None

def build_player_prediction_snapshot(predictions_df, gameweek):
    """
    Build a compact, calibration-focused snapshot for ONE Gameweek.

    We intentionally do not copy every field from fpl_predictions_latest.json.
    The archive contains the model outputs and contextual inputs needed later
    to diagnose prediction error without becoming unnecessarily huge.
    """
    gw = int(gameweek)
    gw_key = f"GW{gw}"

    players = {}

    for fallback_index, (_, row) in enumerate(predictions_df.iterrows()):
        pid = _player_history_id(row, fallback_index)

        predicted_xp_map = row.get("predicted_xp_by_gw", {})
        optimizer_xp_map = row.get("optimizer_xp_by_gw", {})
        upcoming_fixtures = row.get("upcoming_fixtures", {})

        if not isinstance(predicted_xp_map, dict):
            predicted_xp_map = {}
        if not isinstance(optimizer_xp_map, dict):
            optimizer_xp_map = {}
        if not isinstance(upcoming_fixtures, dict):
            upcoming_fixtures = {}

        fixture = upcoming_fixtures.get(gw_key, {})
        if not isinstance(fixture, dict):
            fixture = {}

        # Current-GW xP should come from the per-GW map. The top-level field is
        # only a backwards-compatible fallback.
        predicted_xp = predicted_xp_map.get(
            gw_key,
            row.get("predicted_xP", row.get("predicted_points", 0.0)),
        )
        optimizer_xp = optimizer_xp_map.get(
            gw_key,
            row.get("optimizer_xP", predicted_xp),
        )

        players[pid] = {
            # --------------------------------------------------------------
            # PLAYER IDENTITY / CONTEXT
            # --------------------------------------------------------------
            "id": _history_safe_value(_resolved_player_id(row, pid)),
            "web_name": _history_safe_value(row.get("web_name")),
            "team_name": _history_safe_value(row.get("team_name")),
            "position": _history_safe_value(row.get("position")),
            "element_type": _history_safe_value(
                row.get("element_type")
            ),
            "now_cost": _history_safe_value(row.get("now_cost")),
            "now_cost_m": _history_safe_value(row.get("now_cost_m")),
            "selected_by_percent": _history_safe_value(
                row.get("selected_by_percent")
            ),

            # --------------------------------------------------------------
            # MODEL OUTPUTS TO BE EVALUATED AFTER THE GAMEWEEK
            # --------------------------------------------------------------
            "predicted_xp": _history_safe_value(predicted_xp),
            "optimizer_xp": _history_safe_value(optimizer_xp),
            "predicted_xg": _history_safe_value(row.get("predicted_xg")),
            "predicted_xa": _history_safe_value(row.get("predicted_xa")),
            "predicted_xdc": _history_safe_value(row.get("predicted_xDC")),
            "predicted_dc_per_90": _history_safe_value(
                row.get("predicted_dc_per_90")
            ),
            "current_dc_per_90": _history_safe_value(
                row.get("current_dc_per_90")
            ),
            "predicted_dc_xp": _history_safe_value(
                row.get("predicted_dc_xP")
            ),
            "predicted_saves_per_90": _history_safe_value(
                row.get("predicted_saves_per_90")
            ),
            "expected_minutes": _history_safe_value(
                row.get("expected_minutes")
            ),

            # --------------------------------------------------------------
            # FIXTURE CONTEXT USED BY THE PLAYER MODEL
            # --------------------------------------------------------------
            "team_display": _history_safe_value(
                fixture.get("team_display", row.get("team_display"))
            ),
            "opponent_display": _history_safe_value(
                fixture.get(
                    "opponent_display",
                    row.get("opponent_team"),
                )
            ),
            "team_fdr": _history_safe_value(
                fixture.get("team_fdr", row.get("team_fdr"))
            ),
            "opponent_fdr": _history_safe_value(
                fixture.get(
                    "opponent_fdr",
                    row.get("opponent_fdr"),
                )
            ),
            "fixture_cs_prob": _history_safe_value(
                row.get("fixture_cs_prob")
            ),
            "fixture_team_xg": _history_safe_value(
                row.get("fixture_team_xg")
            ),
            "fixture_opponent_xg": _history_safe_value(
                row.get("fixture_opponent_xg")
            ),

            # --------------------------------------------------------------
            # LIVE SIGNALS / MODEL STATE AT THE TIME OF PREDICTION
            #
            # These are crucial when we later ask WHY the model missed.
            # --------------------------------------------------------------
            "form": _history_safe_value(row.get("form")),
            "live_total_points": _history_safe_value(
                row.get("total_points")
            ),
            "live_minutes": _history_safe_value(row.get("minutes")),
            "live_starts": _history_safe_value(row.get("starts")),
            "recent_xg_per_90": _history_safe_value(
                row.get("recent_xg_per_90")
            ),
            "recent_xa_per_90": _history_safe_value(
                row.get("recent_xa_per_90")
            ),
            "availability_multiplier": _history_safe_value(
                row.get("availability_multiplier")
            ),
            "availability_label": _history_safe_value(
                row.get("availability_label")
            ),
            "availability_chance": _history_safe_value(
                row.get("availability_chance")
            ),

            # --------------------------------------------------------------
            # DEFENSIVE / TEAM-QUALITY CONTEXT
            # --------------------------------------------------------------
            "team_defensive_reliability": _history_safe_value(
                row.get("team_defensive_reliability")
            ),
            "team_defensive_quality_index": _history_safe_value(
                row.get("team_defensive_quality_index")
            ),
            "historical_team_cs_rate": _history_safe_value(
                row.get("historical_team_cs_rate")
            ),
            "historical_team_gc_per_match": _history_safe_value(
                row.get("historical_team_gc_per_match")
            ),
        }

    numeric_id_count = sum(
        1
        for player in players.values()
        if isinstance(player.get("id"), int)
    )

    missing_id_count = len(players) - numeric_id_count

    return {
        "gameweek": gw,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "player_count": len(players),
        "numeric_id_count": numeric_id_count,
        "missing_id_count": missing_id_count,
        "players": players,
    }

def archive_player_predictions(
    predictions_df,
    gameweek,
    history_file=PLAYER_PREDICTION_HISTORY_FILE,
):
    """
    Save the full-player current-GW prediction snapshot.

    File structure:

    {
      "2": {
        "canonical": {...first GW2 snapshot...},
        "latest":    {...most recent GW2 snapshot...},
        "run_count": 3
      }
    }

    `canonical` is never overwritten.
    `latest` is intentionally updated while that Gameweek remains the upcoming
    prediction target. Once the FPL API advances to the following GW, later
    pipeline runs naturally write to the next Gameweek instead.
    """
    if predictions_df is None or predictions_df.empty:
        print(
            "[History] Player prediction archive skipped: "
            "prediction dataframe is empty."
        )
        return False

    snapshot = build_player_prediction_snapshot(
        predictions_df,
        gameweek,
    )

    history = {}

    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            if isinstance(loaded, dict):
                history = loaded
        except Exception as exc:
            print(
                f"[History Warning] Could not read {history_file}: {exc}. "
                "A new archive will be created."
            )

    gw_key = str(int(gameweek))
    gw_store = history.setdefault(gw_key, {})

    # Preserve the first ever snapshot for auditing.
    if "canonical" not in gw_store:
        gw_store["canonical"] = snapshot

    # Always keep the newest version for eventual model calibration.
    gw_store["latest"] = snapshot
    gw_store["run_count"] = int(gw_store.get("run_count", 0) or 0) + 1

    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(
                history,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"[History] Saved GW{gameweek} prediction snapshot for "
            f"{snapshot['player_count']} players -> {history_file}"
        )
        return True

    except Exception as exc:
        print(
            f"[History Warning] Could not save {history_file}: {exc}"
        )
        return False

