
from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text
import os
import json
import math
import unicodedata
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from scipy.stats import poisson
from utils.prediction_archive import select_player_snapshot
from dynamic_fdr import load_dynamic_team_ratings, effective_fdr

# Transparent scoring mode: final player xP is the exact sum of FPL-rule components.
# Legacy calibration/multiplier code is retained below for audit/backward reference.
TRANSPARENT_COMPONENT_XP = True


def minutes_probabilities(history, expected_minutes, before_gw, *, play_probability=None,
                          start_probability=None):
    """Conditional on fitness: P(play), P(start), P(60+) from prior opportunities.

    A two-opportunity prior stabilises sparse histories. Separate availability
    is applied by the caller, once. Do not multiply already minute-scaled xG/xA.
    """
    minutes = max(0., min(90., float(expected_minutes)))
    rows = sorted((r for r in (history or []) if isinstance(r, dict)
                   and 0 < int(r.get('round', 0) or 0) < int(before_gw)),
                  key=lambda r: int(r['round']))[-6:]
    weights = [.85 ** (len(rows)-1-i) for i in range(len(rows))]
    observed = [max(0., min(90., float(r.get('minutes', 0) or 0))) for r in rows]
    def posterior(prior, flags):
        return (2.*prior + sum(w*f for w,f in zip(weights, flags))) / (2.+sum(weights))
    play = posterior(min(1., minutes/60.), [m > 0 for m in observed])
    start = posterior(min(1., minutes/80.),
                      [bool(float(r.get('starts', m >= 60) or 0)) for r,m in zip(rows,observed)])
    sixty = posterior(max(0., min(1., (minutes-15.)/70.)), [m >= 60 for m in observed])
    if play_probability is not None:
        play = max(0., min(1., float(play_probability)))
    if start_probability is not None:
        start = max(0., min(1., float(start_probability)))
    if minutes <= 0:
        play = start = sixty = 0.
    play = max(play, start)
    sixty = min(play, sixty)
    return dict(play=play, start=min(play,start), sixty_plus=sixty,
                cameo=max(0.,play-start), dnp=1.-play,
                appearance_points=play+sixty, prior_matches=len(rows))


# ==============================================================================
# [KEYWORD: STRING_NORMALIZATION]
# Normalizes names by removing accents and special characters for clean matching.
# ==============================================================================
def clean_string(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFD", str(s)).encode("ascii", "ignore").decode("utf-8")
    return s.lower().strip().replace("_", " ").replace("-", " ").replace("&", "and")


# ==============================================================================
# [KEYWORD: PLAYER_NAME_NORMALIZATION]
# Normalizes player names separately from team names.
# Handles accents, punctuation, initials and spacing consistently.
# ==============================================================================
def clean_player_name(s: str) -> str:
    if not s:
        return ""
    s = clean_string(s)
    for ch in [".", "'", '"', "`", "(", ")", ","]:
        s = s.replace(ch, " ")
    return " ".join(s.split())


# ==============================================================================
# [KEYWORD: GAMEWEEK_RESOLUTION]
# Logic to infer current or upcoming gameweek automatically from JSON files.
# ==============================================================================
def get_current_gameweek(default_gw=1) -> int:
    """\nPLAYER_HORIZON_DYNAMIC_FDR_V2_3\n
    Dynamically determines the next upcoming/current Gameweek.

    Priority:
    1. Explicit `next_gameweek` written from the official FPL bootstrap
       `is_next` flag. This advances as soon as the deadline passes.
    2. `upcoming_fixtures` inside fpl_features.json as a compatibility fallback.
    3. Explicit event/gameweek fields in fpl_features.json.
    4. fpl_fixture_predictions.json only as a fallback.
    5. default_gw.

    This prevents a season-long fixture prediction file from keeping the player
    model permanently stuck on GW1.
    """
    if os.path.exists("fpl_features.json"):
        try:
            feat_df = pd.read_json("fpl_features.json")

            # The official `is_next` Gameweek is the authoritative planning
            # boundary. A deadline-passed GW can still have unfinished fixtures,
            # so using the minimum unfinished fixture would keep predictions
            # stuck on a closed Gameweek.
            if "next_gameweek" in feat_df.columns and not feat_df.empty:
                vals = pd.to_numeric(
                    feat_df["next_gameweek"],
                    errors="coerce",
                ).dropna()
                vals = vals[vals > 0]
                if not vals.empty:
                    return int(vals.min())

            future_gws = []

            if "upcoming_fixtures" in feat_df.columns:
                for fixture_map in feat_df["upcoming_fixtures"]:
                    if not isinstance(fixture_map, dict):
                        continue

                    for key in fixture_map.keys():
                        key_str = str(key).strip().upper()
                        if not key_str.startswith("GW"):
                            continue

                        try:
                            gw_num = int(key_str[2:])
                        except (TypeError, ValueError):
                            continue

                        if gw_num > 0:
                            future_gws.append(gw_num)

            if future_gws:
                return int(min(future_gws))

            for gw_col in ["event", "gameweek"]:
                if gw_col in feat_df.columns and not feat_df.empty:
                    vals = pd.to_numeric(
                        feat_df[gw_col],
                        errors="coerce",
                    ).dropna()

                    if not vals.empty:
                        return int(vals.min())

        except Exception:
            pass

    # Fallback only. This file may contain the whole season, so it must not take
    # priority over the live future fixture map above.
    if os.path.exists("fpl_fixture_predictions.json"):
        try:
            fix_df = pd.read_json("fpl_fixture_predictions.json")
            gw_col = (
                "event"
                if "event" in fix_df.columns
                else (
                    "gameweek"
                    if "gameweek" in fix_df.columns
                    else None
                )
            )

            if gw_col and not fix_df.empty:
                vals = pd.to_numeric(
                    fix_df[gw_col],
                    errors="coerce",
                ).dropna()

                if not vals.empty:
                    return int(vals.min())

        except Exception:
            pass

    return default_gw


# ==============================================================================
# [KEYWORD: BAYESIAN_TRI_STREAM_BLENDING]
# Dynamically blends 25/26, pre-season and live 26/27 per-90 metrics.
#
# GW1:
#   25/26 only             -> 100% 25/26
#   25/26 + pre-season     -> 55% 25/26 + 45% pre-season
#   pre-season only        -> 100% pre-season
#
# Once 26/27 begins, live xG/xA authority grows progressively and much more
# slowly than role/minutes authority. Returning players do not reach full live
# attacking-rate authority until a genuinely large sample is available.
# ==============================================================================
def get_preseason_share(preseason_minutes: float) -> float:
    """
    Returns the share of the NON-LIVE prior assigned to preseason for a returning
    Premier League player.

    Approximate preseason share:
      90 mins  -> 16%
      180 mins -> 23%
      270 mins -> 29%
      360+     -> 35%

    This keeps preseason useful without allowing friendlies to outweigh a full
    established 25/26 Premier League sample.
    """
    preseason_minutes = max(
        0.0,
        float(preseason_minutes or 0.0),
    )

    sample_strength = min(
        1.0,
        preseason_minutes / 360.0,
    )

    return 0.10 + (0.25 * sample_strength)


def live_attacking_rate_weight(
    minutes_26_27: float,
    has_past: bool,
    has_preseason: bool,
) -> float:
    """
    Sample-aware authority for CURRENT-SEASON xG/xA rates.

    Role/minutes are allowed to learn quickly elsewhere in the model.
    Attacking ability is deliberately slower because per-90 xG/xA can be
    distorted by one huge chance, one penalty, one unusually attacking match,
    or one exceptional Gameweek.

    RETURNING PLAYER WITH A REAL PL PRIOR
    --------------------------------------
       0 mins -> 0%
     180 mins -> 25%
     360 mins -> 50%
     450 mins -> 62%
     900 mins -> 75%
    1800 mins -> 90%
    2700 mins -> 100%

    PLAYER WITHOUT A PAST PL PRIOR BUT WITH PRESEASON EVIDENCE
    -----------------------------------------------------------
       0 mins -> 0%
     180 mins -> 30%
     450 mins -> 48%
     900 mins -> 68%
    1800 mins -> 88%
    2700 mins -> 100%

    With no past/preseason attacking prior at all, current-season data remains
    the only evidence stream and is therefore used directly by blend_rate_metric.
    """
    mins = max(0.0, float(minutes_26_27 or 0.0))

    if has_past:
        knots = [
            (0.0, 0.00),
            (180.0, 0.25),
            (360.0, 0.50),
            (450.0, 0.62),
            (900.0, 0.75),
            (1800.0, 0.90),
            (2700.0, 1.00),
        ]
    elif has_preseason:
        knots = [
            (0.0, 0.00),
            (180.0, 0.30),
            (450.0, 0.48),
            (900.0, 0.68),
            (1800.0, 0.88),
            (2700.0, 1.00),
        ]
    else:
        return 1.0 if mins > 0 else 0.0

    if mins <= knots[0][0]:
        return knots[0][1]

    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:]):
        if mins <= x1:
            frac = (mins - x0) / max(x1 - x0, 1e-9)
            return y0 + frac * (y1 - y0)

    return 1.0


def blend_rate_metric(
    metric_past: float,
    metric_preseason: float,
    metric_current: float,
    minutes_26_27: float,
    preseason_minutes: float,
    has_past: bool,
    has_preseason: bool,
    has_current: bool,
) -> float:
    """
    Blends historical, preseason and live current-season per-90 attacking rates.

    The key principle is intentionally asymmetric learning speed:

      * ROLE / MINUTES can react quickly to the new season.
      * xG / xA ABILITY learns slowly and is sample-shrunk.

    This prevents a single explosive xG/xA Gameweek from turning a player into
    an elite attacking projection for several weeks, while still allowing the
    current season to progressively take over as the sample becomes meaningful.
    """
    minutes_26_27 = max(0.0, float(minutes_26_27 or 0.0))

    if has_current:
        w_current = live_attacking_rate_weight(
            minutes_26_27,
            has_past=has_past,
            has_preseason=has_preseason,
        )
    else:
        w_current = 0.0

    # If there is no prior stream at all, current-season xG/xA is necessarily
    # the only available attacking evidence. Do not shrink it toward zero.
    if has_current and not has_past and not has_preseason:
        return max(0.0, float(metric_current or 0.0))

    w_remaining = 1.0 - w_current

    if has_past and has_preseason:
        preseason_share = get_preseason_share(preseason_minutes)
        w_preseason = w_remaining * preseason_share
        w_past = w_remaining * (1.0 - preseason_share)

    elif has_past:
        w_past = w_remaining
        w_preseason = 0.0

    elif has_preseason:
        w_past = 0.0
        w_preseason = w_remaining

    else:
        w_past = 0.0
        w_preseason = 0.0

    total_weight = w_current + w_past + w_preseason
    if total_weight <= 0:
        return 0.0

    return (
        float(metric_current or 0.0) * w_current
        + float(metric_past or 0.0) * w_past
        + float(metric_preseason or 0.0) * w_preseason
    ) / total_weight



# ==============================================================================
# [KEYWORD: LIVE_PLAYER_AVAILABILITY]
# ==============================================================================
def get_player_availability(row):
    """Return immediate-GW availability multiplier, label and chance percentage."""
    status = str(row.get("status", "a") or "a").strip().lower()
    chance = row.get("chance_of_playing_next_round")
    if chance is None or pd.isna(chance):
        chance = row.get("chance_of_playing_this_round")

    chance_pct = None
    if chance is not None and not pd.isna(chance):
        try:
            chance_pct = max(0.0, min(100.0, float(chance)))
        except (TypeError, ValueError):
            chance_pct = None

    if chance_pct == 0.0:
        return 0.0, "OUT", 0.0

    if status in {"i", "s", "u", "n"} and chance_pct is None:
        return 0.0, "OUT", 0.0

    if chance_pct is not None:
        mult = chance_pct / 100.0
        if chance_pct >= 100:
            label = "AVAILABLE"
        elif chance_pct >= 75:
            label = "75%"
        elif chance_pct >= 50:
            label = "50%"
        elif chance_pct > 0:
            label = "25%"
        else:
            label = "OUT"
        return mult, label, chance_pct

    if status == "d":
        return 0.75, "DOUBT", 75.0

    return 1.0, "AVAILABLE", 100.0


def get_latest_completed_role_observation(history):
    """Return the latest completed-GW start/minutes observation for one player.

    The official FPL element-summary history does not expose a tactical lineup
    object, but its completed-GW rows are enough to reconstruct broad FPL
    position-group selection (GKP/DEF/MID/FWD): who started, who appeared, and
    who recorded zero minutes in the latest completed fixture.
    """
    if not isinstance(history, list):
        return {"round": 0, "started": False, "minutes": 0.0}

    latest = None
    for entry in history:
        if not isinstance(entry, dict):
            continue
        try:
            rnd = int(entry.get("round", 0) or 0)
        except (TypeError, ValueError):
            rnd = 0
        if rnd <= 0:
            continue
        if latest is None or rnd > latest[0]:
            try:
                mins = max(0.0, float(entry.get("minutes", 0.0) or 0.0))
            except (TypeError, ValueError):
                mins = 0.0
            try:
                starts = int(entry.get("starts", 0) or 0)
            except (TypeError, ValueError):
                starts = 0
            latest = (rnd, starts > 0, mins)

    if latest is None:
        return {"round": 0, "started": False, "minutes": 0.0}

    return {
        "round": int(latest[0]),
        "started": bool(latest[1]),
        "minutes": float(latest[2]),
    }


def get_historical_starts_from_row(row):
    """Historical starts used only for generic replacement opportunity."""
    past_entry = row.get("_past_entry")
    if isinstance(past_entry, dict):
        try:
            val = float(past_entry.get("starts", 0.0) or 0.0)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass

    hist = get_history_25_26_entry(row)
    if isinstance(hist, dict):
        try:
            return max(0.0, float(hist.get("starts", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
    return 0.0


# ==============================================================================
# [KEYWORD: HISTORICAL_PEDIGREE]
# Logic for computing player historical track record and multi-season baseline.
# ==============================================================================
def compute_historical_pedigree(history_past):
    """Computes a historical baseline score from past seasons' total points."""
    if not history_past or not isinstance(history_past, list):
        return 0.0

    total_past_points = 0
    valid_seasons = 0
    for season in history_past:
        pts = season.get("total_points", 0)
        if pts is not None and pts > 0:
            total_past_points += float(pts)
            valid_seasons += 1

    if valid_seasons == 0:
        return 0.0

    avg_season_points = total_past_points / valid_seasons
    return min(1.0, avg_season_points / 200.0)


# ==============================================================================
# [KEYWORD: TEAM_NAME_NORMALIZATION]
# Alias map and cleaning logic for normalizing team strings across files.
# ==============================================================================
def normalize_team_name(name: str) -> str:
    """Standardizes team names and 3-letter aliases (TLAs) to unified identifiers."""
    if not name:
        return ""

    clean = clean_string(name)
    aliases = {
        "arsenal": "arsenal", "ars": "arsenal",
        "aston villa": "aston villa", "avl": "aston villa",
        "bournemouth": "bournemouth", "bou": "bournemouth",
        "brentford": "brentford", "bre": "brentford",
        "brighton": "brighton", "brighton and hove albion": "brighton", "bha": "brighton",
        "chelsea": "chelsea", "che": "chelsea",
        "coventry city": "coventry city", "coventry": "coventry city", "cov": "coventry city",
        "crystal palace": "crystal palace", "cry": "crystal palace", "cpe": "crystal palace",
        "everton": "everton", "eve": "everton",
        "fulham": "fulham", "ful": "fulham",
        "hull city": "hull city", "hull": "hull city", "hul": "hull city",
        "ipswich town": "ipswich town", "ipswich": "ipswich town", "ips": "ipswich town",
        "leeds": "leeds", "leeds united": "leeds", "lee": "leeds",
        "liverpool": "liverpool", "liv": "liverpool",
        "man city": "manchester city", "manchester city": "manchester city", "mci": "manchester city",
        "man utd": "manchester united", "man united": "manchester united",
        "manchester united": "manchester united", "mun": "manchester united",
        "newcastle": "newcastle", "newcastle utd": "newcastle",
        "newcastle united": "newcastle", "new": "newcastle",
        "nott'm forest": "nottingham forest", "nottingham forest": "nottingham forest",
        "forest": "nottingham forest", "nfo": "nottingham forest",
        "sunderland": "sunderland", "sun": "sunderland",
        "spurs": "tottenham", "tottenham": "tottenham",
        "tottenham hotspur": "tottenham", "tot": "tottenham"
    }
    return aliases.get(clean, clean)


# ==============================================================================
# [KEYWORD: LIVE_MATCH_HISTORY_PROFILE]
# Recency-weighted profile from official current-season element-summary history.
# ==============================================================================
def robust_recent_attack_rate(history, metric, season_rate, recent_rate, target_gw):
    """Trust a recent attacking surge in proportion to independent evidence."""
    # [KEYWORD: DEFENDER_RECENCY_EVIDENCE_BREADTH] Preserve every observed xG/xA
    # event. Reduce only the EXTRA recency premium when one match dominates it.
    # Repeated chances retain authority; a weaker recent rate is never raised.
    # Target/future matches cannot inform the estimate.
    season=max(0.,float(season_rate or 0.))
    recent=max(0.,float(recent_rate or 0.))
    rows=sorted([r for r in (history or []) if isinstance(r,dict)
                 and float(r.get('round',target_gw) or target_gw)<target_gw
                 and float(r.get('minutes',0) or 0)>0],key=lambda r:float(r['round']))[-5:]
    if len(rows)<3 or recent<=season:return recent,1.
    contributions=[(i+1)*max(0.,float(r.get(metric,0) or 0)) for i,r in enumerate(rows)]
    total=sum(contributions)
    if total<=0:return recent,1.
    effective_matches=total*total/max(sum(v*v for v in contributions),1e-12)
    authority=max(0.,min(1.,(effective_matches-1.)/(len(rows)-1.)))
    return season+authority*(recent-season),authority


def build_live_history_profile(history):
    """
    Build two related live-season views from FPL element-summary history.

    ROLE VIEW
    ---------
    Includes zero-minute rows from completed Gameweeks. A non-appearance is real
    information about selection probability and must not disappear from the
    sample.

    RATE VIEW
    ---------
    xG/xA/BPS/etc are calculated only from minutes actually played. A zero-minute
    row must never be used as attacking-rate evidence.

    This separation is intentional:
      role/minutes should learn FAST;
      xG/xA ability should learn more slowly.
    """
    empty = {
        "opportunities": 0,
        "matches": 0,          # appearances with >0 minutes (backward-compatible)
        "starts": 0,
        "appearances": 0,
        "minutes": 0.0,
        "recent_minutes": 0.0,
        "start_rate": 0.0,
        "appearance_rate": 0.0,
        "recent_xg90": 0.0,
        "recent_xa90": 0.0,

        # Actual attacking returns are tracked separately from xG/xA.
        # This lets the model distinguish "good process" from "good outcome".
        "recent_goals90": 0.0,
        "recent_assists90": 0.0,

        "recent_bps90": 0.0,
        "recent_bonus90": 0.0,
        "recent_yellow90": 0.0,
        "recent_red90": 0.0,
        "recent_xgc90": 0.0,
        "recent_saves90": 0.0,
        "recent_defcon90": 0.0,
        "recent_cbi90": 0.0,
        "recent_tackles90": 0.0,
        "recent_recoveries90": 0.0,
    }

    if not isinstance(history, list) or not history:
        return empty

    all_rows = []

    for m in history:
        if not isinstance(m, dict):
            continue

        try:
            rnd = int(m.get("round", 0) or 0)
        except (TypeError, ValueError):
            rnd = 0

        # Only genuine Gameweek rows count as role opportunities.
        if rnd <= 0:
            continue

        try:
            mins = max(0.0, float(m.get("minutes", 0.0) or 0.0))
        except (TypeError, ValueError):
            mins = 0.0

        try:
            starts = max(0, int(m.get("starts", 0) or 0))
        except (TypeError, ValueError):
            starts = 0

        all_rows.append((rnd, mins, starts, m))

    if not all_rows:
        return empty

    all_rows.sort(key=lambda x: x[0])

    # Last five completed opportunities for role/minute recency.
    recent_role = all_rows[-5:]
    role_weights = np.arange(1.0, len(recent_role) + 1.0)

    weighted_minutes = sum(
        w * mins
        for w, (_, mins, _, _) in zip(role_weights, recent_role)
    )
    recent_minutes = weighted_minutes / max(float(role_weights.sum()), 1.0)

    opportunities = len(all_rows)
    starts_total = sum(1 for _, _, starts, _ in all_rows if starts > 0)
    appearances = sum(1 for _, mins, _, _ in all_rows if mins > 0)

    # Played rows only for rate metrics.
    played = [
        (rnd, mins, m)
        for rnd, mins, _, m in all_rows
        if mins > 0
    ]
    recent_played = played[-5:]
    rate_weights = np.arange(1.0, len(recent_played) + 1.0)

    def weighted_per90(field):
        num = 0.0
        den = 0.0

        for w, (_, mins, m) in zip(rate_weights, recent_played):
            try:
                value = max(0.0, float(m.get(field, 0.0) or 0.0))
            except (TypeError, ValueError):
                value = 0.0

            num += w * value
            den += w * mins

        return (num / den) * 90.0 if den > 0 else 0.0

    return {
        "opportunities": opportunities,
        "matches": len(played),
        "starts": starts_total,
        "appearances": appearances,
        "minutes": sum(x[1] for x in played),
        "recent_minutes": max(0.0, min(90.0, recent_minutes)),
        "start_rate": starts_total / opportunities,
        "appearance_rate": appearances / opportunities,
        "recent_xg90": weighted_per90("expected_goals"),
        "recent_xa90": weighted_per90("expected_assists"),

        # Realized attacking output. These are NOT substituted for xG/xA;
        # they are used later only as a bounded finishing/creation signal.
        "recent_goals90": weighted_per90("goals_scored"),
        "recent_assists90": weighted_per90("assists"),

        "recent_bps90": weighted_per90("bps"),
        "recent_bonus90": weighted_per90("bonus"),
        "recent_yellow90": weighted_per90("yellow_cards"),
        "recent_red90": weighted_per90("red_cards"),
        "recent_xgc90": weighted_per90("expected_goals_conceded"),
        "recent_saves90": weighted_per90("saves"),
        "recent_defcon90": weighted_per90("defensive_contribution"),
        "recent_cbi90": weighted_per90("clearances_blocks_interceptions"),
        "recent_tackles90": weighted_per90("tackles"),
        "recent_recoveries90": weighted_per90("recoveries"),
    }


def get_opponent_strength_multiplier(fixture_info, side="defence"):
    """
    Small continuous adjustment within an FDR tier using official FPL team
    strength ratings. FDR stays the primary fixture signal.
    """
    if not isinstance(fixture_info, dict):
        return 1.0

    strength_key = (
        "opponent_defence_strength"
        if side == "defence"
        else "opponent_attack_strength"
    )
    avg_key = (
        "league_avg_defence_strength"
        if side == "defence"
        else "league_avg_attack_strength"
    )

    try:
        opp = float(fixture_info.get(strength_key) or 0.0)
        avg = float(fixture_info.get(avg_key) or 0.0)
    except (TypeError, ValueError):
        return 1.0

    if opp <= 0.0 or avg <= 0.0:
        return 1.0

    return max(0.92, min(1.08, avg / opp))


# ==============================================================================
# [KEYWORD: FDR_MULTIPLIERS]
# Difficulty tier table and home/away multiplier adjustments for event points.
# ==============================================================================
def get_fdr_multiplier(fdr, is_home):
    """
    Convert the effective (official + Dynamic) FDR into an attacking multiplier.

    Dynamic FDR is deliberately fractional (for example 3.20 or 2.98).  The
    previous implementation rounded that value to an integer before applying
    the tier table, which meant 3.20 was treated exactly like 3.00 and created
    abrupt cliffs around x.5.  Interpolate continuously between the existing
    tier anchors instead so the Dynamic FDR signal actually reaches player
    xG/xA while preserving the same multipliers at exact FDR 1..5.
    """
    try:
        fdr_value = max(1.0, min(5.0, float(fdr)))
    except (TypeError, ValueError):
        fdr_value = 3.0

    fdr_table = {1: 1.35, 2: 1.15, 3: 1.00, 4: 0.65, 5: 0.50}

    lower = int(math.floor(fdr_value))
    upper = int(math.ceil(fdr_value))
    if lower == upper:
        multiplier = fdr_table[lower]
    else:
        fraction = fdr_value - lower
        multiplier = (
            fdr_table[lower]
            + fraction * (fdr_table[upper] - fdr_table[lower])
        )

    if not is_home:
        multiplier *= 0.88

    return multiplier


# ==============================================================================
# [KEYWORD: DEFCON_THRESHOLD_EXPECTATION]
# Convert expected defensive contributions into expected FPL points using the
# actual threshold rule instead of awarding fractional points linearly.
# ==============================================================================
def expected_defcon_points(predicted_xdc, threshold):
    """
    Expected FPL DefCon points = 2 * P(DC >= threshold).

    A Poisson count model is used around the projected xDC mean. This preserves
    the real FPL scoring rule:
      - DEF: 2 points only when DC >= 10
      - MID/FWD: 2 points only when DC >= 12

    It avoids the old inflation where e.g. 9 projected DC was treated as
    9/12 * 2 = 1.5 expected points even though 9 itself earns zero.
    """
    try:
        lam = max(0.0, float(predicted_xdc))
        threshold = int(threshold)
    except (TypeError, ValueError):
        return 0.0

    if lam <= 0.0 or threshold <= 0:
        return 0.0

    hit_probability = float(poisson.sf(threshold - 1, lam))
    return 2.0 * max(0.0, min(1.0, hit_probability))


def expected_goals_conceded_penalty(opponent_xg, max_goals=10):
    """
    Expected FPL DEF/GKP goals-conceded deduction from a Poisson goal model.

    FPL scoring:
      0-1 goals conceded -> 0 points deducted
      2-3 goals conceded -> -1
      4-5 goals conceded -> -2
      etc.

    Returns a positive expected deduction magnitude, which is subtracted
    from projected points.
    """
    try:
        lam = max(0.0, float(opponent_xg))
    except (TypeError, ValueError):
        return 0.0

    if lam <= 0.0:
        return 0.0

    expected_deduction = 0.0
    for goals in range(0, int(max_goals) + 1):
        deduction = goals // 2
        expected_deduction += deduction * float(poisson.pmf(goals, lam))

    # Tiny tail protection beyond max_goals.
    tail_prob = max(0.0, 1.0 - float(poisson.cdf(max_goals, lam)))
    if tail_prob > 0.0:
        expected_deduction += tail_prob * ((max_goals + 1) // 2)

    return max(0.0, expected_deduction)


# ==============================================================================
# [KEYWORD: PLAYER_LOOKUP]
# Builds robust player lookup tables.
#
# Important:
# fpl_features.json does not reliably contain player IDs, so player matching
# cannot depend on ID alone. The primary safe key is normalized web_name + team.
# ==============================================================================
def build_player_lookup(entries):
    by_name_team = {}
    by_name = {}
    by_id = {}

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        player_id = entry.get("id", entry.get("element", entry.get("player_id")))
        if player_id is not None and str(player_id).strip():
            by_id[str(player_id)] = entry

        team = normalize_team_name(
            entry.get("team_name", entry.get("team", entry.get("club", "")))
        )

        name_values = [
            entry.get("web_name"),
            entry.get("player"),
            entry.get("name"),
            entry.get("second_name"),
        ]

        first_name = entry.get("first_name")
        second_name = entry.get("second_name")
        if first_name and second_name:
            name_values.append(f"{first_name} {second_name}")

        for value in name_values:
            name = clean_player_name(value)
            if not name:
                continue

            if team:
                by_name_team[(name, team)] = entry

            by_name.setdefault(name, []).append(entry)

    return by_id, by_name_team, by_name


def find_player_record(row, lookup):
    by_id, by_name_team, by_name = lookup

    row_id = row.get("id", row.get("element", row.get("player_id")))
    if row_id is not None and str(row_id).strip() and str(row_id) in by_id:
        return by_id[str(row_id)]

    team = normalize_team_name(row.get("team_name", row.get("team", "")))

    name_values = [
        row.get("web_name"),
        row.get("second_name"),
        row.get("name"),
    ]

    first_name = row.get("first_name")
    second_name = row.get("second_name")
    if first_name and second_name:
        name_values.append(f"{first_name} {second_name}")

    normalized_names = []
    for value in name_values:
        name = clean_player_name(value)
        if name and name not in normalized_names:
            normalized_names.append(name)

    # First choice: exact normalized name + exact normalized team.
    for name in normalized_names:
        record = by_name_team.get((name, team))
        if record is not None:
            return record

    # Safe fallback: unique name across the entire archive.
    for name in normalized_names:
        matches = by_name.get(name, [])
        if len(matches) == 1:
            return matches[0]

    return None


# ==============================================================================
# [KEYWORD: PRESEASON_RATE_DERIVATION]
# The supplied pre-season JSON contains goals, assists and minutes rather than
# xG/xA. Convert them to per-90 attacking proxies and shrink them to prevent
# small-sample friendly performances from becoming unrealistic PL projections.
# ==============================================================================
def get_position_preseason_prior(position):
    pos = str(position or "MID").upper()

    # Conservative positional priors used only when a player has no PL baseline.
    if pos == "FWD":
        return 0.35, 0.15
    if pos == "MID":
        return 0.18, 0.18
    if pos == "DEF":
        return 0.07, 0.07
    return 0.00, 0.00


def shrink_historical_attacking_rate(rate, position, metric, past_minutes):
    """
    Regresses very small 25/26 samples toward a conservative positional prior.

    This prevents cases such as a player with only 2 or 20 league minutes from
    carrying an enormous per-90 rate into the new-season prediction.

    Players with 900+ historical minutes retain their historical rate unchanged.
    """
    raw_rate = max(0.0, float(rate or 0.0))
    past_minutes = max(0.0, float(past_minutes or 0.0))

    prior_xg, prior_xa = get_position_preseason_prior(position)
    prior_rate = prior_xg if str(metric).lower() == "xg" else prior_xa

    credibility = min(1.0, past_minutes / 900.0)

    return (
        raw_rate * credibility
        + prior_rate * (1.0 - credibility)
    )


def derive_preseason_rates(preseason_entry, position, past_xg_90, past_xa_90, has_past):
    if not isinstance(preseason_entry, dict):
        return 0.0, 0.0, 0.0, False

    ps_minutes = float(preseason_entry.get("total_minutes", 0.0) or 0.0)
    if ps_minutes <= 0:
        return 0.0, 0.0, 0.0, False

    ps_goals = float(preseason_entry.get("goals", 0.0) or 0.0)
    ps_assists = float(preseason_entry.get("assists", 0.0) or 0.0)

    raw_goal_rate = (ps_goals / ps_minutes) * 90.0
    raw_assist_rate = (ps_assists / ps_minutes) * 90.0

    if has_past:
        prior_xg = float(past_xg_90)
        prior_xa = float(past_xa_90)
    else:
        prior_xg, prior_xa = get_position_preseason_prior(position)

    # Roughly four matches of prior evidence. This still allows a strong
    # pre-season to matter, but heavily suppresses tiny-sample explosions.
    # New PL signings get stronger regression because friendly output is the
    # only attacking sample we have for them. Returning PL players can lean more
    # on preseason because their 25/26 rate already provides an established prior.
    prior_minutes = 360.0 if has_past else 720.0
    reliability = ps_minutes / (ps_minutes + prior_minutes)

    ps_xg_proxy = (raw_goal_rate * reliability) + (prior_xg * (1.0 - reliability))
    ps_xa_proxy = (raw_assist_rate * reliability) + (prior_xa * (1.0 - reliability))

    # Generic sanity bounds only; no player-specific hardcoding.
    ps_xg_proxy = max(0.0, min(1.25, ps_xg_proxy))
    ps_xa_proxy = max(0.0, min(1.00, ps_xa_proxy))

    return ps_xg_proxy, ps_xa_proxy, ps_minutes, True


def derive_preseason_dc(preseason_entry, position, past_dc_90, has_past):
    if not isinstance(preseason_entry, dict):
        return float(past_dc_90), False

    ps_minutes = float(preseason_entry.get("total_minutes", 0.0) or 0.0)
    ps_dc = preseason_entry.get("defcon_per_90")

    if ps_minutes <= 0 or ps_dc is None or pd.isna(ps_dc):
        return float(past_dc_90), False

    ps_dc = max(0.0, float(ps_dc))

    if has_past:
        prior_dc = float(past_dc_90)
    else:
        pos = str(position or "MID").upper()
        prior_dc = 8.0 if pos == "DEF" else (6.0 if pos in ["MID", "FWD"] else 0.0)

    prior_minutes = 360.0
    reliability = ps_minutes / (ps_minutes + prior_minutes)
    regressed_ps_dc = (ps_dc * reliability) + (prior_dc * (1.0 - reliability))

    return regressed_ps_dc, True


# ==============================================================================
# [KEYWORD: DEFENSIVE_DATA_CONFIDENCE]
# Confidence in the evidence behind xDC.
# ==============================================================================
def get_dc_data_confidence(
    has_past_data: bool,
    past_minutes: float,
    past_starts: float,
    has_preseason_dc: bool,
    preseason_minutes: float,
) -> float:
    """
    Returns a confidence multiplier for the xDC POINTS contribution.

    Important:
    - This does NOT change the displayed xDC value.
    - It only controls how much authority xDC has inside final xP.
    - A generic fallback for a promoted/new player should not carry the same
      confidence as a large real Premier League defensive sample.

    Typical values:
      Strong PL sample                -> close to 1.00
      Small PL sample                 -> roughly 0.55-0.85
      Preseason DefCon only           -> roughly 0.45-0.80
      No actual defensive source      -> 0.35
    """
    past_minutes = max(
        0.0,
        float(past_minutes or 0.0),
    )

    past_starts = max(
        0.0,
        float(past_starts or 0.0),
    )

    preseason_minutes = max(
        0.0,
        float(preseason_minutes or 0.0),
    )

    if has_past_data:
        minute_credibility = min(
            1.0,
            past_minutes / 1350.0,
        )

        start_credibility = min(
            1.0,
            past_starts / 15.0,
        )

        historical_confidence = (
            0.55
            + (
                0.45
                * (
                    (0.60 * start_credibility)
                    + (0.40 * minute_credibility)
                )
            )
        )

        if has_preseason_dc:
            preseason_credibility = min(
                1.0,
                preseason_minutes / 360.0,
            )

            historical_confidence = max(
                historical_confidence,
                0.65
                + (
                    0.25
                    * preseason_credibility
                ),
            )

        return max(
            0.55,
            min(
                1.0,
                historical_confidence,
            ),
        )

    if has_preseason_dc:
        preseason_credibility = min(
            1.0,
            preseason_minutes / 360.0,
        )

        return max(
            0.45,
            min(
                0.80,
                0.45
                + (
                    0.35
                    * preseason_credibility
                ),
            ),
        )

    # No historical or preseason DefCon evidence.
    return 0.35



# ==============================================================================
# [KEYWORD: TEAM_DEFENSIVE_RELIABILITY]
# Decision-only uncertainty model for DEF/GKP.
# Raw/display xP is intentionally left unchanged.
# ==============================================================================
def build_team_defensive_reliability(df, start_gw):
    """
    Estimate how trustworthy a team's defensive projection is.

    This is generic and data-driven:
    - more meaningful 25/26 PL evidence among current DEF/GKP -> more confidence;
    - whole-squad 25/26 PL evidence adds a smaller supporting signal;
    - live 26/27 matches progressively remove the remaining uncertainty.

    A team with very little recent PL evidence starts around 0.65.
    A well-established PL defensive group sits near 0.95.
    After ~5 live matches, reliability converges toward 1.00.
    """
    if df is None or df.empty:
        return {}

    evidence = {}

    for _, r in df.iterrows():
        team = normalize_team_name(r.get("team_name", ""))
        if not team:
            continue

        pos = str(r.get("position", "MID")).upper()
        bucket = evidence.setdefault(
            team,
            {"def_gkp_credits": 0.0, "squad_credits": 0.0, "live_matches": 0},
        )

        past_entry = r.get("_past_entry")
        if not isinstance(past_entry, dict):
            past_entry = {}

        hist_25_26 = get_history_25_26_entry(r)
        past_minutes = past_entry.get("minutes")
        if past_minutes is None and isinstance(hist_25_26, dict):
            past_minutes = hist_25_26.get("minutes")

        try:
            past_minutes = max(0.0, float(past_minutes or 0.0))
        except (TypeError, ValueError):
            past_minutes = 0.0

        credit = min(1.0, past_minutes / 900.0)
        bucket["squad_credits"] += credit
        if pos in {"DEF", "GKP"}:
            bucket["def_gkp_credits"] += credit

        if start_gw > 1:
            history = r.get("current_season_history", [])
            if isinstance(history, list):
                played = 0
                for m in history:
                    if not isinstance(m, dict):
                        continue
                    try:
                        mins = float(m.get("minutes", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        mins = 0.0
                    if mins > 0:
                        played += 1
                bucket["live_matches"] = max(bucket["live_matches"], played)

    result = {}
    for team, info in evidence.items():
        def_evidence = min(1.0, info["def_gkp_credits"] / 4.0)
        squad_evidence = min(1.0, info["squad_credits"] / 10.0)

        pre_live = 0.65 + (0.22 * def_evidence) + (0.08 * squad_evidence)
        pre_live = max(0.65, min(0.95, pre_live))

        live_share = min(1.0, float(info["live_matches"]) / 5.0)
        reliability = pre_live + ((1.0 - pre_live) * live_share)

        result[team] = max(0.65, min(1.0, reliability))

    return result


def risk_adjust_defensive_xp(raw_xp, appearance_floor, reliability, position):
    """
    Shrink only DEF/GKP decision value toward their appearance floor.
    MID/FWD values and all raw/display xP remain unchanged.
    """
    try:
        raw_xp = max(0.0, float(raw_xp or 0.0))
        appearance_floor = max(0.0, float(appearance_floor or 0.0))
        reliability = max(0.0, min(1.0, float(reliability or 1.0)))
    except (TypeError, ValueError):
        return max(0.0, float(raw_xp or 0.0))

    if str(position or "").upper() not in {"DEF", "GKP"}:
        return raw_xp

    upside = max(0.0, raw_xp - appearance_floor)
    return appearance_floor + (reliability * upside)



# ==============================================================================
# [KEYWORD: LIVE_TEAM_DEFENSIVE_FORM]
# Builds a team-level 26/27 defensive sample from the archived official FPL
# player history. One high-minute DEF/GKP observation represents each team/GW,
# preventing a clean sheet from being counted once per defender.
# ==============================================================================
def load_live_team_defensive_form(path="fpl_actual_history_26_27.json"):
    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}

    if not isinstance(payload, dict):
        return {}

    team_gw = {}
    for gw_key, players in payload.items():
        if not isinstance(players, dict):
            continue
        try:
            gw = int(gw_key)
        except (TypeError, ValueError):
            continue

        for row in players.values():
            if not isinstance(row, dict):
                continue
            pos = str(row.get("position", "")).upper()
            if pos not in {"DEF", "GKP"}:
                continue
            try:
                mins = float(row.get("minutes", 0.0) or 0.0)
            except (TypeError, ValueError):
                mins = 0.0
            if mins < 60.0:
                continue

            team = normalize_team_name(row.get("team_name", ""))
            if not team:
                continue

            key = (team, gw)
            current = team_gw.get(key)
            if current is None or mins > current["minutes"]:
                team_gw[key] = {
                    "minutes": mins,
                    "goals_conceded": max(0.0, float(row.get("goals_conceded", 0.0) or 0.0)),
                    "clean_sheet": 1.0 if float(row.get("clean_sheets", 0.0) or 0.0) > 0 else 0.0,
                }

    grouped = {}
    for (team, _gw), obs in team_gw.items():
        bucket = grouped.setdefault(team, {"gc": [], "cs": []})
        bucket["gc"].append(obs["goals_conceded"])
        bucket["cs"].append(obs["clean_sheet"])

    result = {}
    for team, vals in grouped.items():
        matches = len(vals["gc"])
        if matches <= 0:
            continue
        result[team] = {
            "matches": matches,
            "gc_per_match": float(np.mean(vals["gc"])),
            "cs_rate": float(np.mean(vals["cs"])),
        }
    return result


# ==============================================================================
# [KEYWORD: TEAM_HISTORICAL_DEFENSIVE_QUALITY]
# Builds a real long-term team defensive prior from last-season match evidence.
#
# IMPORTANT:
# - This is team-level evidence, not a club-name/big-six bonus.
# - The prior is trusted only when the current squad has meaningful 25/26 PL
#   evidence. That prevents a promoted club's Championship record from being
#   treated as Premier League defensive evidence.
# - Immediate-GW calibrated market CS probabilities remain authoritative.
# ==============================================================================
def build_team_historical_defensive_quality(team_venue_stats, team_defensive_reliability, live_team_defence=None):
    """
    Return one defensive prior per team.

    Inputs already collected from the local team match files:
      home/away goals conceded
      home/away clean-sheet rates
      match counts

    The resulting quality index is league-relative:
      ~1.00 = elite historical PL defence
      ~0.50 = league-average-ish
      ~0.00 = very weak / little trustworthy PL evidence

    Reliability controls how far we move away from league average.
    """
    if not team_venue_stats:
        return {}

    live_team_defence = live_team_defence or {}
    valid = []
    for team, stats in team_venue_stats.items():
        matches = int(stats.get("matches", 0) or 0)
        gc_pg = float(stats.get("gc_per_match", 0.0) or 0.0)
        cs_rate = float(stats.get("cs_rate", 0.0) or 0.0)
        reliability = float(team_defensive_reliability.get(team, 0.65) or 0.65)

        # Require both a meaningful historical schedule and credible PL squad
        # continuity before treating the match file as a PL defensive prior.
        if matches >= 20 and reliability >= 0.78 and gc_pg > 0:
            valid.append((team, gc_pg, cs_rate))

    if valid:
        league_gc = float(np.mean([x[1] for x in valid]))
        league_cs = float(np.mean([x[2] for x in valid]))
    else:
        # Conservative PL-like fallback only if no usable team sample exists.
        league_gc = 1.45
        league_cs = 0.27

    raw_scores = {}
    for team, stats in team_venue_stats.items():
        matches = int(stats.get("matches", 0) or 0)
        gc_pg = float(stats.get("gc_per_match", league_gc) or league_gc)
        cs_rate = float(stats.get("cs_rate", league_cs) or league_cs)
        reliability = max(
            0.65,
            min(1.0, float(team_defensive_reliability.get(team, 0.65) or 0.65)),
        )

        trustworthy = matches >= 20 and reliability >= 0.78 and gc_pg > 0

        if trustworthy:
            # Clean sheets are the most direct FPL defensive signal.
            cs_relative = cs_rate / max(league_cs, 0.05)
            gc_relative = league_gc / max(gc_pg, 0.35)
            raw = (0.60 * cs_relative) + (0.40 * gc_relative)
        else:
            # Unknown/promoted/new-look teams are not called "bad"; they are
            # simply regressed to a cautious below-average PL prior until live
            # evidence arrives.
            raw = 0.88

        raw_scores[team] = raw

    # Convert the established-team range to a stable 0-1 quality index.
    established_scores = [
        raw_scores[t]
        for t, stats in team_venue_stats.items()
        if int(stats.get("matches", 0) or 0) >= 20
        and float(team_defensive_reliability.get(t, 0.65) or 0.65) >= 0.78
    ]

    if established_scores:
        lo = float(np.percentile(established_scores, 10))
        hi = float(np.percentile(established_scores, 90))
    else:
        lo, hi = 0.75, 1.25

    if hi <= lo:
        hi = lo + 0.01

    result = {}
    for team, stats in team_venue_stats.items():
        reliability = max(
            0.65,
            min(1.0, float(team_defensive_reliability.get(team, 0.65) or 0.65)),
        )
        matches = int(stats.get("matches", 0) or 0)
        trustworthy = matches >= 20 and reliability >= 0.78

        if trustworthy:
            quality = (raw_scores[team] - lo) / (hi - lo)
            quality = max(0.10, min(1.00, quality))
        else:
            quality = 0.35

        # Reliability shrinks the quality estimate toward neutral.
        quality = 0.50 + ((quality - 0.50) * reliability)

        base_cs = max(0.05, min(0.65, float(stats.get("cs_rate", league_cs) or league_cs)))
        base_home_cs = max(0.05, min(0.70, float(stats.get("home_cs_rate", league_cs) or league_cs)))
        base_away_cs = max(0.04, min(0.65, float(stats.get("away_cs_rate", league_cs) or league_cs)))
        base_gc = max(0.45, min(2.80, float(stats.get("gc_per_match", league_gc) or league_gc)))
        base_home_gc = max(0.40, min(2.80, float(stats.get("home_gc_per_match", league_gc) or league_gc)))
        base_away_gc = max(0.45, min(3.00, float(stats.get("away_gc_per_match", league_gc) or league_gc)))

        # Current-season team defence earns useful authority much sooner than the
        # old eight-match ramp, while remaining bounded to avoid treating three
        # clean sheets as a permanent elite-defence conclusion. At three matches
        # the live sample carries ~39% authority; at five+ it caps at 65%.
        live = live_team_defence.get(team, {}) if isinstance(live_team_defence, dict) else {}
        live_matches = int(live.get("matches", 0) or 0) if isinstance(live, dict) else 0
        live_authority = min(0.65, 0.65 * (live_matches / 5.0)) if live_matches > 0 else 0.0
        live_cs = max(0.02, min(0.75, float(live.get("cs_rate", base_cs) or 0.0))) if live_matches else base_cs
        # Avoid a zero-GC sample producing an impossible future-goals anchor.
        live_gc = max(0.35, min(2.80, float(live.get("gc_per_match", base_gc) or 0.0))) if live_matches else base_gc

        blended_cs = ((1.0 - live_authority) * base_cs) + (live_authority * live_cs)
        blended_gc = ((1.0 - live_authority) * base_gc) + (live_authority * live_gc)
        # Venue splits are not learned from only a few matches; move both venue
        # priors toward the live all-venue signal instead.
        blended_home_cs = ((1.0 - live_authority) * base_home_cs) + (live_authority * live_cs)
        blended_away_cs = ((1.0 - live_authority) * base_away_cs) + (live_authority * live_cs)
        blended_home_gc = ((1.0 - live_authority) * base_home_gc) + (live_authority * live_gc)
        blended_away_gc = ((1.0 - live_authority) * base_away_gc) + (live_authority * live_gc)

        # Strong live defence also raises the generic quality index, but only
        # through the same bounded authority.
        live_quality = max(0.10, min(1.00, (0.60 * (live_cs / max(league_cs, 0.05))) + (0.40 * (league_gc / max(live_gc, 0.35)))))
        live_quality = max(0.10, min(1.00, live_quality))
        quality = ((1.0 - live_authority) * quality) + (live_authority * live_quality)

        result[team] = {
            "quality_index": max(0.10, min(1.00, quality)),
            "cs_rate": max(0.05, min(0.70, blended_cs)),
            "home_cs_rate": max(0.05, min(0.72, blended_home_cs)),
            "away_cs_rate": max(0.04, min(0.70, blended_away_cs)),
            "gc_per_match": max(0.35, min(2.80, blended_gc)),
            "home_gc_per_match": max(0.35, min(2.80, blended_home_gc)),
            "away_gc_per_match": max(0.35, min(3.00, blended_away_gc)),
            "reliability": reliability,
            "matches": matches,
            "live_matches": live_matches,
            "live_cs_rate": round(live_cs, 4) if live_matches else None,
            "live_gc_per_match": round(float(live.get("gc_per_match", 0.0) or 0.0), 4) if live_matches else None,
            "live_defence_authority": round(live_authority, 4),
        }

    return result


def projected_future_opponent_xg(
    team_defensive_prior,
    is_home,
    opponent_fdr,
    own_team_fdr=3.0,
):
    """
    Conservative future-GW opponent-goal expectation.

    Inputs are all available at prediction time:
      - long-run own-team goals-conceded prior;
      - prediction-safe Dynamic FDR of the opponent;
      - prediction-safe Dynamic FDR of the player's own team;
      - home/away venue.

    Dynamic FDR is continuous here. We intentionally do not round it back to
    integer FDR buckets, otherwise the dynamic layer barely changes future xP.
    """
    if not isinstance(team_defensive_prior, dict):
        return None

    base_gc = float(
        team_defensive_prior.get(
            "home_gc_per_match" if is_home else "away_gc_per_match",
            team_defensive_prior.get("gc_per_match", 1.45),
        )
        or 1.45
    )

    opp = max(1.0, min(5.0, float(opponent_fdr or 3.0)))
    own = max(1.0, min(5.0, float(own_team_fdr or 3.0)))

    # Pair 5+6 correction: future concession risk must be driven primarily by
    # opponent ATTACK strength versus own DEFENCE strength. The previous version
    # leaned too heavily on a strong historical goals-conceded prior, which could
    # leave an Everton defender with an implausibly high clean-sheet probability
    # away to an elite attack. Use the league scoring environment as the neutral
    # anchor, then let the two continuous Dynamic-FDR components move it.
    league_goals_per_team = 1.45
    attack_multiplier = math.exp(0.230 * (opp - 3.0))
    defence_multiplier = math.exp(-0.180 * (own - 3.0))

    # `is_home` is the defender's team venue. If the defender is away, the
    # opponent is at home and receives the corresponding attacking edge.
    venue_multiplier = 0.94 if is_home else 1.08

    dynamic_projection = (
        league_goals_per_team
        * attack_multiplier
        * defence_multiplier
        * venue_multiplier
    )

    # Retain a small amount of the long-run team-specific defensive prior for
    # stability, but do not allow it to dominate the actual opponent matchup.
    # This is especially important early in the season when a few clean sheets
    # can otherwise make red fixtures look falsely safe.
    historical_projection = base_gc * venue_multiplier
    projected = (0.80 * dynamic_projection) + (0.20 * historical_projection)

    return max(0.40, min(3.40, projected))


def blend_future_clean_sheet_probability(
    heuristic_cs_prob,
    team_defensive_prior,
    is_home,
    opponent_fdr,
    own_team_fdr=3.0,
):
    """
    Evidence-aware future clean-sheet probability.

    Unlike the immediate GW, future fixtures do not yet have the full calibrated
    market/model score matrix. We therefore blend three causal pre-match signals:

      65% projected zero-goal probability from future opponent xG
      15% long-run venue clean-sheet prior
      20% Dynamic-FDR fixture heuristic

    Reliability shrinks the historical component toward the fixture evidence.
    The result is bounded and intentionally conservative.
    """
    heuristic = max(0.05, min(0.70, float(heuristic_cs_prob or 0.25)))

    if not isinstance(team_defensive_prior, dict):
        return heuristic

    historical_cs = float(
        team_defensive_prior.get(
            "home_cs_rate" if is_home else "away_cs_rate",
            team_defensive_prior.get("cs_rate", heuristic),
        )
        or heuristic
    )
    historical_cs = max(0.05, min(0.70, historical_cs))

    reliability = max(
        0.65,
        min(1.0, float(team_defensive_prior.get("reliability", 0.65) or 0.65)),
    )

    future_opp_xg = projected_future_opponent_xg(
        team_defensive_prior,
        is_home,
        opponent_fdr,
        own_team_fdr,
    )
    poisson_cs = (
        math.exp(-future_opp_xg)
        if future_opp_xg is not None
        else heuristic
    )

    # Historical defensive form remains useful, but it must not overpower the
    # opponent-specific attack-v-defence matchup. Any missing historical
    # authority flows mainly to the xG-derived stream.
    historical_weight = 0.15 * reliability
    released_weight = 0.15 - historical_weight
    poisson_weight = 0.65 + (released_weight * 0.75)
    heuristic_weight = 0.20 + (released_weight * 0.25)

    blended = (
        poisson_weight * poisson_cs
        + historical_weight * historical_cs
        + heuristic_weight * heuristic
    )

    return max(0.05, min(0.70, blended))


def expected_future_goals_conceded(
    team_defensive_prior,
    is_home,
    opponent_fdr,
    own_team_fdr=3.0,
):
    """
    Future expected concessions used for DEF/GKP FPL deductions.

    This intentionally shares the same continuous Dynamic-FDR projection as the
    future clean-sheet model so CS points and goals-conceded deductions cannot
    disagree simply because one used continuous ratings and the other rounded
    integer FDR buckets.
    """
    return projected_future_opponent_xg(
        team_defensive_prior,
        is_home,
        opponent_fdr,
        own_team_fdr,
    )


# ==============================================================================
# [KEYWORD: HISTORICAL_RATE_FALLBACK]
# If the separate 25/26 archive is unavailable for a player, derive the
# historical rates from that player's 2025/26 history_past entry when possible.
# ==============================================================================
def get_history_25_26_entry(row):
    history = row.get("history_past", [])
    if not isinstance(history, list):
        return None

    for season in history:
        if not isinstance(season, dict):
            continue
        season_name = str(season.get("season_name", "")).replace("\\", "")
        if "2025" in season_name and "26" in season_name:
            return season

    return None


def derive_history_rate(history_entry, metric_name):
    if not isinstance(history_entry, dict):
        return None

    minutes = float(history_entry.get("minutes", 0.0) or 0.0)
    if minutes <= 0:
        return None

    total_metric = history_entry.get(metric_name)
    if total_metric is None or pd.isna(total_metric):
        return None

    return (float(total_metric) / minutes) * 90.0




# ==============================================================================
# [KEYWORD: PLAYER_MODEL_CALIBRATION_FEEDBACK]
# STEP 7 — bounded population-level feedback
# ==============================================================================
MODEL_CALIBRATION_FILE = "model_calibration.json"


def load_player_model_calibration(path=MODEL_CALIBRATION_FILE):
    """
    Load machine-readable Step 7 calibration recommendations.

    Safety behavior:
    - missing/corrupt file -> neutral factors;
    - disabled stage -> neutral factors;
    - unknown position -> neutral factors.

    This means adding Step 7 cannot break the prediction pipeline.
    """
    neutral = {
        "enabled": False,
        "stage": "UNAVAILABLE",
        "completed_gameweeks": 0,
        "by_position": {},
    }

    if not os.path.exists(path):
        return neutral

    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return neutral

    season = payload.get("season_to_date", {})
    bounded = season.get("bounded_calibration", {})
    readiness = season.get("readiness", {})

    if not isinstance(bounded, dict):
        bounded = {}

    return {
        "enabled": bool(bounded.get("enabled", False)),
        "stage": readiness.get("stage", "UNKNOWN"),
        "completed_gameweeks": int(
            bounded.get(
                "completed_gameweeks",
                readiness.get("completed_gameweeks", 0),
            )
            or 0
        ),
        "by_position": (
            bounded.get("by_position", {})
            if isinstance(bounded.get("by_position", {}), dict)
            else {}
        ),
        "version": bounded.get("version"),
    }


def player_calibration_factors(calibration, position):
    """
    Return neutral-or-bounded (xP, xG, xA) factors for a position.

    The calibration file itself decides readiness. generate_predictions.py does
    not override that gate.
    """
    if not calibration.get("enabled", False):
        return 1.0, 1.0, 1.0

    pos = str(position or "").upper()
    block = calibration.get("by_position", {}).get(pos, {})
    if not isinstance(block, dict):
        return 1.0, 1.0, 1.0

    def factor(metric):
        item = block.get(metric, {})
        if not isinstance(item, dict) or not item.get("ready", False):
            return 1.0
        try:
            value = float(item.get("factor", 1.0))
        except (TypeError, ValueError):
            return 1.0
        # Defensive hard-stop. Upstream bounds are narrower than this.
        return max(0.85, min(1.15, value))

    return factor("xp"), factor("xg"), factor("xa")


def apply_bounded_player_calibration(df, calibration):
    """
    Apply Step 7 population-level calibration AFTER the football model has
    generated its raw values.

    Raw values are preserved for audit:
      raw_predicted_xP
      raw_predicted_xg
      raw_predicted_xa

    xP factor:
      applied to predicted_xP + every predicted_xp_by_gw entry and optimizer
      xP maps, so Team/Transfers consume the same calibrated decision signal.

    xG/xA factors:
      applied to immediate displayed/archived xG/xA outputs.

    No player/team names are referenced anywhere.
    """
    if df.empty:
        return df

    df = df.copy()

    df["raw_predicted_xP"] = df["predicted_xP"]
    df["raw_predicted_xg"] = df["predicted_xg"]
    df["raw_predicted_xa"] = df["predicted_xa"]

    # In transparent-component mode, xG/xA calibration is consumed upstream
    # while the attacking events are constructed. The old residual xP factor
    # remains visible for diagnostics but is deliberately NOT applied after
    # FPL scoring, otherwise the displayed xP could not equal its components.
    if TRANSPARENT_COMPONENT_XP:
        position_counts = (
            df["position"].astype(str).str.upper().value_counts().to_dict()
            if "position" in df.columns
            else {}
        )
        applied_count = 0
        for idx, row in df.iterrows():
            xp_factor, xg_factor, xa_factor = player_calibration_factors(
                calibration, row.get("position")
            )
            if abs(xg_factor - 1.0) > 1e-9 or abs(xa_factor - 1.0) > 1e-9:
                applied_count += 1
            df.at[idx, "player_calibration_xp_factor"] = round(xp_factor, 4)
            df.at[idx, "player_calibration_xg_factor"] = round(xg_factor, 4)
            df.at[idx, "player_calibration_xa_factor"] = round(xa_factor, 4)

        df["predicted_points"] = df["predicted_xP"]
        print(
            f"[Player Calibration] Stage: {calibration.get('stage', 'UNKNOWN')} | "
            f"completed GWs: {calibration.get('completed_gameweeks', 0)}"
        )
        print(
            f"[Player Calibration] Event calibration applied: "
            f"{'YES' if calibration.get('enabled', False) else 'NO'} | "
            f"players with non-neutral xG/xA factors: {applied_count}"
        )
        print(
            "[Player Calibration] Residual xP multiplier is diagnostic-only; "
            "final xP is the exact sum of FPL scoring components."
        )
        for pos in ["GKP", "DEF", "MID", "FWD"]:
            xp_factor, xg_factor, xa_factor = player_calibration_factors(calibration, pos)
            affected = int(position_counts.get(pos, 0) or 0)
            print(
                f"[Player Calibration] {pos}: xP residual ×{xp_factor:.4f} (diagnostic) | "
                f"xG ×{xg_factor:.4f} | xA ×{xa_factor:.4f} | players: {affected}"
            )
        return df

    applied_count = 0

    for idx, row in df.iterrows():
        xp_factor, xg_factor, xa_factor = player_calibration_factors(
            calibration,
            row.get("position"),
        )

        if (
            abs(xp_factor - 1.0) > 1e-9
            or abs(xg_factor - 1.0) > 1e-9
            or abs(xa_factor - 1.0) > 1e-9
        ):
            applied_count += 1

        df.at[idx, "predicted_xP"] = round(
            max(0.0, float(row.get("predicted_xP", 0.0) or 0.0) * xp_factor),
            2,
        )

        df.at[idx, "predicted_xg"] = round(
            max(0.0, float(row.get("predicted_xg", 0.0) or 0.0) * xg_factor),
            2,
        )

        df.at[idx, "predicted_xa"] = round(
            max(0.0, float(row.get("predicted_xa", 0.0) or 0.0) * xa_factor),
            2,
        )

        xp_map = row.get("predicted_xp_by_gw", {})
        if isinstance(xp_map, dict):
            df.at[idx, "predicted_xp_by_gw"] = {
                key: round(max(0.0, float(value or 0.0) * xp_factor), 2)
                for key, value in xp_map.items()
            }

        optimizer_map = row.get("optimizer_xp_by_gw", {})
        if isinstance(optimizer_map, dict):
            df.at[idx, "optimizer_xp_by_gw"] = {
                key: round(max(0.0, float(value or 0.0) * xp_factor), 2)
                for key, value in optimizer_map.items()
            }

        if "optimizer_xP" in df.columns:
            optimizer_scalar = row.get(
                "optimizer_xP",
                row.get("predicted_xP", 0.0),
            )

            if isinstance(optimizer_scalar, (dict, list, tuple, set)):
                optimizer_scalar = row.get("predicted_xP", 0.0)

            try:
                optimizer_scalar = float(optimizer_scalar or 0.0)
            except (TypeError, ValueError):
                optimizer_scalar = float(
                    row.get("predicted_xP", 0.0) or 0.0
                )

            df.at[idx, "optimizer_xP"] = round(
                max(
                    0.0,
                    optimizer_scalar * xp_factor,
                ),
                2,
            )

        df.at[idx, "player_calibration_xp_factor"] = round(xp_factor, 4)
        df.at[idx, "player_calibration_xg_factor"] = round(xg_factor, 4)
        df.at[idx, "player_calibration_xa_factor"] = round(xa_factor, 4)

    df["predicted_points"] = df["predicted_xP"]

    print(
        f"[Player Calibration] Stage: {calibration.get('stage', 'UNKNOWN')} | "
        f"completed GWs: {calibration.get('completed_gameweeks', 0)}"
    )
    print(
        f"[Player Calibration] Applied: "
        f"{'YES' if calibration.get('enabled', False) else 'NO'} | "
        f"players with non-neutral factors: {applied_count}"
    )

    # Pass 5K — transparency only.
    position_counts = (
        df["position"].astype(str).str.upper().value_counts().to_dict()
        if "position" in df.columns
        else {}
    )

    for pos in ["GKP", "DEF", "MID", "FWD"]:
        xp_factor, xg_factor, xa_factor = player_calibration_factors(
            calibration,
            pos,
        )
        affected = int(position_counts.get(pos, 0) or 0)

        print(
            f"[Player Calibration] {pos}: "
            f"xP ×{xp_factor:.4f} ({(xp_factor - 1.0) * 100:+.2f}%) | "
            f"xG ×{xg_factor:.4f} ({(xg_factor - 1.0) * 100:+.2f}%) | "
            f"xA ×{xa_factor:.4f} ({(xa_factor - 1.0) * 100:+.2f}%) | "
            f"players: {affected}"
        )

    return df



# ==============================================================================
# [KEYWORD: PLAYER_PREDICTION_HISTORY]
#
# PURPOSE
# -------
# `fpl_predictions_latest.json` is intentionally overwritten every time the
# pipeline is run. That is correct for the live dashboard, but it means we would
# otherwise lose what the model predicted before each Gameweek.
#
# This archive stores a compact snapshot of EVERY player's current-GW prediction
# so that, after the matches are played, we can compare:
#
#   predicted xP       vs actual FPL points
#   predicted xG       vs actual xG
#   predicted xA       vs actual xA
#   predicted xDC      vs actual defensive contribution
#   expected minutes   vs actual minutes
#
# IMPORTANT DESIGN RULES
# ----------------------
# 1. This function DOES NOT change any prediction.
# 2. It only saves the model output that already exists.
# 3. The first snapshot for a Gameweek is preserved as `canonical`.
# 4. The most recent pre-deadline run is kept as `latest`.
# 5. Future calibration should normally evaluate `latest`, while `canonical`
#    remains useful for auditing how the model evolved during the week.
# 6. No player/team-specific corrections are stored here.
# ==============================================================================
PLAYER_PREDICTION_HISTORY_FILE = "player_prediction_history.json"
PLAYER_ACTUAL_HISTORY_FILE = "fpl_actual_history_26_27.json"


def build_player_forecast_residual_profiles(start_gw):
    """
    Build a conservative player-level calibration profile from predictions that
    were made BEFORE completed Gameweeks and the actual FPL points that followed.

    Why this exists
    ---------------
    xG/xA should remain the primary forward-looking signal, but the model should
    also learn when it repeatedly over- or under-predicts the SAME player's FPL
    output.  This catches persistent model blind spots such as finishing/bonus/DC
    realization that are not fully represented by the raw attacking-event model.

    Safeguards
    ----------
    * only completed GWs before ``start_gw`` are used;
    * ``latest`` pre-deadline snapshots are preferred over canonical snapshots;
    * both predicted and actual minutes must indicate a meaningful appearance;
    * each weekly residual is clipped so one haul cannot dominate;
    * at least four comparable matches are required;
    * the final adjustment is capped at +/-0.50 xP per GW and is later horizon-
      decayed, so this is a calibration nudge rather than a replacement model.
    """
    profiles = {}

    if not (os.path.exists(PLAYER_PREDICTION_HISTORY_FILE) and os.path.exists(PLAYER_ACTUAL_HISTORY_FILE)):
        return profiles

    try:
        with open(PLAYER_PREDICTION_HISTORY_FILE, "r", encoding="utf-8") as f:
            prediction_history = json.load(f)
        with open(PLAYER_ACTUAL_HISTORY_FILE, "r", encoding="utf-8") as f:
            actual_history = json.load(f)
    except Exception:
        return profiles

    if not isinstance(prediction_history, dict) or not isinstance(actual_history, dict):
        return profiles

    # [KEYWORD: RESIDUAL_MEMORY_CAUSALITY] Share calibration's timestamp policy.
    with open("fixture_prediction_history.json", encoding="utf-8") as handle:
        fixture_history = json.load(handle)
    observations = {}

    def _identity(name, team):
        return f"{clean_player_name(name)}|{clean_string(team)}"

    for gw in range(1, max(1, int(start_gw))):
        pred_block = prediction_history.get(str(gw), {})
        actual_block = actual_history.get(str(gw), {})
        if not isinstance(pred_block, dict) or not isinstance(actual_block, dict):
            continue

        # The latest pre-deadline prediction is the fairest evaluation snapshot.
        snapshot = select_player_snapshot(pred_block, fixture_history.get(str(gw), {})) or {}
        pred_players = snapshot.get("players", {}) if isinstance(snapshot, dict) else {}
        if not isinstance(pred_players, dict) or not isinstance(actual_block, dict):
            continue

        actual_by_id = {}
        actual_by_identity = {}
        for akey, actual in actual_block.items():
            if not isinstance(actual, dict):
                continue
            try:
                aid = actual.get("id", akey)
                if aid is not None and str(aid).strip().isdigit():
                    actual_by_id[str(int(aid))] = actual
            except Exception:
                pass
            actual_by_identity[_identity(actual.get("web_name", ""), actual.get("team_name", ""))] = actual

        for pkey, pred in pred_players.items():
            if not isinstance(pred, dict):
                continue

            actual = None
            pid = pred.get("id")
            try:
                if pid is not None and str(pid).strip().isdigit():
                    actual = actual_by_id.get(str(int(pid)))
            except Exception:
                actual = None
            if actual is None:
                actual = actual_by_identity.get(_identity(pred.get("web_name", ""), pred.get("team_name", "")))
            if not isinstance(actual, dict):
                continue

            try:
                pred_xp = float(pred.get("predicted_xp", 0.0) or 0.0)
                pred_minutes = float(pred.get("expected_minutes", 0.0) or 0.0)
                actual_points = float(actual.get("total_points", 0.0) or 0.0)
                actual_minutes = float(actual.get("minutes", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue

            # Compare like with like: this layer is about scoring realization, not
            # unexpected benchings/injuries, which are handled by the role model.
            if pred_minutes < 60.0 or actual_minutes < 60.0 or pred_xp <= 0.0:
                continue

            residual = max(-4.0, min(6.0, actual_points - pred_xp))
            identity = _identity(pred.get("web_name", ""), pred.get("team_name", ""))
            if not identity.strip("|"):
                continue

            observations.setdefault(identity, []).append({
                "gw": int(gw),
                "predicted_xp": pred_xp,
                "actual_points": actual_points,
                "residual": residual,
                "actual_return": 1.0 if actual_points >= 5.0 else 0.0,
                # Expected points are a mean, not a probability of a 5+ return.
                # Do not manufacture a binary predicted-return label.
            })

    for identity, rows in observations.items():
        if len(rows) < 4:
            continue

        rows = sorted(rows, key=lambda r: r["gw"])
        latest_gw = max(r["gw"] for r in rows)
        weights = [0.85 ** max(0, latest_gw - r["gw"]) for r in rows]
        weight_sum = max(sum(weights), 1e-9)
        weighted_residual = sum(r["residual"] * w for r, w in zip(rows, weights)) / weight_sum
        residuals = sorted(r["residual"] for r in rows)
        n = len(residuals)
        if n % 2:
            median_residual = residuals[n // 2]
        else:
            median_residual = 0.5 * (residuals[n // 2 - 1] + residuals[n // 2])

        robust_residual = (0.60 * weighted_residual) + (0.40 * median_residual)
        positive_rate = sum(1 for r in rows if r["residual"] > 0.75) / float(n)
        negative_rate = sum(1 for r in rows if r["residual"] < -0.75) / float(n)
        directional_consistency = positive_rate - negative_rate
        actual_return_rate = sum(r["actual_return"] for r in rows) / float(n)
        # No probability distribution is archived for past pre-deadline forecasts.
        # Therefore we must not infer P(5+) from a threshold on expected xP.
        # Base the residual correction on actual-minus-predicted points and
        # consistent positive/negative residuals instead.
        predicted_return_rate = None
        return_surprise = None

        calibration_score = (
            0.70 * math.tanh(robust_residual / 2.5)
            + 0.30 * max(-1.0, min(1.0, directional_consistency))
        )
        sample_authority = min(1.0, n / 5.0)
        xp_adjustment = max(
            -0.50,
            min(0.50, 0.50 * calibration_score * sample_authority),
        )

        profiles[identity] = {
            "matches": n,
            "weighted_residual": weighted_residual,
            "median_residual": median_residual,
            "robust_residual": robust_residual,
            "positive_rate": positive_rate,
            "negative_rate": negative_rate,
            "actual_return_rate": actual_return_rate,
            "predicted_return_rate": predicted_return_rate,
            "return_surprise": return_surprise,
            "sample_authority": sample_authority,
            "calibration_score": calibration_score,
            "xp_adjustment": xp_adjustment,
        }

    return profiles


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
            "raw_predicted_xp": _history_safe_value(
                row.get("raw_predicted_xP", predicted_xp)
            ),
            "optimizer_xp": _history_safe_value(optimizer_xp),
            "predicted_xg": _history_safe_value(row.get("predicted_xg")),
            "raw_predicted_xg": _history_safe_value(
                row.get("raw_predicted_xg", row.get("predicted_xg"))
            ),
            "predicted_xa": _history_safe_value(row.get("predicted_xa")),
            "raw_predicted_xa": _history_safe_value(
                row.get("raw_predicted_xa", row.get("predicted_xa"))
            ),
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
            # Preserve the exact per-component xP model state for prospective
            # post-GW calibration against official event-live ``explain``.
            "xp_components": _history_safe_value(
                (
                    row.get("xp_components_by_gw", {})
                    if isinstance(row.get("xp_components_by_gw", {}), dict)
                    else {}
                ).get(gw_key, {})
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

    # [KEYWORD: ARCHIVE_CAPTAIN_STRATEGIES] Preserve the exact published orders
    # alongside this forecast; future History must not rerank with newer code.
    from utils.captaincy_tracking import snapshot_captaincy_orders
    captaincy_orders=snapshot_captaincy_orders(predictions_df.to_dict('records'),gw)

    return {
        "gameweek": gw,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "player_count": len(players),
        "numeric_id_count": numeric_id_count,
        "missing_id_count": missing_id_count,
        "players": players,
        "captaincy_orders": captaincy_orders,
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
        _atomic_write_json(history_file, history, indent=2, ensure_ascii=False)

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


def generate_predictions(start_gw=None, max_horizon=None):

    # Step 7 calibration is neutral until model_calibration.json reaches its
    # evidence gate (currently <6 completed GWs => no prediction changes).
    player_model_calibration = load_player_model_calibration()

    """
    Generate player predictions from the automatically resolved current/next GW
    through the requested horizon.

    By default, the horizon now extends to GW38. This means:
      - before GW1: GW1 -> GW38
      - after GW1:  GW2 -> GW38
      - after GW10: GW11 -> GW38

    A finite ``max_horizon`` can still be supplied manually for debugging or
    faster local tests, and the range is always capped at GW38.
    """
    if start_gw is None:
        start_gw = get_current_gameweek()

    start_gw = max(1, min(38, int(start_gw)))

    if max_horizon is None:
        end_gw = 38
    else:
        max_horizon = max(1, int(max_horizon))
        end_gw = min(38, start_gw + max_horizon - 1)

    target_gws = list(range(start_gw, end_gw + 1))
    print(
        f"[Phase 2] Executing Tactical xDC Engine for GWs {target_gws} "
        f"(Start GW: {start_gw}, Horizon: {end_gw})..."
    )

    # ==========================================================================
    # [KEYWORD: DATA_LOADING]
    # Ingestion of core JSON assets.
    # ==========================================================================
    try:
        df = pd.read_json("fpl_features.json")
    except Exception as e:
        print(f"[Phase 2 CRITICAL FAILURE] Could not load fpl_features.json: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # Player-level forecast-vs-actual memory. This is built only from completed
    # Gameweeks and is used as a small, auditable calibration correction later.
    player_forecast_residual_profiles = build_player_forecast_residual_profiles(start_gw)
    if player_forecast_residual_profiles:
        print(
            f"[Player Residual Calibration] Built profiles for "
            f"{len(player_forecast_residual_profiles)} players from completed GWs."
        )

    # Dynamic team-strength ratings are generated immediately before the fixture
    # model in run_pipeline.py. The current target GW uses prediction-safe ratings
    # (prior GWs only); later horizon GWs may use the live state containing results
    # already completed at the time this pipeline run occurs.
    dynamic_fdr_payload = load_dynamic_team_ratings()
    # The pipeline builds this BEFORE player forecasting from prediction-safe
    # completed-form ratings. Do not consume post-player fdr_horizon_matrix.json.
    with open("relative_fdr_inputs.json", "r", encoding="utf-8") as _rel_file:
        relative_fdr_inputs = json.load(_rel_file).get("teams", {})


    # ==========================================================================
    # [KEYWORD: PRESEASON_DATA_LOADING]
    # Flattens the actual supplied structure:
    # [{"team": "...", "players": [{"player": "...", ...}, ...]}, ...]
    # ==========================================================================
    preseason_entries = []

    if os.path.exists("fpl_preseason_data.json"):
        try:
            with open("fpl_preseason_data.json", "r", encoding="utf-8") as psf:
                raw_preseason = json.load(psf)

            if isinstance(raw_preseason, list):
                for team_block in raw_preseason:
                    if not isinstance(team_block, dict):
                        continue

                    block_team = team_block.get("team", "")
                    players = team_block.get("players", [])

                    if isinstance(players, list):
                        for player in players:
                            if not isinstance(player, dict):
                                continue
                            entry = dict(player)
                            entry["team_name"] = block_team
                            preseason_entries.append(entry)
                    else:
                        # Also support a flat list of player records.
                        entry = dict(team_block)
                        preseason_entries.append(entry)

            elif isinstance(raw_preseason, dict):
                if isinstance(raw_preseason.get("players"), list):
                    block_team = raw_preseason.get("team", "")
                    for player in raw_preseason["players"]:
                        if isinstance(player, dict):
                            entry = dict(player)
                            entry["team_name"] = block_team
                            preseason_entries.append(entry)
                else:
                    for key, player in raw_preseason.items():
                        if isinstance(player, dict):
                            entry = dict(player)
                            if not entry.get("id"):
                                entry["id"] = key
                            preseason_entries.append(entry)

            print(f"[Data Loading] Ingested pre-season metrics for {len(preseason_entries)} players.")
        except Exception as e:
            print(f"[Data Warning] Could not parse fpl_preseason_data.json: {e}")

    preseason_lookup = build_player_lookup(preseason_entries)

    # ==========================================================================
    # [KEYWORD: HISTORICAL_ARCHIVE_LOADING]
    # ==========================================================================
    past_entries = []

    if os.path.exists("fpl_history_25_26.json"):
        try:
            with open("fpl_history_25_26.json", "r", encoding="utf-8") as pf:
                past_archive = json.load(pf)

            if isinstance(past_archive, dict):
                for archive_key, player in past_archive.items():
                    if isinstance(player, dict):
                        entry = dict(player)
                        if not entry.get("id"):
                            entry["id"] = archive_key
                        past_entries.append(entry)
            elif isinstance(past_archive, list):
                past_entries = [p for p in past_archive if isinstance(p, dict)]

            print(
                f"[Data Loading] Ingested 25/26 historical baseline archive "
                f"for {len(past_entries)} players."
            )
        except Exception as e:
            print(f"[Data Warning] Could not parse fpl_history_25_26.json: {e}")

    past_lookup = build_player_lookup(past_entries)

    # Match both external sources to each current FPL feature row.
    df["_preseason_entry"] = df.apply(lambda r: find_player_record(r, preseason_lookup), axis=1)
    df["_past_entry"] = df.apply(lambda r: find_player_record(r, past_lookup), axis=1)

    preseason_match_count = int(df["_preseason_entry"].apply(lambda x: isinstance(x, dict)).sum())
    past_match_count = int(df["_past_entry"].apply(lambda x: isinstance(x, dict)).sum())

    print(f"[Data Matching] Pre-season players matched: {preseason_match_count}/{len(df)}")
    print(f"[Data Matching] 25/26 players matched: {past_match_count}/{len(df)}")

    # Decision-only team defensive uncertainty. Raw player xP is untouched.
    team_defensive_reliability = build_team_defensive_reliability(df, start_gw)

    # Generic team+position absence pressure from confirmed-out regulars.
    unavailable_regulars = {}
    for _, availability_row in df.iterrows():
        availability_mult, _, _ = get_player_availability(availability_row)
        if availability_mult > 0.0:
            continue
        if get_historical_starts_from_row(availability_row) < 10.0:
            continue
        key = (
            normalize_team_name(availability_row.get("team_name", "")),
            str(availability_row.get("position", "MID")).upper(),
        )
        unavailable_regulars[key] = unavailable_regulars.get(key, 0) + 1

    # ==========================================================================
    # [KEYWORD: TEAM_SELECTION_ROLE_CONTEXT]
    # Reconstruct the latest broad team/position selection pattern from official
    # FPL element-summary history. This is NOT an exact CB/LB/RB tactical map --
    # the public FPL API only supplies GKP/DEF/MID/FWD -- but it lets the model
    # recognise recent starters, replacement opportunities and role changes.
    # ==========================================================================
    role_opportunity_pressure = {}
    for _, role_row in df.iterrows():
        historical_starts = get_historical_starts_from_row(role_row)
        if historical_starts < 8.0:
            continue
        availability_mult, _, _ = get_player_availability(role_row)
        key = (
            normalize_team_name(role_row.get("team_name", "")),
            str(role_row.get("position", "MID")).upper(),
        )
        # Confirmed absences count fully; doubts contribute proportionally.
        pressure = max(0.0, min(1.0, 1.0 - float(availability_mult)))
        if pressure > 0.0:
            role_opportunity_pressure[key] = (
                role_opportunity_pressure.get(key, 0.0) + pressure
            )

    latest_role_observation_by_index = {}
    team_position_latest_round = {}

    for idx, role_row in df.iterrows():
        obs = get_latest_completed_role_observation(
            role_row.get("current_season_history", [])
        )
        latest_role_observation_by_index[idx] = obs
        key = (
            normalize_team_name(role_row.get("team_name", "")),
            str(role_row.get("position", "MID")).upper(),
        )
        team_position_latest_round[key] = max(
            int(team_position_latest_round.get(key, 0) or 0),
            int(obs.get("round", 0) or 0),
        )

    team_position_latest_starters = {}
    team_position_latest_appearances = {}
    team_position_latest_regular_absences = {}

    for idx, role_row in df.iterrows():
        key = (
            normalize_team_name(role_row.get("team_name", "")),
            str(role_row.get("position", "MID")).upper(),
        )
        obs = latest_role_observation_by_index.get(idx, {})
        latest_round = int(team_position_latest_round.get(key, 0) or 0)
        if latest_round <= 0 or int(obs.get("round", 0) or 0) != latest_round:
            continue

        if bool(obs.get("started", False)):
            team_position_latest_starters[key] = (
                team_position_latest_starters.get(key, 0) + 1
            )
        if float(obs.get("minutes", 0.0) or 0.0) > 0.0:
            team_position_latest_appearances[key] = (
                team_position_latest_appearances.get(key, 0) + 1
            )

        if (
            get_historical_starts_from_row(role_row) >= 10.0
            and float(obs.get("minutes", 0.0) or 0.0) <= 0.0
        ):
            team_position_latest_regular_absences[key] = (
                team_position_latest_regular_absences.get(key, 0) + 1
            )

    # ==========================================================================
    # Existing fixture / historical match loading.
    # ==========================================================================
    fixture_df = pd.DataFrame()
    try:
        fixture_df = pd.read_json("fpl_fixture_predictions.json")
    except Exception:
        pass

    all_matches = []
    try:
        with open("matches.json", "r", encoding="utf-8") as f:
            all_matches = json.load(f)
    except Exception:
        pass

    # ==========================================================================
    # [KEYWORD: TEAM_VENUE_ATTACK_DEFENSE]
    # Calculation of home/away attacking and defensive goal averages per team.
    # ==========================================================================
    team_venue_stats = {}
    teams_list = df["team_name"].dropna().unique()

    for team in teams_list:
        norm_t = normalize_team_name(team)
        safe_name = team.lower().replace(" ", "_").replace("&", "").replace("-", "_") + ".json"
        team_file_path = os.path.join("teams", safe_name)

        home_goals_scored, home_goals_conceded = [], []
        away_goals_scored, away_goals_conceded = [], []

        if os.path.exists(team_file_path):
            try:
                with open(team_file_path, "r", encoding="utf-8") as tf:
                    t_matches = json.load(tf)

                for m in t_matches:
                    is_home = str(m.get("venue", "")).lower() == "home"
                    scored = float(m.get("goals_scored", 0) or 0)
                    conceded = float(m.get("goals_conceded", 0) or 0)

                    if is_home:
                        home_goals_scored.append(scored)
                        home_goals_conceded.append(conceded)
                    else:
                        away_goals_scored.append(scored)
                        away_goals_conceded.append(conceded)
            except Exception:
                pass

        team_subset = df[df["team_name"] == team]
        fallback_mean = pd.to_numeric(
            team_subset.get("expected_goals_per_90", pd.Series(dtype=float)),
            errors="coerce"
        ).mean()

        if pd.isna(fallback_mean) or fallback_mean <= 0:
            fallback_mean = 1.35

        fallback_xg = float(fallback_mean) / 2.0

        h_att = np.mean(home_goals_scored) if home_goals_scored else fallback_xg
        h_def = np.mean(home_goals_conceded) if home_goals_conceded else fallback_xg
        a_att = np.mean(away_goals_scored) if away_goals_scored else fallback_xg
        a_def = np.mean(away_goals_conceded) if away_goals_conceded else fallback_xg

        all_gc = home_goals_conceded + away_goals_conceded
        all_matches_count = len(all_gc)

        home_cs_rate = (
            sum(1 for x in home_goals_conceded if float(x) == 0.0)
            / len(home_goals_conceded)
            if home_goals_conceded
            else 0.27
        )
        away_cs_rate = (
            sum(1 for x in away_goals_conceded if float(x) == 0.0)
            / len(away_goals_conceded)
            if away_goals_conceded
            else 0.23
        )
        cs_rate = (
            sum(1 for x in all_gc if float(x) == 0.0) / all_matches_count
            if all_matches_count
            else 0.25
        )

        gc_per_match = (
            float(np.mean(all_gc))
            if all_gc
            else float((h_def + a_def) / 2.0)
        )

        team_venue_stats[norm_t] = {
            "home_att": max(0.4, h_att),
            "home_def": max(0.4, h_def),
            "away_att": max(0.4, a_att),
            "away_def": max(0.4, a_def),
            "matches": all_matches_count,
            "cs_rate": cs_rate,
            "home_cs_rate": home_cs_rate,
            "away_cs_rate": away_cs_rate,
            "gc_per_match": gc_per_match,
            "home_gc_per_match": (
                float(np.mean(home_goals_conceded))
                if home_goals_conceded
                else gc_per_match
            ),
            "away_gc_per_match": (
                float(np.mean(away_goals_conceded))
                if away_goals_conceded
                else gc_per_match
            ),
        }

    # Blend long-term defence with current-season official results. Live team
    # evidence now gains useful authority by GW3-GW5 instead of waiting until
    # roughly eight matches, while immediate calibrated fixture CS remains
    # authoritative for the current Gameweek.
    live_team_defensive_form = load_live_team_defensive_form()
    team_historical_defensive_quality = build_team_historical_defensive_quality(
        team_venue_stats,
        team_defensive_reliability,
        live_team_defensive_form,
    )

    # ==========================================================================
    # [KEYWORD: HEAD_TO_HEAD_LOOKUP]
    # Historical match lookup table construction for head-to-head adjustments.
    # ==========================================================================
    h2h_lookup = {}
    for m in all_matches:
        t1 = normalize_team_name(str(m.get("team_a", "")))
        t2 = normalize_team_name(str(m.get("team_b", "")))
        if t1 and t2:
            t1_score = float(m.get("team_a_goals", 0) or 0)
            t2_score = float(m.get("team_b_goals", 0) or 0)
            h2h_lookup[(t1, t2)] = {"t1_goals": t1_score, "t2_goals": t2_score}
            h2h_lookup[(t2, t1)] = {"t1_goals": t2_score, "t2_goals": t1_score}

    # ==========================================================================
    # [KEYWORD: FIXTURE_MATCHUP_ENGINE]
    # Calculates xG, Clean Sheet probabilities, and expected possession %.
    # ==========================================================================
    gw_start_fixture_lookup = {}
    future_fixture_lookup = {gw: {} for gw in target_gws}

    # League-normalized attacking baseline for the immediate calibrated GW.
    # Using a per-team historical venue fallback here can saturate when the local
    # teams archive is unavailable (many clubs collapse to the same 0.40 floor).
    # The calibrated fixture xG itself is a safer cross-team anchor.
    immediate_fixture_side_xg_mean = 1.45
    if not fixture_df.empty:
        try:
            _gw_fixture_rows = fixture_df[
                pd.to_numeric(
                    fixture_df.get("event", fixture_df.get("gameweek", start_gw)),
                    errors="coerce",
                ).fillna(start_gw).astype(int) == int(start_gw)
            ]
            _side_xg = []
            for _col in ("predicted_home_xg", "predicted_away_xg"):
                if _col in _gw_fixture_rows.columns:
                    _side_xg.extend(
                        pd.to_numeric(_gw_fixture_rows[_col], errors="coerce")
                        .dropna()
                        .astype(float)
                        .tolist()
                    )
            if _side_xg:
                immediate_fixture_side_xg_mean = max(0.90, float(np.mean(_side_xg)))
        except Exception:
            immediate_fixture_side_xg_mean = 1.45

    if not fixture_df.empty and "home_team" in fixture_df.columns and "away_team" in fixture_df.columns:
        for _, f in fixture_df.iterrows():
            event = int(f.get("event", f.get("gameweek", start_gw)))
            h_team = str(f.get("home_team", ""))
            a_team = str(f.get("away_team", ""))
            norm_h = normalize_team_name(h_team)
            norm_a = normalize_team_name(a_team)

            if event == start_gw:
                h_stats = team_venue_stats.get(
                    norm_h,
                    {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0}
                )
                a_stats = team_venue_stats.get(
                    norm_a,
                    {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0}
                )

                base_h_xg = (h_stats["home_att"] + a_stats["away_def"]) / 2.0
                base_a_xg = (a_stats["away_att"] + h_stats["home_def"]) / 2.0

                h2h_data = h2h_lookup.get((norm_h, norm_a))
                if h2h_data:
                    h2h_h_factor = max(
                        0.8,
                        min(
                            1.2,
                            (h2h_data["t1_goals"] + 1.0) / (h2h_data["t2_goals"] + 1.0)
                        )
                    )
                    base_h_xg *= h2h_h_factor
                    base_a_xg /= h2h_h_factor

                h_xg = max(0.2, float(f.get("predicted_home_xg", base_h_xg)))
                a_xg = max(0.2, float(f.get("predicted_away_xg", base_a_xg)))

                h_possession = max(35.0, min(68.0, 50.0 + (h_xg - a_xg) * 8.0))
                a_possession = 100.0 - h_possession

                # FDR SEMANTICS:
                # home_fdr / away_fdr are the difficulty ratings OF those teams.
                # A player's fixture difficulty is therefore the OPPONENT'S FDR.
                #
                # Example:
                # Arsenal (FDR 5) at home vs Coventry (FDR 2):
                #   Arsenal players  -> use Coventry's away_fdr = 2
                #   Coventry players -> use Arsenal's home_fdr = 5
                #
                # The existing direction below is therefore intentional.
                # IMPORTANT:
                # predict_fixtures.py now exports CLEAN-SHEET probabilities from
                # its final market-calibrated Dixon-Coles score matrix. Use those
                # values directly rather than recomputing CS as exp(-opponent_xG).
                #
                # Fallback to the Poisson probability only for backwards
                # compatibility with older fixture files.
                home_cs_raw = f.get("home_cs_prob")
                away_cs_raw = f.get("away_cs_prob")

                try:
                    home_cs_prob = float(home_cs_raw) / 100.0
                except (TypeError, ValueError):
                    home_cs_prob = float(poisson.pmf(0, a_xg))

                try:
                    away_cs_prob = float(away_cs_raw) / 100.0
                except (TypeError, ValueError):
                    away_cs_prob = float(poisson.pmf(0, h_xg))

                home_cs_prob = max(0.0, min(1.0, home_cs_prob))
                away_cs_prob = max(0.0, min(1.0, away_cs_prob))

                # Fixture attack context is normalized to the league-wide
                # calibrated xG environment for this GW. This keeps a weak side's
                # player attacking rates appropriately suppressed in a low-team-xG
                # fixture and avoids the old local-baseline saturation problem.
                home_attack_context = max(
                    0.72,
                    min(1.30, h_xg / max(immediate_fixture_side_xg_mean, 0.90)),
                )
                away_attack_context = max(
                    0.72,
                    min(1.30, a_xg / max(immediate_fixture_side_xg_mean, 0.90)),
                )

                gw_start_fixture_lookup[norm_h] = {
                    "cs_prob": home_cs_prob,
                    "expected_xg": h_xg,
                    "opponent_xg": a_xg,
                    "expected_gc_penalty": f.get("home_expected_gc_penalty"),
                    "attack_context": home_attack_context,
                    "calibrated_fixture": True,
                    "fdr": float(f.get("away_fdr", 3.0)),
                    "is_home": True,
                    "expected_possession": h_possession,
                    "opp_dc_conceded_mult": max(
                        0.85,
                        min(1.20, 1.0 + (float(f.get("away_fdr", 3.0)) - 3.0) * 0.05)
                    )
                }

                gw_start_fixture_lookup[norm_a] = {
                    "cs_prob": away_cs_prob,
                    "expected_xg": a_xg,
                    "opponent_xg": h_xg,
                    "expected_gc_penalty": f.get("away_expected_gc_penalty"),
                    "attack_context": away_attack_context,
                    "calibrated_fixture": True,
                    "fdr": float(f.get("home_fdr", 3.0)),
                    "is_home": False,
                    "expected_possession": a_possession,
                    "opp_dc_conceded_mult": max(
                        0.85,
                        min(1.20, 1.0 + (float(f.get("home_fdr", 3.0)) - 3.0) * 0.05)
                    )
                }

            if event in target_gws:
                # Same semantics for future GWs:
                # home player's difficulty = away team's FDR;
                # away player's difficulty = home team's FDR.
                opp_fdr_h = float(f.get("away_fdr", f.get("team_a_difficulty", 3.0)))
                opp_fdr_a = float(f.get("home_fdr", f.get("team_h_difficulty", 3.0)))

                future_fixture_lookup[event][norm_h] = {
                    "fdr": opp_fdr_h,
                    "team_fdr": opp_fdr_a,
                    "is_home": True,
                    "expected_possession": max(
                        35.0,
                        min(65.0, 50.0 + (3.0 - opp_fdr_h) * 5.0)
                    ),
                    "opp_dc_conceded_mult": max(
                        0.85,
                        min(1.20, 1.0 + (opp_fdr_h - 3.0) * 0.05)
                    )
                }

                future_fixture_lookup[event][norm_a] = {
                    "fdr": opp_fdr_a,
                    "team_fdr": opp_fdr_h,
                    "is_home": False,
                    "expected_possession": max(
                        35.0,
                        min(65.0, 50.0 + (3.0 - opp_fdr_a) * 5.0)
                    ),
                    "opp_dc_conceded_mult": max(
                        0.85,
                        min(1.20, 1.0 + (opp_fdr_a - 3.0) * 0.05)
                    )
                }

    # ==========================================================================
    # [KEYWORD: PEDIGREE_COMPOSITE_SCORE]
    # Blends current form metrics and historical baseline into player pedigree.
    # ==========================================================================
    max_total_pts = max(float(pd.to_numeric(df["total_points"], errors="coerce").fillna(0).max()), 1.0)
    max_ict = max(float(pd.to_numeric(df["ict_index"], errors="coerce").fillna(0).max()), 1.0)
    max_xgi = max(
        float(pd.to_numeric(df["expected_goal_involvements"], errors="coerce").fillna(0).max()),
        1.0
    )

    historical_scores = (
        df["history_past"].apply(compute_historical_pedigree)
        if "history_past" in df.columns
        else pd.Series(0.0, index=df.index)
    )

    df["pedigree_score"] = (
        0.35 * (pd.to_numeric(df["total_points"], errors="coerce").fillna(0) / max_total_pts)
        + 0.30 * historical_scores
        + 0.25 * (pd.to_numeric(df["ict_index"], errors="coerce").fillna(0) / max_ict)
        + 0.10
        * (
            pd.to_numeric(df["expected_goal_involvements"], errors="coerce").fillna(0)
            / max_xgi
        )
    )

    # ==========================================================================
    # [KEYWORD: HORIZON_PLAYER_PROJECTIONS]
    # Main function applied row-by-row to predict xP, xG, xA, and xDC.
    # ==========================================================================

    # Position-relative early-season performance context used only by the small
    # bounded realization-confidence layer below. Restrict the cohort to players
    # with at least 270 current-season minutes so fringe/non-playing players do
    # not make ordinary starters look artificially elite.
    _performance_points_pct_by_index = {}
    _performance_form_pct_by_index = {}
    try:
        _perf_minutes = pd.to_numeric(df.get("minutes"), errors="coerce").fillna(0.0)
        _perf_points = pd.to_numeric(df.get("total_points"), errors="coerce").fillna(0.0)
        _perf_form = pd.to_numeric(df.get("form"), errors="coerce").fillna(0.0)
        _perf_pos = df.get("position").astype(str).str.upper()
        _perf_mask = _perf_minutes >= 270.0
        _perf_frame = pd.DataFrame({
            "position": _perf_pos[_perf_mask],
            "points": _perf_points[_perf_mask],
            "form": _perf_form[_perf_mask],
        })
        _performance_points_pct_by_index = (
            _perf_frame.groupby("position")["points"].rank(pct=True, method="average").to_dict()
        )
        _performance_form_pct_by_index = (
            _perf_frame.groupby("position")["form"].rank(pct=True, method="average").to_dict()
        )
    except Exception:
        _performance_points_pct_by_index = {}
        _performance_form_pct_by_index = {}

    def calculate_horizon_metrics(row):
        pos = str(row.get("position", "MID")).upper()
        _xp_calibration_factor, xg_calibration_factor, xa_calibration_factor = (
            player_calibration_factors(player_model_calibration, pos)
        )
        team_name = str(row.get("team_name", ""))
        norm_team = normalize_team_name(team_name)
        _forecast_residual_identity = (
            f"{clean_player_name(row.get('web_name', ''))}|{clean_string(team_name)}"
        )
        _forecast_residual_profile = player_forecast_residual_profiles.get(
            _forecast_residual_identity, {}
        )
        _forecast_residual_base_adjustment = float(
            _forecast_residual_profile.get("xp_adjustment", 0.0) or 0.0
        )
        defensive_reliability = float(
            team_defensive_reliability.get(norm_team, 0.65)
        )
        historical_defensive_prior = team_historical_defensive_quality.get(
            norm_team,
            {
                "quality_index": 0.35,
                "cs_rate": 0.25,
                "home_cs_rate": 0.27,
                "away_cs_rate": 0.23,
                "gc_per_match": 1.45,
                "home_gc_per_match": 1.35,
                "away_gc_per_match": 1.55,
                "reliability": defensive_reliability,
                "matches": 0,
            },
        )

        row_minutes = float(row.get("minutes", 0.0) or 0.0)
        row_total_points = float(row.get("total_points", 0.0) or 0.0)
        row_starts = float(row.get("starts", 0.0) or 0.0)

        live_history = row.get("current_season_history", [])
        history_profile = build_live_history_profile(live_history)

        # ------------------------------------------------------------------
        # [KEYWORD: ISOLATED_ABSENCE_ROLE_FLOOR]
        #
        # A single 0-minute Gameweek after an established run of starts should
        # not collapse the player's underlying role/minutes estimate. The zero
        # still remains in the normal live profile (so we do NOT erase evidence),
        # but we remember a conservative role floor from the preceding starts.
        #
        # This is intentionally generic and bounded:
        #   - latest completed GW must be a 0-minute non-start;
        #   - at least the previous three GWs must all be starts of >=65 mins;
        #   - a second consecutive zero disables the safeguard;
        #   - long-term unavailable/suspended players do not receive the floor;
        #   - the floor is only 90% of the prior-start average, capped at 84 mins.
        #
        # Near-term availability is still applied separately, so a player who
        # is 75% for the immediate GW remains discounted for that GW.
        # ------------------------------------------------------------------
        isolated_absence_minutes_floor = 0.0
        established_rotation_cameo_minutes_floor = 0.0
        if isinstance(live_history, list) and len(live_history) >= 4:
            _role_rows = []
            for _m in live_history:
                if not isinstance(_m, dict):
                    continue
                try:
                    _rnd = int(_m.get("round", 0) or 0)
                    _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                    _starts = max(0, int(_m.get("starts", 0) or 0))
                except (TypeError, ValueError):
                    continue
                if _rnd > 0:
                    _role_rows.append((_rnd, _mins, _starts))

            _role_rows.sort(key=lambda x: x[0])
            if len(_role_rows) >= 4:
                _last = _role_rows[-1]
                _prior = _role_rows[-4:-1]
                _latest_is_zero = (_last[1] <= 0.0 and _last[2] <= 0)
                _previous_was_zero = (
                    len(_role_rows) >= 2
                    and _role_rows[-2][1] <= 0.0
                    and _role_rows[-2][2] <= 0
                )
                _prior_strong_starts = all(
                    (_mins >= 65.0 and _starts > 0)
                    for _, _mins, _starts in _prior
                )
                _status = str(row.get("status", "a") or "a").lower()

                if (
                    _latest_is_zero
                    and _prior_strong_starts
                    and not _previous_was_zero
                    and _status not in {"i", "s", "u"}
                ):
                    _prior_avg_minutes = sum(
                        _mins for _, _mins, _ in _prior
                    ) / float(len(_prior))
                    isolated_absence_minutes_floor = min(
                        84.0, 0.90 * _prior_avg_minutes
                    )

                # ----------------------------------------------------------
                # [KEYWORD: ESTABLISHED_STARTER_ROTATION_CAMEO_FLOOR]
                #
                # One benching followed by a short cameo should not erase an
                # established starting role. This is the cameo-equivalent of
                # the isolated-absence safeguard above. It is deliberately
                # conservative and generic:
                #   - latest GW is a NON-start cameo of <=30 minutes;
                #   - the previous three GWs were all starts of >=65 minutes;
                #   - player remains available;
                #   - preserve only 88% of the preceding-start average, capped
                #     at 82 minutes.
                # A second weak/non-starting week naturally removes the floor.
                _latest_is_short_cameo = (
                    _last[1] > 0.0
                    and _last[1] <= 30.0
                    and _last[2] <= 0
                )
                if (
                    _latest_is_short_cameo
                    and _prior_strong_starts
                    and _status not in {"i", "s", "u"}
                ):
                    _prior_avg_minutes = sum(
                        _mins for _, _mins, _ in _prior
                    ) / float(len(_prior))
                    established_rotation_cameo_minutes_floor = min(
                        82.0, 0.88 * _prior_avg_minutes
                    )

        # ------------------------------------------------------------------
        # [KEYWORD: ZERO_MINUTE_ROLE_OPPORTUNITY_RECOVERY]
        #
        # A zero-minute player may have NO element-summary history row at all.
        # Previously that meant "no live evidence", so a strong historical/
        # preseason starter prior could survive almost untouched into GW2.
        #
        # `current_season_team_games` is supplied from the official fixtures API
        # by fetch_fpl_data.py. If the team has completed more league matches
        # than this player's history contains, the missing opportunities are
        # treated as genuine 0-minute / 0-start role evidence.
        # ------------------------------------------------------------------
        try:
            official_team_games = int(
                row.get("current_season_team_games", 0) or 0
            )
        except (TypeError, ValueError):
            official_team_games = 0

        # Backward-compatible fallback if generate_predictions.py is run once
        # before the refreshed fetch file. For GW2 this means 1 prior GW.
        if official_team_games <= 0 and start_gw > 1:
            official_team_games = max(0, int(start_gw) - 1)

        observed_opportunities = int(
            history_profile.get("opportunities", 0) or 0
        )

        if official_team_games > observed_opportunities:
            try:
                live_total_minutes = max(
                    0.0,
                    float(row.get("minutes", 0.0) or 0.0),
                )
            except (TypeError, ValueError):
                live_total_minutes = 0.0

            try:
                live_total_starts = max(
                    0.0,
                    float(row.get("starts", 0.0) or 0.0),
                )
            except (TypeError, ValueError):
                live_total_starts = 0.0

            live_appearances = int(
                history_profile.get("appearances", 0) or 0
            )

            history_profile["opportunities"] = official_team_games
            history_profile["starts"] = int(live_total_starts)
            history_profile["start_rate"] = min(
                1.0,
                live_total_starts / max(1, official_team_games),
            )
            history_profile["appearance_rate"] = min(
                1.0,
                live_appearances / max(1, official_team_games),
            )

            # Include the missing zero-minute fixtures in the role average.
            # Cumulative bootstrap minutes are authoritative here.
            history_profile["recent_minutes"] = min(
                90.0,
                live_total_minutes / max(1, official_team_games),
            )

        # Near-term availability applies only to the immediate upcoming GW.
        current_availability_mult, availability_label, availability_chance = (
            get_player_availability(row)
        )

        # Latest team-selection evidence reconstructed from the completed-GW
        # element-summary rows for the player's current club and FPL position.
        role_key = (norm_team, pos)
        latest_role_observation = latest_role_observation_by_index.get(
            row.name,
            {"round": 0, "started": False, "minutes": 0.0},
        )
        latest_role_round = int(latest_role_observation.get("round", 0) or 0)
        latest_role_started = bool(latest_role_observation.get("started", False))
        latest_role_minutes = max(
            0.0,
            min(90.0, float(latest_role_observation.get("minutes", 0.0) or 0.0)),
        )
        latest_team_role_round = int(
            team_position_latest_round.get(role_key, 0) or 0
        )
        latest_role_is_current_team_sample = (
            latest_role_round > 0
            and latest_role_round == latest_team_role_round
        )
        latest_position_starters = int(
            team_position_latest_starters.get(role_key, 0) or 0
        )
        latest_regular_absences = int(
            team_position_latest_regular_absences.get(role_key, 0) or 0
        )
        positional_opportunity_pressure = float(
            role_opportunity_pressure.get(role_key, 0.0) or 0.0
        )

        past_player_data = row.get("_past_entry")
        if not isinstance(past_player_data, dict):
            past_player_data = {}

        preseason_player_data = row.get("_preseason_entry")
        if not isinstance(preseason_player_data, dict):
            preseason_player_data = {}

        # ----------------------------------------------------------------------
        # [KEYWORD: CURRENT_SEASON_ISOLATION]
        #
        # fpl_features.json contains the previous-season baseline before GW1.
        # Therefore those 25/26 minutes MUST NOT be interpreted as 26/27 live
        # minutes in GW1. From GW2 onward the refreshed FPL file can supply
        # current-season minutes/rates.
        # ----------------------------------------------------------------------
        if start_gw <= 1:
            minutes_26_27 = 0.0
            starts_26_27 = 0.0
            has_current_data = False
        else:
            minutes_26_27 = row_minutes
            starts_26_27 = row_starts

            # `has_current_data` remains PLAYED-MINUTES evidence for attacking
            # rates. Role evidence is handled separately through
            # history_profile["opportunities"], which also includes 0-minute GWs.
            has_current_data = minutes_26_27 > 0

        # ----------------------------------------------------------------------
        # [KEYWORD: HISTORICAL_25_26_SOURCE]
        # ----------------------------------------------------------------------
        history_25_26 = get_history_25_26_entry(row)

        past_xg_value = past_player_data.get("past_expected_goals_per_90")
        past_xa_value = past_player_data.get("past_expected_assists_per_90")

        if past_xg_value is None or pd.isna(past_xg_value):
            past_xg_value = row.get("past_expected_goals_per_90")

        if past_xa_value is None or pd.isna(past_xa_value):
            past_xa_value = row.get("past_expected_assists_per_90")

        if (past_xg_value is None or pd.isna(past_xg_value)) and history_25_26:
            past_xg_value = derive_history_rate(history_25_26, "expected_goals")

        if (past_xa_value is None or pd.isna(past_xa_value)) and history_25_26:
            past_xa_value = derive_history_rate(history_25_26, "expected_assists")

        # Historical minutes/starts/points are used both for identifying a
        # genuine 25/26 Premier League record and for projecting start likelihood.
        #
        # The archive contains placeholder rows for some new signings, so merely
        # finding a dictionary entry is NOT enough to say the player played 25/26.
        past_minutes = float(
            past_player_data.get(
                "minutes",
                history_25_26.get("minutes", row_minutes) if history_25_26 else row_minutes
            )
            or 0.0
        )

        past_starts = float(
            past_player_data.get(
                "starts",
                history_25_26.get("starts", row_starts) if history_25_26 else row_starts
            )
            or 0.0
        )

        past_total_points = float(
            past_player_data.get(
                "total_points",
                history_25_26.get("total_points", row_total_points) if history_25_26 else row_total_points
            )
            or 0.0
        )

        # A true 25/26 record requires actual league activity.
        # This keeps returning fringe players separate from genuine new signings
        # whose archive row is only a zero-filled placeholder.
        has_past_data = (
            past_minutes > 0
            or past_starts > 0
            or past_total_points > 0
        )

        if past_xg_value is None or pd.isna(past_xg_value):
            past_xg_90 = 0.0
        else:
            past_xg_90 = max(0.0, float(past_xg_value))

        if past_xa_value is None or pd.isna(past_xa_value):
            past_xa_90 = 0.0
        else:
            past_xa_90 = max(0.0, float(past_xa_value))

        # Tiny historical samples can create absurd per-90 values. Regress only
        # those small samples; established players with >= 900 minutes are unchanged.
        if has_past_data:
            past_xg_90 = shrink_historical_attacking_rate(
                past_xg_90,
                pos,
                "xg",
                past_minutes,
            )
            past_xa_90 = shrink_historical_attacking_rate(
                past_xa_90,
                pos,
                "xa",
                past_minutes,
            )

        # ----------------------------------------------------------------------
        # [KEYWORD: PRESEASON_SOURCE]
        # Converts actual preseason goals/assists/minutes into conservative
        # per-90 attacking proxies.
        # ----------------------------------------------------------------------
        (
            preseason_xg_90,
            preseason_xa_90,
            preseason_minutes,
            has_preseason_data,
        ) = derive_preseason_rates(
            preseason_player_data,
            pos,
            past_xg_90,
            past_xa_90,
            has_past_data,
        )

        # ----------------------------------------------------------------------
        # No data in any stream -> keep the existing zero-output behavior.
        # ----------------------------------------------------------------------
        if not has_past_data and not has_preseason_data and not has_current_data:
            zero_map = {f"GW{gw}": 0.0 for gw in target_gws}
            return pd.Series(
                [
                    0.0,
                    zero_map,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,  # current_dc_per_90
                    zero_map.copy(),
                    round(defensive_reliability, 3),
                    3.0,
                    {f"GW{gw}": 3.0 for gw in target_gws},
                    0.35,
                    25.0,
                    1.45,
                ]
            )

        # ----------------------------------------------------------------------
        # [KEYWORD: CURRENT_26_27_RATES]
        # These are only considered live-season rates once GW1 has finished.
        # ----------------------------------------------------------------------
        current_xg_90 = max(
            0.0,
            float(row.get("expected_goals_per_90", 0.0) or 0.0)
        )
        current_xa_90 = max(
            0.0,
            float(row.get("expected_assists_per_90", 0.0) or 0.0)
        )

        defender_recent_xg_authority=1.0
        defender_recent_xa_authority=1.0
        recent_xg_rate=history_profile['recent_xg90']
        recent_xa_rate=history_profile['recent_xa90']
        if pos=="DEF" and has_current_data:
            recent_xg_rate,defender_recent_xg_authority=robust_recent_attack_rate(
                live_history,'expected_goals',current_xg_90,history_profile['recent_xg90'],start_gw)
            recent_xa_rate,defender_recent_xa_authority=robust_recent_attack_rate(
                live_history,'expected_assists',current_xa_90,history_profile['recent_xa90'],start_gw)

        # Recent xG/xA adds recency without allowing early-season noise to take
        # over. Even with a full recent sample it is at most 35% of the LIVE rate.
        if has_current_data and history_profile["matches"] > 0:
            recent_rate_weight = min(
                0.35,
                0.35
                * min(1.0, history_profile["matches"] / 5.0)
                * min(1.0, history_profile["minutes"] / 360.0),
            )
            current_xg_90 = (
                current_xg_90 * (1.0 - recent_rate_weight)
                + recent_xg_rate * recent_rate_weight
            )
            current_xa_90 = (
                current_xa_90 * (1.0 - recent_rate_weight)
                + recent_xa_rate * recent_rate_weight
            )

        # ----------------------------------------------------------------------
        # [KEYWORD: OUTFIELD_ATTACKING_SINGLE_MATCH_CONCENTRATION_GUARD]
        #
        # Keep the faster live-season learning curve, but prevent one exceptional
        # xG/xA match from dominating an otherwise small current-season sample.
        # This is deliberately a concentration guard, not a blanket slowdown:
        #   - it activates only after 3+ played matches;
        #   - one match must own >60% of the season xG/xA signal;
        #   - the maximum pull is 35% toward the leave-that-match-out rate;
        #   - if the signal is spread across matches (a genuine role change),
        #     nothing is changed.
        #
        # One poor/zero-xG match cannot dominate the season total in the same way,
        # so downside noise continues to be handled by the normal multi-match
        # season rate + historical/preseason blending rather than being forgiven.
        # ----------------------------------------------------------------------
        if pos in {"FWD", "MID"} and has_current_data and history_profile["matches"] >= 3:
            _played_attack_rows = []
            for _m in live_history if isinstance(live_history, list) else []:
                if not isinstance(_m, dict):
                    continue
                try:
                    _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _mins = 0.0
                if _mins <= 0.0:
                    continue
                try:
                    _xg = max(0.0, float(_m.get("expected_goals", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _xg = 0.0
                try:
                    _xa = max(0.0, float(_m.get("expected_assists", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _xa = 0.0
                _played_attack_rows.append((_mins, _xg, _xa))

            def _robust_single_match_rate(current_rate, metric_index, min_total_signal):
                if len(_played_attack_rows) < 3:
                    return max(0.0, float(current_rate or 0.0))

                _total_minutes = sum(r[0] for r in _played_attack_rows)
                _total_signal = sum(r[metric_index] for r in _played_attack_rows)
                if _total_minutes <= 0.0 or _total_signal < min_total_signal:
                    return max(0.0, float(current_rate or 0.0))

                _peak_row = max(_played_attack_rows, key=lambda r: r[metric_index])
                _peak_signal = _peak_row[metric_index]
                _concentration = _peak_signal / max(_total_signal, 1e-9)

                # Below 60% concentration, the live evidence is sufficiently
                # distributed across matches and should keep full authority.
                if _concentration <= 0.60:
                    return max(0.0, float(current_rate or 0.0))

                _loo_minutes = max(0.0, _total_minutes - _peak_row[0])
                _loo_signal = max(0.0, _total_signal - _peak_signal)
                if _loo_minutes <= 0.0:
                    return max(0.0, float(current_rate or 0.0))

                _loo_rate = (_loo_signal / _loo_minutes) * 90.0
                _current_rate = max(0.0, float(current_rate or 0.0))

                # The guard only protects against an isolated positive spike; it
                # never boosts a weak current rate or hides sustained poor process.
                if _loo_rate >= _current_rate:
                    return _current_rate

                _excess = min(1.0, max(0.0, (_concentration - 0.60) / 0.40))
                _shrink_share = 0.35 * _excess
                return (
                    _current_rate * (1.0 - _shrink_share)
                    + _loo_rate * _shrink_share
                )

            current_xg_90 = _robust_single_match_rate(
                current_xg_90,
                1,
                0.35,
            )
            current_xa_90 = _robust_single_match_rate(
                current_xa_90,
                2,
                0.25,
            )

            # ------------------------------------------------------------------
            # [KEYWORD: OUTFIELD_ATTACKING_TWO_MATCH_CONCENTRATION_GUARD]
            #
            # A five-match sample can still look established when most of the
            # attacking signal came from only TWO unusual matches.  The existing
            # single-match guard cannot detect that pattern.  This second guard
            # is intentionally conservative and generic:
            #   - requires 4+ played matches;
            #   - activates only when the top two matches own >70% of xG/xA;
            #   - never increases a weak attacking rate;
            #   - repeated attacking returns across separate matches soften the
            #     shrink because they are evidence that the role is real;
            #   - maximum additional pull is 22%, and smaller samples get less.
            #
            # No player/team/fixture names are hardcoded.
            # ------------------------------------------------------------------
            if len(_played_attack_rows) >= 4:
                _return_games_for_guard = 0
                for _m in live_history if isinstance(live_history, list) else []:
                    if not isinstance(_m, dict):
                        continue
                    try:
                        _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        _mins = 0.0
                    if _mins <= 0.0:
                        continue
                    try:
                        _g = max(0.0, float(_m.get("goals_scored", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        _g = 0.0
                    try:
                        _a = max(0.0, float(_m.get("assists", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        _a = 0.0
                    if (_g + _a) > 0.0:
                        _return_games_for_guard += 1

                def _robust_two_match_rate(current_rate, metric_index, min_total_signal):
                    _current_rate = max(0.0, float(current_rate or 0.0))
                    _total_minutes = sum(r[0] for r in _played_attack_rows)
                    _total_signal = sum(r[metric_index] for r in _played_attack_rows)
                    if _total_minutes <= 0.0 or _total_signal < min_total_signal:
                        return _current_rate

                    _ranked = sorted(
                        _played_attack_rows,
                        key=lambda r: r[metric_index],
                        reverse=True,
                    )
                    _top_two = _ranked[:2]
                    _top_two_signal = sum(r[metric_index] for r in _top_two)
                    _top_two_share = _top_two_signal / max(_total_signal, 1e-9)
                    if _top_two_share <= 0.70:
                        return _current_rate

                    _loo_minutes = max(0.0, _total_minutes - sum(r[0] for r in _top_two))
                    _loo_signal = max(0.0, _total_signal - _top_two_signal)
                    if _loo_minutes <= 0.0:
                        return _current_rate

                    _loo_rate = (_loo_signal / _loo_minutes) * 90.0
                    if _loo_rate >= _current_rate:
                        return _current_rate

                    _games = len(_played_attack_rows)
                    _sample_authority = max(0.0, min(1.0, (_games - 3.0) / 2.0))
                    _excess = max(0.0, min(1.0, (_top_two_share - 0.70) / 0.30))

                    # Three separate attacking-return matches provide strong
                    # confirmation that an apparently concentrated process is
                    # nevertheless producing repeatedly.  They soften, but never
                    # fully cancel, the concentration adjustment.
                    _return_support = min(1.0, _return_games_for_guard / 3.0)
                    _shrink_share = (
                        0.22
                        * _excess
                        * _sample_authority
                        * (1.0 - 0.75 * _return_support)
                    )
                    _shrink_share = max(0.0, min(0.22, _shrink_share))
                    return (
                        _current_rate * (1.0 - _shrink_share)
                        + _loo_rate * _shrink_share
                    )

                current_xg_90 = _robust_two_match_rate(current_xg_90, 1, 0.70)
                current_xa_90 = _robust_two_match_rate(current_xa_90, 2, 0.45)

        # ----------------------------------------------------------------------
        # [KEYWORD: DEFENDER_ATTACKING_ROLE_PERSISTENCE]
        #
        # For defenders, a single huge attacking Gameweek must not define the
        # live xG/xA rate for several future weeks. At the same time, repeated
        # actual attacking returns across different matches are evidence that an
        # advanced/full-back-like role may be persistent even when raw xG/xA is
        # modest. This layer therefore does two things generically:
        #
        #   1) shrinks highly concentrated current-season xG/xA toward the
        #      recency-weighted rate;
        #   2) leaves finishing/creation evidence to its separate bounded layer,
        #      rather than adding realized returns directly to expected chances.
        #
        # It is deliberately DEF-only and bounded. No player/team names or
        # tactical labels are hardcoded. The historical/preseason/live blend
        # below remains the main attacking-rate model.
        # ----------------------------------------------------------------------
        if pos == "DEF" and has_current_data and history_profile["matches"] >= 3:
            played_rows = []
            for _m in live_history if isinstance(live_history, list) else []:
                if not isinstance(_m, dict):
                    continue
                try:
                    _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _mins = 0.0
                if _mins <= 0.0:
                    continue
                try:
                    _xg = max(0.0, float(_m.get("expected_goals", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _xg = 0.0
                try:
                    _xa = max(0.0, float(_m.get("expected_assists", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _xa = 0.0
                try:
                    _g = max(0.0, float(_m.get("goals_scored", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _g = 0.0
                try:
                    _a = max(0.0, float(_m.get("assists", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _a = 0.0
                played_rows.append((_mins, _xg, _xa, _g, _a))

            if played_rows:
                _games = len(played_rows)
                _total_xg = sum(r[1] for r in played_rows)
                _total_xa = sum(r[2] for r in played_rows)
                _max_xg = max((r[1] for r in played_rows), default=0.0)
                _max_xa = max((r[2] for r in played_rows), default=0.0)

                _xg_concentration = (_max_xg / _total_xg) if _total_xg > 1e-9 else 0.0
                _xa_concentration = (_max_xa / _total_xa) if _total_xa > 1e-9 else 0.0

                # ----------------------------------------------------------
                # [KEYWORD: DEFENDER_MICRO_CAMEO_ATTACK_SPIKE_GUARD]
                #
                # A huge xG/xA event in a 1-15 minute substitute cameo is real
                # event evidence, but it is weak evidence of a persistent
                # attacking ROLE.  Downweight only that row when estimating the
                # live role rate; the event itself remains in the raw history.
                # This prevents, for example, one five-minute set-piece chance
                # from projecting as a regular defender's attacking baseline.
                # Full/meaningful appearances are untouched.
                def _micro_cameo_adjusted_rate(metric_index, raw_rate):
                    _raw_rate = max(0.0, float(raw_rate or 0.0))
                    _total_minutes = sum(r[0] for r in played_rows)
                    if _total_minutes <= 0.0:
                        return _raw_rate

                    _raw_signal = sum(r[metric_index] for r in played_rows)
                    if _raw_signal <= 0.0:
                        return _raw_rate

                    _adjusted_signal = 0.0
                    _changed = False
                    for _r in played_rows:
                        _mins = _r[0]
                        _sig = _r[metric_index]
                        if _mins <= 15.0 and _sig > 0.0:
                            # Minimum 35% evidence weight; ramps to full weight
                            # by 15 minutes. This is intentionally conservative.
                            _w = max(0.35, min(1.0, _mins / 15.0))
                            _adjusted_signal += _sig * _w
                            _changed = True
                        else:
                            _adjusted_signal += _sig

                    if not _changed:
                        return _raw_rate

                    _adjusted_rate = (_adjusted_signal / _total_minutes) * 90.0
                    return min(_raw_rate, _adjusted_rate)

                current_xg_90 = _micro_cameo_adjusted_rate(1, current_xg_90)
                current_xa_90 = _micro_cameo_adjusted_rate(2, current_xa_90)

                # Returns in distinct matches are more useful role evidence than
                # multiple returns piled into one isolated Gameweek.
                _return_games = sum(1 for r in played_rows if (r[3] + r[4]) > 0.0)
                _return_game_rate = _return_games / max(float(_games), 1.0)

                # The role signal grows over the first five appearances. Four
                # starts therefore matter, but do not receive full authority.
                _persistence_authority = min(1.0, _games / 5.0)

                def _shrink_concentrated_rate(season_rate, recent_rate, concentration):
                    season_rate = max(0.0, float(season_rate or 0.0))
                    recent_rate = max(0.0, float(recent_rate or 0.0))
                    concentration = max(0.0, min(1.0, float(concentration or 0.0)))

                    # Early-season defender xG/xA is especially vulnerable to
                    # one set-piece chance dominating the sample. Start shrinking
                    # once a single match owns more than half of the season signal.
                    # At 100% concentration, four/five appearances can pull as much
                    # as 75% of that inflated season rate toward the recency profile.
                    #
                    # Repeated attacking returns only soften this shrink slightly:
                    # they are positive role evidence, but they should not allow one
                    # isolated xG/xA spike to remain authoritative by itself.
                    concentration_excess = max(0.0, (concentration - 0.50) / 0.50)
                    repeated_return_support = min(1.0, _return_game_rate / 0.60)
                    shrink_share = (
                        0.75
                        * concentration_excess
                        * _persistence_authority
                        * (1.0 - 0.30 * repeated_return_support)
                    )
                    shrink_share = max(0.0, min(0.75, shrink_share))

                    # Only shrink toward a LOWER recent rate. A recent surge is
                    # allowed to stand; this layer is specifically protection
                    # against one old spike projecting indefinitely.
                    if recent_rate >= season_rate:
                        return season_rate
                    return season_rate * (1.0 - shrink_share) + recent_rate * shrink_share

                current_xg_90 = _shrink_concentrated_rate(
                    current_xg_90,
                    recent_xg_rate,
                    _xg_concentration,
                )
                current_xa_90 = _shrink_concentrated_rate(
                    current_xa_90,
                    recent_xa_rate,
                    _xa_concentration,
                )

                # [KEYWORD: DEFENDER_RETURN_DOUBLE_COUNT_GUARD] Actual goals
                # must not invent additional expected chances. Repeated returns
                # already enter the bounded finishing/creation layer below.

        # ----------------------------------------------------------------------
        # [KEYWORD: REALIZED_ATTACKING_RETURNS]
        #
        # Realised goals/assists are deliberately NOT folded directly into the
        # live xG/xA stream here. The live stream should remain a chance-quality
        # estimate. A separate, sample-bounded realization layer is applied after
        # the historical/preseason/live rate blend so repeated over/under-
        # performance can matter without being diluted away by the prior.
        # ----------------------------------------------------------------------

        # ----------------------------------------------------------------------
        # [KEYWORD: DYNAMIC_RATE_BLENDING]
        # ----------------------------------------------------------------------
        blended_xg_90 = blend_rate_metric(
            past_xg_90,
            preseason_xg_90,
            current_xg_90,
            minutes_26_27,
            preseason_minutes,
            has_past=has_past_data,
            has_preseason=has_preseason_data,
            has_current=has_current_data,
        )

        blended_xa_90 = blend_rate_metric(
            past_xa_90,
            preseason_xa_90,
            current_xa_90,
            minutes_26_27,
            preseason_minutes,
            has_past=has_past_data,
            has_preseason=has_preseason_data,
            has_current=has_current_data,
        )

        # Tactical modifiers remain supported if these fields are later added.
        if preseason_player_data.get("preseason_out_of_position", False):
            blended_xg_90 *= 1.20

        if preseason_player_data.get("preseason_penalty_taker", False):
            blended_xg_90 += 0.08

        # ----------------------------------------------------------------------
        # [KEYWORD: MINUTE_CONFIDENCE]
        #
        # Starting history is now a major part of projected xP.
        #
        # Returning 25/26 players:
        #   - frequent starters retain strong availability confidence;
        #   - fringe/non-starting players stay heavily discounted;
        #   - pre-season can improve their outlook, but cannot suddenly make a
        #     0-start player look nailed.
        #
        # Genuine new signings:
        #   - no actual 25/26 PL record;
        #   - pre-season minutes are therefore the main starting-role evidence.
        #
        # GW2+:
        #   - live 26/27 starts/minutes progressively take over from the prior.
        # ----------------------------------------------------------------------
        preseason_minutes_confidence = (
            min(1.0, preseason_minutes / 360.0)
            if has_preseason_data
            else 0.0
        )

        if has_past_data:
            past_start_confidence = min(1.0, past_starts / 30.0)
            past_minutes_confidence = min(1.0, past_minutes / 2700.0)

            # Starts are deliberately weighted much more heavily than raw minutes.
            historical_role_confidence = (
                0.75 * past_start_confidence
                + 0.25 * past_minutes_confidence
            )

            if has_preseason_data:
                # Pre-season can indicate a role change, but the allowed lift is
                # tied to how much the player actually started last season.
                if past_starts >= 20:
                    preseason_role_floor = 0.75 + (0.15 * preseason_minutes_confidence)
                elif past_starts >= 10:
                    preseason_role_floor = 0.40 + (0.20 * preseason_minutes_confidence)
                elif past_starts >= 5:
                    preseason_role_floor = 0.25 + (0.20 * preseason_minutes_confidence)
                else:
                    # Returning fringe player: pre-season alone cannot make him
                    # project like a regular starter.
                    preseason_role_floor = 0.08 + (0.22 * preseason_minutes_confidence)

                prior_role_confidence = max(
                    historical_role_confidence,
                    preseason_role_floor,
                )
            else:
                prior_role_confidence = historical_role_confidence

        elif has_preseason_data:
            # Genuine new signing / new PL player. There is no 25/26 PL role to
            # penalise, so sustained pre-season minutes are meaningful evidence.
            prior_role_confidence = (
                0.50
                + (0.40 * preseason_minutes_confidence)
            )

        else:
            prior_role_confidence = 0.0

        prior_role_confidence = max(
            0.0,
            min(1.0, prior_role_confidence)
        )

        if start_gw <= 1:
            # GW1 has no completed current-season role evidence yet.
            min_confidence = prior_role_confidence

        else:
            # ------------------------------------------------------------------
            # [KEYWORD: FAST_LIVE_ROLE_LEARNING]
            #
            # Role evidence must adapt much faster than xG/xA ability estimates.
            #
            # Previous versions scaled starts over 30 and minutes over 2700, which
            # meant a full GW1 start barely moved a GW2 role projection.
            #
            # We now use actual completed opportunities:
            #   - start rate;
            #   - appearance rate;
            #   - recent minutes per fixture.
            #
            # The prior is still retained. One match cannot completely redefine a
            # player, but it is allowed to move the estimate meaningfully.
            # ------------------------------------------------------------------
            role_opportunities = int(history_profile.get("opportunities", 0) or 0)

            if role_opportunities > 0:
                live_start_rate = max(
                    0.0,
                    min(1.0, float(history_profile.get("start_rate", 0.0) or 0.0))
                )
                live_appearance_rate = max(
                    0.0,
                    min(1.0, float(history_profile.get("appearance_rate", 0.0) or 0.0))
                )
                live_minutes_share = max(
                    0.0,
                    min(
                        1.0,
                        float(history_profile.get("recent_minutes", 0.0) or 0.0) / 90.0
                    )
                )

                # Starts are the strongest role evidence. Appearance and minutes
                # distinguish substitutes from true non-selections.
                live_role_confidence = (
                    0.65 * live_start_rate
                    + 0.15 * live_appearance_rate
                    + 0.20 * live_minutes_share
                )

                # ----------------------------------------------------------
                # ASYMMETRIC EARLY-SEASON ROLE LEARNING
                # ----------------------------------------------------------
                # A real start is much stronger evidence about NEXT-WEEK role
                # than a historical/preseason prior. Conversely, a genuine
                # non-appearance should also pull the prior down quickly.
                #
                # Generic evidence rules:
                #   strong start (>= ~65 mins) -> live role gets >= 65% authority
                #   shorter start              -> >= 52%
                #   cameo                       -> >= 40%
                #   genuine non-appearance      -> >= 55% negative authority
                #
                # As more GWs accumulate, the normal opportunity-based weight
                # progressively takes over and is still capped at 85%.
                base_live_role_weight = min(
                    0.85,
                    0.25 + 0.15 * max(0, role_opportunities - 1)
                )

                if (
                    live_start_rate >= 0.80
                    and live_minutes_share >= (65.0 / 90.0)
                ):
                    evidence_role_weight = 0.65
                elif live_start_rate >= 0.80:
                    evidence_role_weight = 0.52
                elif live_appearance_rate > 0.0:
                    evidence_role_weight = 0.40
                else:
                    evidence_role_weight = 0.55

                live_role_weight = min(
                    0.85,
                    max(base_live_role_weight, evidence_role_weight),
                )

                min_confidence = (
                    prior_role_confidence * (1.0 - live_role_weight)
                    + live_role_confidence * live_role_weight
                )

            else:
                # No completed opportunity available: retain the established prior.
                min_confidence = prior_role_confidence

        min_confidence = max(0.0, min(1.0, min_confidence))

        # Generic replacement opportunity: no player-specific replacement mapping.
        absence_count = unavailable_regulars.get((norm_team, pos), 0)
        if current_availability_mult > 0.0 and absence_count > 0:
            current_role_evidence = min(1.0, starts_26_27 / 3.0) if start_gw > 1 else 0.0
            historical_deputy_evidence = min(1.0, past_starts / 8.0)
            replacement_evidence = max(
                preseason_minutes_confidence,
                current_role_evidence,
                historical_deputy_evidence,
            )
            if replacement_evidence >= 0.20:
                opportunity_floor = min(
                    0.85,
                    0.35 + (0.35 * replacement_evidence) + (0.10 * min(2, absence_count)),
                )
                min_confidence = max(min_confidence, opportunity_floor)

        min_confidence = max(0.0, min(1.0, min_confidence))

        # ------------------------------------------------------------------
        # [KEYWORD: LATEST_TEAM_SELECTION_ROLE_BOOST]
        # A start in the latest completed team fixture is direct evidence of the
        # manager's current selection. It gets extra authority when a regular in
        # the same broad position group is absent/flagged. This is generic: no
        # player-specific replacement mapping is hard-coded.
        # ------------------------------------------------------------------
        team_selection_role_floor = 0.0

        # A single isolated start should not make a player look nailed after
        # several completed league fixtures.  The normal live-role model above
        # already knows about every completed opportunity (including cameos and
        # zero-minute non-appearances); this extra latest-selection boost is only
        # warranted when the latest start has some evidence of durability.
        #
        # Keep the fast-learning behaviour in GW1/GW2, and also allow a genuine
        # replacement opportunity (injury/suspension/selection vacancy) to earn
        # the boost.  Otherwise, from the third completed opportunity onward,
        # require either repeated starts or at least a 50% season start rate.
        role_opportunities = int(history_profile.get("opportunities", 0) or 0)
        live_start_rate_for_selection = max(
            0.0,
            min(1.0, float(history_profile.get("start_rate", 0.0) or 0.0)),
        )
        latest_start_has_durability = (
            role_opportunities <= 2
            or starts_26_27 >= 2.0
            or live_start_rate_for_selection >= 0.50
            or latest_regular_absences > 0
            or positional_opportunity_pressure > 0.0
        )

        if (
            start_gw > 1
            and latest_role_is_current_team_sample
            and latest_role_started
            and current_availability_mult > 0.0
            and latest_start_has_durability
        ):
            latest_minute_share = latest_role_minutes / 90.0
            team_selection_role_floor = (
                0.58
                + 0.20 * latest_minute_share
                + 0.05 * min(1.0, positional_opportunity_pressure)
                + 0.03 * min(1, latest_regular_absences)
            )
            # Repeated current-season starts make the latest start more durable.
            if starts_26_27 >= 2.0:
                team_selection_role_floor += 0.04
            if starts_26_27 >= 3.0:
                team_selection_role_floor += 0.03

            team_selection_role_floor = max(
                0.0, min(0.88, team_selection_role_floor)
            )
            min_confidence = max(min_confidence, team_selection_role_floor)

        min_confidence = max(0.0, min(1.0, min_confidence))

        # ----------------------------------------------------------------------
        # [KEYWORD: FAST_EXPECTED_MINUTES_LEARNING]
        #
        # Expected minutes learns from completed fixture opportunities, including
        # zero-minute non-appearances. This is separate from attacking-rate
        # learning, which still requires actual playing minutes.
        # ----------------------------------------------------------------------
        prior_expected_minutes = 90.0 * min_confidence
        expected_minutes = prior_expected_minutes

        role_opportunities = int(history_profile.get("opportunities", 0) or 0)

        if start_gw > 1 and role_opportunities > 0:
            # --------------------------------------------------------------
            # ROLE-AWARE EXPECTED MINUTES
            # --------------------------------------------------------------
            # The previous 25% first-GW reliability was too conservative:
            # somebody who actually started and played 65-90 minutes could
            # still be projected like a fringe player the following week.
            #
            # Use the same asymmetric evidence principle as role confidence.
            base_minutes_reliability = min(
                0.75,
                0.25 + 0.125 * max(0, role_opportunities - 1)
            )

            live_start_rate = max(
                0.0,
                min(
                    1.0,
                    float(history_profile.get("start_rate", 0.0) or 0.0),
                ),
            )
            live_appearance_rate = max(
                0.0,
                min(
                    1.0,
                    float(history_profile.get("appearance_rate", 0.0) or 0.0),
                ),
            )
            observed_recent_minutes = max(
                0.0,
                min(
                    90.0,
                    float(history_profile.get("recent_minutes", 0.0) or 0.0),
                ),
            )

            if (
                live_start_rate >= 0.80
                and observed_recent_minutes >= 65.0
            ):
                evidence_minutes_reliability = 0.65
            elif live_start_rate >= 0.80:
                evidence_minutes_reliability = 0.52
            elif live_appearance_rate > 0.0:
                evidence_minutes_reliability = 0.40
            else:
                # A completed fixture with zero appearance is meaningful
                # negative role evidence too.
                evidence_minutes_reliability = 0.55

            minutes_reliability = min(
                0.80,
                max(
                    base_minutes_reliability,
                    evidence_minutes_reliability,
                ),
            )

            expected_minutes = (
                prior_expected_minutes * (1.0 - minutes_reliability)
                + observed_recent_minutes * minutes_reliability
            )

            expected_minutes = max(0.0, min(90.0, expected_minutes))

            # One isolated absence after an established run is partial evidence,
            # not proof that the player suddenly lost his role. Preserve a
            # conservative role floor while keeping the actual zero in history.
            if isolated_absence_minutes_floor > 0.0:
                expected_minutes = max(
                    expected_minutes, isolated_absence_minutes_floor
                )

            if established_rotation_cameo_minutes_floor > 0.0:
                expected_minutes = max(
                    expected_minutes, established_rotation_cameo_minutes_floor
                )

            # The same availability confidence feeds xP/xG/xA scaling.
            min_confidence = max(
                0.0,
                min(1.0, expected_minutes / 90.0)
            )

        # The latest actual start should also create a sensible minutes floor.
        # This prevents a newly selected replacement from remaining projected at
        # fringe-player minutes simply because his historical prior belongs to a
        # previous club/role. The floor is bounded and disappears immediately if
        # the latest evidence changes.
        latest_selection_minutes_floor = 0.0
        if team_selection_role_floor > 0.0:
            latest_selection_minutes_floor = (
                58.0
                + 20.0 * (latest_role_minutes / 90.0)
                + 4.0 * min(1.0, positional_opportunity_pressure)
                + 3.0 * min(1, latest_regular_absences)
            )
            if starts_26_27 >= 2.0:
                latest_selection_minutes_floor += 3.0
            latest_selection_minutes_floor = max(
                0.0, min(86.0, latest_selection_minutes_floor)
            )
            expected_minutes = max(
                expected_minutes, latest_selection_minutes_floor
            )
            min_confidence = max(
                0.0, min(1.0, expected_minutes / 90.0)
            )

        # ------------------------------------------------------------------
        # [KEYWORD: MULTI_GW_ROLE_STABILITY_CAP]
        #
        # Early-season role confidence must grow in stages. Two recent starts
        # are evidence of an emerging role, not proof of a nailed 85-90 minute
        # role. Likewise three starts from six opportunities should remain a
        # little below established-starter territory.
        #
        # Generic progression after 4+ completed opportunities:
        #   <2 starts  -> fringe / uncertain role, existing strong cap;
        #    2 starts  -> emerging role, cap around 66-72 minutes;
        #    3 starts  -> semi-established role, cap around 74-78 minutes when
        #                 the season start rate is <=50%;
        #   4+ starts  -> normal live-role model decides.
        #
        # Genuine replacement windows can relax the cap slightly, but cannot
        # make a 2-in-6 player look fully nailed. No player names are hardcoded.
        # ------------------------------------------------------------------
        if role_opportunities >= 4:
            stable_start_rate = max(
                0.0,
                min(
                    1.0,
                    float(history_profile.get("start_rate", 0.0) or 0.0),
                ),
            )

            has_real_replacement_window = (
                latest_regular_absences > 0
                or positional_opportunity_pressure >= 0.50
            )

            role_stability_cap = None

            if starts_26_27 < 2.0:
                role_stability_cap = 48.0 + (36.0 * stable_start_rate)
                if has_real_replacement_window:
                    role_stability_cap += 3.0
                role_stability_cap = max(45.0, min(63.0, role_stability_cap))

            elif starts_26_27 < 3.0:
                # Two starts: credible emerging role, but not yet nailed.
                role_stability_cap = 64.0 + (16.0 * stable_start_rate)
                if latest_role_started:
                    role_stability_cap += 2.0
                if has_real_replacement_window:
                    role_stability_cap += 2.0
                role_stability_cap = max(64.0, min(72.0, role_stability_cap))

            elif (
                starts_26_27 < 4.0
                and role_opportunities >= 6
                and stable_start_rate <= 0.50
            ):
                # Three starts from six+ opportunities: regular contender, but
                # still short of established-starter confidence.
                role_stability_cap = 72.0 + (10.0 * stable_start_rate)
                if latest_role_started:
                    role_stability_cap += 2.0
                if has_real_replacement_window:
                    role_stability_cap += 1.0
                role_stability_cap = max(72.0, min(78.0, role_stability_cap))

            # An established-starter cameo floor is stronger evidence than the
            # generic emerging-role cap, because it requires three consecutive
            # strong starts immediately before the one rotation cameo.
            if role_stability_cap is not None:
                if established_rotation_cameo_minutes_floor > 0.0:
                    role_stability_cap = max(
                        role_stability_cap,
                        established_rotation_cameo_minutes_floor,
                    )
                expected_minutes = min(expected_minutes, role_stability_cap)
                min_confidence = max(
                    0.0, min(1.0, expected_minutes / 90.0)
                )

        # ROLE/APPARANCE COHERENCE (rolling opportunities, not lifetime starts).
        # A recent sequence of starts establishes a new role, even after early
        # non-appearances. A single recent start does not erase past rotation.
        role_start_probability = None
        role_appearance_probability = None
        if role_opportunities >= 4 and current_availability_mult > 0.0:
            _role_rows = [h for h in (live_history or []) if isinstance(h, dict)]
            _role_rows.sort(key=lambda h: int(h.get("round", 0) or 0))
            _role_rows = [h for h in _role_rows if 0 < int(h.get("round", 0) or 0) < start_gw]
            _last_five = _role_rows[-5:]
            if _last_five:
                _n = len(_last_five)
                _start_flags = [int(float(h.get("starts", 0) or 0) > 0) for h in _last_five]
                _appearance_flags = [int(float(h.get("minutes", 0) or 0) > 0) for h in _last_five]
                _run_starts = 0
                for _flag in reversed(_start_flags):
                    if not _flag:
                        break
                    _run_starts += 1
                # Prior = two opportunities, based on complete-season evidence.
                # A current run of >=3 starts gives recent evidence more authority.
                _season_prior = max(0.08, min(0.90, float(history_profile.get("start_rate", 0) or 0)))
                _recent_p = (sum(_start_flags) + 2.0 * _season_prior) / (_n + 2.0)
                if _run_starts >= 3:
                    _run_p = (_run_starts + 1.0) / (_run_starts + 1.5)
                    _recent_p = 0.30 * _recent_p + 0.70 * _run_p
                role_start_probability = max(0.03, min(0.97, _recent_p))
                _appear_prior = max(_season_prior, float(history_profile.get("appearance_rate", 0) or 0))
                role_appearance_probability = max(role_start_probability, min(0.995,
                    (sum(_appearance_flags) + 2.0 * _appear_prior) / (_n + 2.0)))
                _start_mins = [float(h.get("minutes", 0) or 0) for h in _last_five if float(h.get("starts", 0) or 0) > 0]
                if not _start_mins:
                    _start_mins = [float(h.get("minutes", 0) or 0) for h in _role_rows[-8:] if float(h.get("starts", 0) or 0) > 0]
                _conditional_mins = (sum(_start_mins) / len(_start_mins)) if _start_mins else 70.0
                _conditional_mins = max(20.0, min(88.0, _conditional_mins))
                _coherent_minutes = (role_start_probability * _conditional_mins
                    + (role_appearance_probability - role_start_probability) * 19.0)
                # For newly established regulars replace old-season caps rather
                # than allowing an old pre-role zero to dominate; other players
                # retain the conservative cap against optimistic prior minutes.
                if _run_starts >= 3:
                    expected_minutes = max(0.0, min(90.0, _coherent_minutes))
                else:
                    expected_minutes = min(expected_minutes, _coherent_minutes + 3.0)
                min_confidence = max(0.0, min(1.0, expected_minutes / 90.0))

        minutes_distribution = minutes_probabilities(
            live_history, expected_minutes, start_gw,
            play_probability=role_appearance_probability,
            start_probability=role_start_probability)

        base_xg_90 = blended_xg_90 * min_confidence
        base_xa_90 = blended_xa_90 * min_confidence

        # [KEYWORD: DEFENDER_XG_CONCENTRATION_ROBUSTNESS]
        # A defender's apparent attacking rate can be dominated by one isolated
        # high-xG game.  A concentrated seven-match total is less persuasive as
        # repeatable attacking opportunity than the same xG spread over matches.
        # This is a small, sample-shrunk adjustment to GOAL RATE only.  The
        # existing finishing-realization calibration, CS and DefCon stay intact.
        # No team, player name or fixture is special-cased.
        defender_xg_concentration_factor = 1.0
        defender_xg_largest_share = 0.0
        if pos == "DEF":
            _def_xg_rows = [
                max(0.0, float(h.get("expected_goals", 0.0) or 0.0))
                for h in (live_history or [])
                if isinstance(h, dict) and float(h.get("minutes", 0.0) or 0.0) >= 45.0
            ]
            _def_xg_sum = sum(_def_xg_rows)
            if len(_def_xg_rows) >= 5 and _def_xg_sum >= 0.50:
                defender_xg_largest_share = max(_def_xg_rows) / _def_xg_sum
                # At <=55% concentration there is no correction.  At >=85%,
                # downweight goal expectation by at most 25%.  Minimum five
                # real appearances protects small-sample and cameo players.
                _concentration = max(0.0, min(1.0,
                    (defender_xg_largest_share - 0.55) / 0.30
                ))
                _sample_weight = min(1.0, len(_def_xg_rows) / 7.0)
                defender_xg_concentration_factor = (
                    1.0 - 0.25 * _concentration * _sample_weight
                )
                base_xg_90 *= defender_xg_concentration_factor

        # [KEYWORD: ATTACK_OPPORTUNITY_CONCENTRATION_V1]
        # A large single-match xG/xA spike is weaker evidence of repeatable
        # attacking opportunity than comparable production over several starts.
        # Apply only to the ATTACK rates, before player-component construction.
        # This is sample-shrunk, deliberately bounded, and fixture-independent:
        # Dynamic FDR is already applied elsewhere and must not be counted twice.
        attacking_opportunity_concentration_factor = 1.0
        if pos in {"MID", "FWD"}:
            _attacking_rows = [
                h for h in (live_history or [])
                if isinstance(h, dict) and float(h.get("minutes", 0) or 0) >= 45
            ][-8:]
            if len(_attacking_rows) >= 4:
                _xg_series = [max(0.0, float(h.get("expected_goals", 0) or 0)) for h in _attacking_rows]
                _xa_series = [max(0.0, float(h.get("expected_assists", 0) or 0)) for h in _attacking_rows]
                _chances = [g + a for g, a in zip(_xg_series, _xa_series)]
                _total_chances = sum(_chances)
                if _total_chances >= 0.60:
                    _largest_share = max(_chances) / _total_chances
                    # No penalty below 55% concentration; maximum 14% when
                    # >=85% of attacking chances arose in one fixture.
                    _concentration = max(0.0, min(1.0, (_largest_share - 0.55) / 0.30))
                    _sample_shrinkage = min(1.0, (len(_attacking_rows) - 3) / 5.0)
                    attacking_opportunity_concentration_factor = (
                        1.0 - 0.14 * _concentration * _sample_shrinkage
                    )
                    base_xg_90 *= attacking_opportunity_concentration_factor
                    base_xa_90 *= attacking_opportunity_concentration_factor

        # ----------------------------------------------------------------------
        # [KEYWORD: CURRENT_SEASON_REALIZATION_LAYER]
        #
        # xG/xA remain the primary predictive signals, but once a player has
        # accumulated real current-season minutes we also ask whether those
        # chances are consistently being converted into actual goals/assists.
        #
        # This is generic and sample-shrunk:
        #   0-90 mins    -> effectively neutral
        #   180 mins     -> max +/-4% on finishing
        #   360 mins     -> max +/-6%
        #   540 mins     -> max +/-8%
        #   900+ mins    -> max +/-10%
        #
        # Creation realization is capped more tightly because assists depend on
        # teammate finishing. The modifiers affect attacking rates only; they do
        # not touch appearance points, clean sheets, DC, saves or availability.
        # ----------------------------------------------------------------------
        finishing_realization_multiplier = 1.0
        creation_realization_multiplier = 1.0
        finishing_realization_signal = 0.0
        creation_realization_signal = 0.0
        realization_max_effect = 0.0

        if has_current_data and minutes_26_27 >= 90.0 and pos in {"FWD", "MID", "DEF"}:
            season_goals = max(0.0, float(row.get("goals_scored", 0.0) or 0.0))
            season_assists = max(0.0, float(row.get("assists", 0.0) or 0.0))
            season_xg = max(0.0, float(row.get("expected_goals", 0.0) or 0.0))
            season_xa = max(0.0, float(row.get("expected_assists", 0.0) or 0.0))

            # Residual against expected output, scaled so tiny xG/xA samples do
            # not create extreme ratios. A full miss of a meaningful xG sample
            # tends toward -1; sustained overperformance tends toward +1.
            # Continuous evidence weighting: actual goals/assists should never be
            # completely ignored just because xG/xA sits a little below an arbitrary
            # threshold. Tiny samples still receive heavy shrinkage, while stronger
            # chance volume earns full authority.
            if season_xg > 0.0 or season_goals > 0.0:
                raw_finishing_signal = max(
                    -1.0,
                    min(1.0, (season_goals - season_xg) / max(1.0, season_xg)),
                )
                finishing_evidence = min(
                    1.0,
                    (0.75 * min(1.0, season_xg / 0.35))
                    + (0.25 * min(1.0, season_goals)),
                )
                finishing_realization_signal = raw_finishing_signal * finishing_evidence

            if season_xa > 0.0 or season_assists > 0.0:
                raw_creation_signal = max(
                    -1.0,
                    min(1.0, (season_assists - season_xa) / max(0.75, season_xa)),
                )
                creation_evidence = min(
                    1.0,
                    (0.75 * min(1.0, season_xa / 0.20))
                    + (0.25 * min(1.0, season_assists)),
                )
                creation_realization_signal = raw_creation_signal * creation_evidence

            # Allow sustained real-world finishing/creation to earn more authority
            # as the current-season sample becomes meaningful, while remaining
            # bounded enough that one isolated haul cannot redefine a player.
            # Approximate finishing cap by minutes:
            #   180 -> 4%, 360 -> 7%, 540 -> 11%, 900 -> 15%, 1800+ -> 18%.
            # Creation remains 60% of this cap because assists depend on teammate
            # conversion as well as the player's own chance creation.
            if minutes_26_27 <= 180.0:
                realization_max_effect = 0.04 * (minutes_26_27 / 180.0)
            elif minutes_26_27 <= 360.0:
                realization_max_effect = 0.04 + (0.04 * ((minutes_26_27 - 180.0) / 180.0))
            elif minutes_26_27 <= 540.0:
                realization_max_effect = 0.08 + (0.04 * ((minutes_26_27 - 360.0) / 180.0))
            elif minutes_26_27 <= 900.0:
                realization_max_effect = 0.12 + (0.03 * ((minutes_26_27 - 540.0) / 360.0))
            elif minutes_26_27 <= 1800.0:
                realization_max_effect = 0.15 + (0.03 * ((minutes_26_27 - 900.0) / 900.0))
            else:
                realization_max_effect = 0.18

            # Multi-match consistency controls how much of the bounded
            # realization allowance is actually trusted.  Repeated returns (for
            # positive residuals) or repeated misses from meaningful chances (for
            # negative residuals) are stronger evidence than the same season total
            # concentrated in one Gameweek.  This changes confidence in the
            # realization signal; it never replaces xG/xA with actual points.
            _played_realization_rows = []
            for _m in live_history if isinstance(live_history, list) else []:
                if not isinstance(_m, dict):
                    continue
                try:
                    _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                except (TypeError, ValueError):
                    _mins = 0.0
                if _mins <= 0.0:
                    continue
                def _rv(_key):
                    try:
                        return max(0.0, float(_m.get(_key, 0.0) or 0.0))
                    except (TypeError, ValueError):
                        return 0.0
                _played_realization_rows.append((
                    _rv("expected_goals"),
                    _rv("expected_assists"),
                    _rv("goals_scored"),
                    _rv("assists"),
                ))

            def _realization_consistency_factor(signal, expected_idx, actual_idx, meaningful_threshold):
                """
                Confidence in a season-level realization residual should depend on
                *how* the evidence was accumulated, not only on the aggregate total.

                Three generic signals are combined:
                  1) breadth of actual returns / repeated misses across matches;
                  2) breadth of meaningful underlying involvement across matches;
                  3) concentration of the underlying xG/xA sample (one-match spike
                     gets less authority than the same total spread across GWs).

                At five played matches the factor is intentionally bounded:
                  positive residuals: ~0.90x .. 1.55x
                  negative residuals: ~0.95x .. 1.55x
                Smaller samples are shrunk back toward 1.00.
                """
                if not _played_realization_rows:
                    return 1.0

                _games = len(_played_realization_rows)
                _sample_authority = min(1.0, _games / 5.0)

                _expected_values = [max(0.0, float(r[expected_idx] or 0.0)) for r in _played_realization_rows]
                _expected_total = sum(_expected_values)
                _meaningful_games = sum(1 for v in _expected_values if v >= meaningful_threshold)
                _process_breadth = min(1.0, _meaningful_games / 3.0)

                if _expected_total > 0.0:
                    _max_share = max(_expected_values) / _expected_total
                    # 30% or less in the largest match is very well distributed;
                    # 75%+ is effectively a one-match sample. Interpolate between.
                    _concentration_quality = max(
                        0.0,
                        min(1.0, (0.75 - _max_share) / 0.45),
                    )
                else:
                    _concentration_quality = 0.0

                if signal >= 0.0:
                    # Repeated returns are confirmation that positive realization is
                    # not simply one lucky haul. Three separate return matches earns
                    # full breadth credit; process breadth and low concentration are
                    # required for the strongest confidence.
                    _support_games = sum(
                        1 for r in _played_realization_rows if r[actual_idx] > 0.0
                    )
                    _return_breadth = min(1.0, _support_games / 3.0)
                    _consistency_score = (
                        (0.45 * _return_breadth)
                        + (0.30 * _process_breadth)
                        + (0.25 * _concentration_quality)
                    )
                    _full_sample_factor = 0.90 + (0.65 * _consistency_score)
                else:
                    # For negative residuals, only repeated failures from meaningful
                    # chances count as evidence. This avoids punishing a player merely
                    # for having quiet matches with near-zero xG/xA.
                    _miss_games = sum(
                        1
                        for r in _played_realization_rows
                        if r[expected_idx] >= meaningful_threshold and r[actual_idx] <= 0.0
                    )
                    _miss_breadth = min(1.0, _miss_games / 3.0)
                    _consistency_score = (
                        (0.50 * _miss_breadth)
                        + (0.30 * _process_breadth)
                        + (0.20 * _concentration_quality)
                    )
                    _full_sample_factor = 0.95 + (0.60 * _consistency_score)

                return 1.0 + ((_full_sample_factor - 1.0) * _sample_authority)

            finishing_consistency_factor = _realization_consistency_factor(
                finishing_realization_signal, 0, 2, 0.15
            )
            creation_consistency_factor = _realization_consistency_factor(
                creation_realization_signal, 1, 3, 0.10
            )

            finishing_realization_multiplier = 1.0 + (
                finishing_realization_signal
                * realization_max_effect
                * finishing_consistency_factor
            )
            creation_realization_multiplier = 1.0 + (
                creation_realization_signal
                * realization_max_effect
                * 0.60
                * creation_consistency_factor
            )

            base_xg_90 *= finishing_realization_multiplier
            base_xa_90 *= creation_realization_multiplier

            # ------------------------------------------------------------------
            # [KEYWORD: EARLY_SEASON_FPL_PERFORMANCE_CONFIDENCE]
            #
            # Underlying xG/xA remains primary.  However, when the sample is still
            # small, sustained FPL output across several separate matches is useful
            # confirmation (or contradiction) of that attacking projection.
            # Use total points, official form and return breadth only as a SMALL,
            # bounded confidence layer on MID/FWD attacking rates.  This prevents
            # one lucky haul from taking over while allowing repeated real-world
            # performance to matter when projections are close.
            #
            # Maximum effect at five+ played matches: +/-5%.
            # No names, teams, prices or fixtures are hardcoded.
            # ------------------------------------------------------------------
            if pos in {"MID", "FWD"} and len(_played_realization_rows) >= 4:
                _fpl_rows = []
                for _m in live_history if isinstance(live_history, list) else []:
                    if not isinstance(_m, dict):
                        continue
                    try:
                        _mins = max(0.0, float(_m.get("minutes", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        _mins = 0.0
                    if _mins <= 0.0:
                        continue

                    def _fplv(_key):
                        try:
                            return max(0.0, float(_m.get(_key, 0.0) or 0.0))
                        except (TypeError, ValueError):
                            return 0.0

                    _fpl_rows.append((
                        _fplv("total_points"),
                        _fplv("goals_scored"),
                        _fplv("assists"),
                    ))

                if len(_fpl_rows) >= 4:
                    _games = len(_fpl_rows)
                    _points_total = sum(r[0] for r in _fpl_rows)
                    _ppm = _points_total / max(float(_games), 1.0)
                    _return_games = sum(1 for r in _fpl_rows if (r[1] + r[2]) > 0.0)
                    _return_rate = _return_games / max(float(_games), 1.0)

                    try:
                        _official_form = max(0.0, float(row.get("form", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        _official_form = 0.0

                    # Position-relative total-points/form evidence.  A player
                    # around the 65th percentile is treated as neutral; only clearly
                    # strong/weak realized performance moves confidence materially.
                    # This lets the highest-scoring consistent players earn more
                    # trust without directly turning points into future xP.
                    _points_pct = float(_performance_points_pct_by_index.get(row.name, 0.65) or 0.65)
                    _form_pct = float(_performance_form_pct_by_index.get(row.name, 0.65) or 0.65)
                    _points_signal = max(-1.0, min(1.0, (_points_pct - 0.65) / 0.35))
                    _form_signal = max(-1.0, min(1.0, (_form_pct - 0.65) / 0.35))

                    # Repeated attacking returns are stronger evidence than one haul.
                    _return_signal = max(
                        -1.0,
                        min(1.0, (_return_rate - 0.40) / 0.40),
                    )
                    _blank_games = sum(1 for r in _fpl_rows if r[0] <= 3.0)
                    _blank_rate = _blank_games / max(float(_games), 1.0)
                    _blank_signal = max(
                        -1.0,
                        min(1.0, (0.40 - _blank_rate) / 0.40),
                    )

                    _performance_score = (
                        (0.35 * _points_signal)
                        + (0.25 * _form_signal)
                        + (0.25 * _return_signal)
                        + (0.15 * _blank_signal)
                    )
                    _sample_authority = min(1.0, _games / 5.0)
                    _max_effect = 0.05 * _sample_authority
                    _performance_multiplier = 1.0 + (
                        _performance_score * _max_effect
                    )
                    _performance_multiplier = max(0.95, min(1.05, _performance_multiplier))

                    base_xg_90 *= _performance_multiplier
                    base_xa_90 *= _performance_multiplier

        # ----------------------------------------------------------------------
        # [KEYWORD: RAW_DC_METRICS]
        # Restored from the last stable xDC/DC-per-90 implementation.
        #
        # Small samples are regressed toward a sensible baseline before being
        # displayed or passed into tactical xDC. This prevents 1 defensive
        # action in 1 minute from becoming 90 DC/90.
        # ----------------------------------------------------------------------
        defcon_total = float(
            row.get('defensive_contribution', row.get('defcon', 0.0)) or 0.0
        )
        official_dc_per90_value = row.get('defensive_contribution_per_90')
        try:
            official_dc_per90_value = (
                float(official_dc_per90_value)
                if official_dc_per90_value is not None
                else None
            )
        except (TypeError, ValueError):
            official_dc_per90_value = None
        total_cbi = float(row.get('clearances_blocks_interceptions', 0.0) or 0.0)
        total_tackles = float(row.get('tackles', 0.0) or 0.0)
        total_recoveries = float(row.get('recoveries', 0.0) or 0.0)
        total_saves = float(row.get('saves', 0.0) or 0.0)

        # Use the historical feature sample exactly as the stable DC model did.
        dc_minutes = row_minutes
        dc_starts = row_starts

        if pos == 'GKP':
            raw_dc_per_90 = 0.0

            if dc_starts < 28:
                raw_saves_per_90 = (
                    ((total_saves / dc_minutes) * 90.0)
                    if dc_minutes > 0
                    else 0.0
                )

                credibility = min(1.0, dc_starts / 15.0)

                raw_saves_per_90 = (
                    raw_saves_per_90 * credibility
                    + 3.0 * (1.0 - credibility)
                )
            else:
                raw_saves_per_90 = (
                    (total_saves / dc_starts)
                    if dc_starts > 0
                    else 0.0
                )

        elif pos in ['MID', 'FWD']:
            raw_saves_per_90 = 0.0

            if dc_starts < 28:
                derived_dc = (
                    total_tackles
                    + total_cbi
                    + total_recoveries
                )

                raw_dc_per_90 = (
                    ((derived_dc / dc_minutes) * 90.0)
                    if dc_minutes > 0
                    else 0.0
                )

                credibility = min(1.0, dc_starts / 15.0)

                raw_dc_per_90 = (
                    raw_dc_per_90 * credibility
                    + 3.5 * (1.0 - credibility)
                )
            else:
                raw_dc_per_90 = (
                    (total_cbi / dc_starts)
                    + (total_tackles / dc_starts)
                    + (total_recoveries / dc_starts)
                    if dc_starts > 0
                    else 0.0
                )

        else:  # DEF
            raw_saves_per_90 = 0.0

            if dc_starts < 28:
                raw_dc_per_90 = (
                    ((defcon_total / dc_minutes) * 90.0)
                    if dc_minutes > 0
                    else 0.0
                )

                credibility = min(1.0, dc_starts / 15.0)

                raw_dc_per_90 = (
                    raw_dc_per_90 * credibility
                    + 3.5 * (1.0 - credibility)
                )
            else:
                raw_dc_per_90 = (
                    (total_cbi / dc_starts)
                    + (total_tackles / dc_starts)
                    if dc_starts > 0
                    else 0.0
                )

        # ----------------------------------------------------------------------
        # [KEYWORD: PLAYER_DC_SOURCE_CONFIDENCE]
        #
        # Determine whether preseason supplied real DefCon evidence. We do not
        # alter the restored raw DC/90 calculation here; this only measures how
        # trustworthy the xDC contribution should be inside final xP.
        # ----------------------------------------------------------------------
        preseason_dc_value = preseason_player_data.get(
            "defcon_per_90"
        )

        has_preseason_dc = (
            has_preseason_data
            and preseason_dc_value is not None
            and not pd.isna(preseason_dc_value)
        )

        dc_data_confidence = get_dc_data_confidence(
            has_past_data=has_past_data,
            past_minutes=past_minutes,
            past_starts=past_starts,
            has_preseason_dc=has_preseason_dc,
            preseason_minutes=preseason_minutes,
        )

        # ----------------------------------------------------------------------
        # [KEYWORD: XDC_BASELINE_REGRESSION]
        # Restored stable tactical xDC baseline logic.
        # ----------------------------------------------------------------------
        if start_gw <= 1 and (has_past_data or has_preseason_data):
            start_penalty = 1.0
        else:
            start_penalty = min(
                1.0,
                0.50 + (starts_26_27 / 32.0) * 0.50
            )

        role_baseline = (
            8.0
            if pos == 'DEF'
            else (
                6.0
                if pos in ['MID', 'FWD']
                else 0.0
            )
        )

        # ------------------------------------------------------------------
        # STEP 8 — LIVE DEFCON LEARNING
        #
        # Old behavior used current starts / 28 as credibility in GW2+.
        # With one start, even a real 20-DC performance received only 3.6%
        # authority, then `start_penalty` reduced it again. That is why a
        # displayed DEFCON around 20 could become xDC around 4.
        #
        # New behavior:
        #   1) build a historical/preseason baseline;
        #   2) build official current-season DC/90 from FPL components;
        #   3) let live DC learn moderately fast;
        #   4) expected minutes handle appearance risk separately.
        #
        # One full appearance gets 35% live authority; five appearances reach
        # 85%. This is faster than xG/xA because defensive actions stabilize
        # more quickly and are directly observed counts.
        # ------------------------------------------------------------------

        # Historical DC prior.
        if has_past_data:
            historical_dc_credibility = min(
                1.0,
                max(past_starts / 20.0, past_minutes / 1800.0),
            )
        else:
            historical_dc_credibility = 0.0

        prior_xdc_per90 = (
            raw_dc_per_90 * historical_dc_credibility
            + role_baseline * (1.0 - historical_dc_credibility)
        )

        # ------------------------------------------------------------------
        # STEP 8.3 — ROLE-FIRST DEFCON MODEL
        #
        # The live 26/27 DC rate is useful evidence, but raw per-90 rates from
        # partial appearances must NEVER become the prediction by themselves.
        #
        # We therefore separate:
        #   A) conditional defensive-action rate when on the pitch;
        #   B) expected minutes / starting role;
        #   C) fixture context.
        #
        # The live rate is Bayesian-shrunk into the historical positional prior
        # using equivalent prior minutes. Then the NEXT-MATCH expected minutes
        # scale the result. This is much closer to the FPL question:
        #
        #       "How many defensive contributions is this player expected
        #        to record in the next fixture?"
        #
        # rather than:
        #
        #       "What would his tiny sample look like if stretched to 90?"
        # ------------------------------------------------------------------

        # Official FPL DefCon is primary for all outfield positions.
        # Older cached rows remain compatible because ``defcon`` already
        # contains the legacy reconstructed value.
        if pos in {"DEF", "MID", "FWD"}:
            current_dc_total = defcon_total
        else:
            current_dc_total = 0.0

        # Pure observed current-season DC/90 for UI only.
        # Hide the rate until at least 60 minutes have been played; below this,
        # the number is mathematically valid but not decision-useful for FPL.
        CURRENT_DC_PER90_MIN_MINUTES = 60.0

        if minutes_26_27 >= CURRENT_DC_PER90_MIN_MINUTES:
            if official_dc_per90_value is not None:
                current_dc_per_90 = official_dc_per90_value
            else:
                current_dc_per_90 = (
                    (current_dc_total / minutes_26_27) * 90.0
                    if minutes_26_27 > 0
                    else 0.0
                )
        else:
            current_dc_per_90 = None

        # ------------------------------------------------------------------
        # Historical / preseason DC prior.
        # ------------------------------------------------------------------
        if has_past_data:
            historical_dc_credibility = min(
                1.0,
                max(past_starts / 20.0, past_minutes / 1800.0),
            )
        else:
            historical_dc_credibility = 0.0

        prior_xdc_per90 = (
            raw_dc_per_90 * historical_dc_credibility
            + role_baseline * (1.0 - historical_dc_credibility)
        )

        # ------------------------------------------------------------------
        # Bayesian live-rate update.
        #
        # 180 prior minutes = roughly two full-match equivalents of prior
        # evidence. A 90-minute GW1 performance can move the rate meaningfully,
        # but a 20-40 minute cameo cannot dominate it.
        # ------------------------------------------------------------------
        DC_PRIOR_EQUIVALENT_MINUTES = 180.0

        if start_gw > 1 and minutes_26_27 > 0 and current_dc_total > 0:
            live_dc_rate_per90 = (
                current_dc_total / minutes_26_27
            ) * 90.0

            bayesian_dc_per90 = (
                (
                    prior_xdc_per90 * DC_PRIOR_EQUIVALENT_MINUTES
                    + live_dc_rate_per90 * minutes_26_27
                )
                / (
                    DC_PRIOR_EQUIVALENT_MINUTES
                    + minutes_26_27
                )
            )

            # Recent match-level defensive actions are only a small refinement
            # once at least two match-equivalents of live minutes exist.
            recent_dc_per90 = float(
                history_profile.get("recent_defcon90", 0.0) or 0.0
            )
            if recent_dc_per90 <= 0.0:
                if pos in {"MID", "FWD"}:
                    recent_dc_per90 = (
                        history_profile.get("recent_cbi90", 0.0)
                        + history_profile.get("recent_tackles90", 0.0)
                        + history_profile.get("recent_recoveries90", 0.0)
                    )
                elif pos == "DEF":
                    recent_dc_per90 = (
                        history_profile.get("recent_cbi90", 0.0)
                        + history_profile.get("recent_tackles90", 0.0)
                    )

            if minutes_26_27 >= 180.0 and recent_dc_per90 > 0:
                recent_weight = min(
                    0.20,
                    0.20 * min(1.0, minutes_26_27 / 450.0),
                )
                regressed_base_xdc = (
                    bayesian_dc_per90 * (1.0 - recent_weight)
                    + recent_dc_per90 * recent_weight
                )
            else:
                regressed_base_xdc = bayesian_dc_per90

        else:
            regressed_base_xdc = prior_xdc_per90

        pedigree = float(row.get("pedigree_score", 0.1) or 0.1)
        pedigree_multiplier = 0.92 + (pedigree * 0.16)

        upcoming_fixtures = row.get("upcoming_fixtures", {})
        if not isinstance(upcoming_fixtures, dict):
            upcoming_fixtures = {}

        gw_xp_map = {}
        optimizer_gw_xp_map = {}
        defensive_team_strength_by_gw = {}

        # ----------------------------------------------------------------------
        # [KEYWORD: LIVE_FORM_ADJUSTMENT]
        #
        # Form is intentionally ignored before GW1.
        #
        # Once live 26/27 minutes exist:
        # - FPL form becomes a SMALL confirmation/correction signal.
        # - Authority grows progressively with real current-season minutes.
        # - The cap is +/-8% by 180 mins, +/-10% by 360 mins, and +/-12% by 540 mins.
        # - This lets persistent multi-match form matter without allowing one early
        #   haul/blank to dominate underlying xG/xA, role and fixture quality.
        # ----------------------------------------------------------------------
        if has_current_data and minutes_26_27 > 0:
            current_form = max(
                0.0,
                float(
                    row.get(
                        "form",
                        0.0,
                    )
                    or 0.0
                ),
            )

            # Position-level form baseline used whenever historical evidence is
            # weak. A tiny 25/26 cameo must not become a full-strength PPM prior:
            # e.g. 2 points in 25 minutes would otherwise make a current 2.3 form
            # look *positive* simply because the historical sample was almost empty.
            positional_prior_ppm = {
                "GKP": 3.5,
                "DEF": 3.5,
                "MID": 4.0,
                "FWD": 4.0,
            }.get(
                pos,
                4.0,
            )

            if has_past_data:
                estimated_past_apps = max(
                    1.0,
                    past_starts,
                    past_minutes / 90.0,
                )

                raw_historical_ppm = max(
                    1.0,
                    past_total_points
                    / estimated_past_apps,
                )

                # Same 900-minute evidence scale already used by historical
                # attacking-rate shrinkage. Established players are unchanged;
                # fringe samples are smoothly regressed toward the positional
                # baseline instead of being treated as fully reliable.
                historical_form_credibility = max(
                    0.0,
                    min(1.0, past_minutes / 900.0),
                )

                prior_ppm = (
                    raw_historical_ppm * historical_form_credibility
                    + positional_prior_ppm * (1.0 - historical_form_credibility)
                )

            else:
                # Conservative prior for new/promoted PL players.
                prior_ppm = positional_prior_ppm

            form_ratio = (
                current_form
                / max(
                    prior_ppm,
                    1.0,
                )
            )

            bounded_form_signal = max(
                -1.0,
                min(
                    1.0,
                    form_ratio - 1.0,
                ),
            )

            # Progressive live-form authority:
            #   0-180 mins   -> ramps from 0% to an 8% maximum effect
            #   180-360 mins -> maximum effect grows from 8% to 10%
            #   360-540 mins -> maximum effect grows from 10% to 12%
            #   540+ mins    -> remains capped at 12%
            #
            # The signal itself is still bounded to [-1, +1], so even sustained
            # realised FPL form cannot overwhelm the underlying chance-quality model.
            if minutes_26_27 <= 180.0:
                form_max_effect = 0.08 * (minutes_26_27 / 180.0)
            elif minutes_26_27 <= 360.0:
                form_max_effect = 0.08 + (0.02 * ((minutes_26_27 - 180.0) / 180.0))
            elif minutes_26_27 <= 540.0:
                form_max_effect = 0.10 + (0.02 * ((minutes_26_27 - 360.0) / 180.0))
            else:
                form_max_effect = 0.12

            form_multiplier = (
                1.0
                + (
                    bounded_form_signal
                    * form_max_effect
                )
            )

        else:
            form_multiplier = 1.0

        # Immediate-GW audit values populated inside the horizon loop.
        immediate_dc_xp = 0.0
        immediate_fixture_cs_prob = 0.0
        immediate_fixture_team_xg = 0.0
        immediate_fixture_opponent_xg = 0.0

        # Transparent horizon diagnostics. These do not change xP themselves;
        # they expose the exact future fixture inputs used by the player model.
        fixture_cs_prob_by_gw = {}
        dynamic_opponent_fdr_by_gw = {}
        dynamic_team_fdr_by_gw = {}
        projected_opponent_xg_by_gw = {}
        xp_components_by_gw = {}

        # ----------------------------------------------------------------------
        # [KEYWORD: MULTI_GAMEWEEK_HORIZON_LOOP]
        # Existing venue, FDR and tactical xDC logic.
        # ----------------------------------------------------------------------
        for gw in target_gws:
            gw_key = f"GW{gw}"

            # ------------------------------------------------------------------
            # [KEYWORD: PLAYER_FDR_SOURCE_OF_TRUTH]
            #
            # fpl_features.json already stores the correct PLAYER fixture
            # difficulty in upcoming_fixtures[GWx]["team_fdr"].
            #
            # This is authoritative for FDR/venue because the locked fixture
            # score model does not necessarily export home_fdr/away_fdr.
            # We still use the fixture model for market-derived CS probability,
            # xG environment and possession where available.
            # ------------------------------------------------------------------
            player_fix = upcoming_fixtures.get(gw_key, {})
            player_team_display = str(player_fix.get("team_display", ""))

            official_player_fdr = float(
                player_fix.get(
                    "team_fdr",
                    player_fix.get("fdr", row.get("team_fdr", row.get("fdr", 3.0)))
                )
            )
            official_player_team_fdr = float(
                player_fix.get(
                    "opponent_fdr",
                    row.get("opponent_fdr", 3.0) or 3.0
                )
            )

            opponent_display = str(player_fix.get("opponent_display", ""))

            # One prediction-safe Dynamic FDR snapshot is used across the whole
            # selected horizon. This means every future fixture benefits from our
            # current team-strength estimate, while a partial result from the target
            # GW can never leak into another GW projection during a rerun.
            #
            # The dynamic_team_ratings file is regenerated every weekly pipeline run,
            # so future horizons naturally update after newly completed Gameweeks.
            use_live_dynamic_fdr = False

            (
                player_fdr,
                opponent_model_fdr,
                opponent_dynamic_matches,
                opponent_dynamic_weight,
            ) = effective_fdr(
                official_player_fdr,
                opponent_display,
                dynamic_fdr_payload,
                use_live=use_live_dynamic_fdr,
            )
            (
                player_team_fdr,
                own_team_model_fdr,
                own_team_dynamic_matches,
                own_team_dynamic_weight,
            ) = effective_fdr(
                official_player_team_fdr,
                team_name,
                dynamic_fdr_payload,
                use_live=use_live_dynamic_fdr,
            )

            # Substitute Relative FDR for the already-used opponent FDR
            # component. Never multiply an additional relative coefficient into
            # xP, xG, clean sheets or fixture forecast probabilities.
            _relative_ctx = (relative_fdr_inputs.get(team_name) or {}).get(gw_key)
            if _relative_ctx is None:
                raise RuntimeError(f"Relative FDR missing for {team_name} {gw_key}; regenerate pipeline")
            player_fdr = float(_relative_ctx["relative_fdr"])
            player_team_fdr = float(_relative_ctx["own_strength_input"])

            # Structural quality of the PLAYER'S OWN TEAM.
            own_team_strength = max(1.0, min(5.0, float(player_team_fdr)))
            defensive_team_strength_by_gw[gw_key] = round(own_team_strength, 2)

            if "(h)" in player_team_display.lower():
                player_is_home = True
            elif "(a)" in player_team_display.lower():
                player_is_home = False
            else:
                player_is_home = None

            # Safe GW-local defaults, initialized only after the authoritative
            # fixture FDR, prediction-safe Dynamic FDR and venue have been resolved.
            # Richer immediate/future fixture contexts below can override them.
            opp_fdr = float(player_fdr)
            team_fdr = float(player_team_fdr)
            is_home = (
                player_is_home
                if player_is_home is not None
                else bool(player_fix.get("is_home", True))
            )
            expected_possession = 50.0
            opp_dc_conceded_mult = max(
                0.85,
                min(1.20, 1.0 + (opp_fdr - 3.0) * 0.05)
            )

            calibrated_fixture = False
            fixture_team_xg = None
            fixture_opponent_xg = None
            fixture_expected_gc_penalty = None
            fixture_attack_context = 1.0

            if gw == start_gw and norm_team in gw_start_fixture_lookup:
                ctx = gw_start_fixture_lookup[norm_team]

                # CURRENT-GW CLEAN-SHEET SOURCE OF TRUTH
                # ----------------------------------------
                # The calibrated fixture model already produces the final CS
                # probability shown in the fixture card.  Player xP must use
                # that exact same probability so the dashboard is internally
                # consistent (e.g. Arsenal 50.1% here = Raya/DEF 50.1%).
                #
                # Historical/live defensive priors still remain part of the
                # FUTURE-GW defensive model below; they must not re-blend the
                # already-final current-GW fixture probability a second time.
                fixture_cs_prob = float(ctx["cs_prob"])
                cs_prob = fixture_cs_prob
                calibrated_fixture = bool(ctx.get("calibrated_fixture", False))
                fixture_team_xg = ctx.get("expected_xg")
                fixture_opponent_xg = ctx.get("opponent_xg")
                fixture_expected_gc_penalty = ctx.get("expected_gc_penalty")
                fixture_attack_context = float(ctx.get("attack_context", 1.0) or 1.0)

                # Correct player FDR/venue from fpl_features, not fixture JSON
                # fallback values.
                opp_fdr = player_fdr
                is_home = (
                    player_is_home
                    if player_is_home is not None
                    else ctx.get("is_home", True)
                )

                expected_possession = ctx.get("expected_possession", 50.0)
                opp_dc_conceded_mult = max(
                    0.85,
                    min(1.20, 1.0 + (opp_fdr - 3.0) * 0.05)
                )

            else:
                if gw in future_fixture_lookup and norm_team in future_fixture_lookup[gw]:
                    fix_ctx = future_fixture_lookup[gw][norm_team]

                    opp_fdr = player_fdr
                    team_fdr = player_team_fdr
                    is_home = (
                        player_is_home
                        if player_is_home is not None
                        else fix_ctx.get("is_home", True)
                    )
                    expected_possession = fix_ctx.get("expected_possession", 50.0)
                    opp_dc_conceded_mult = max(
                        0.85,
                        min(1.20, 1.0 + (opp_fdr - 3.0) * 0.05)
                    )
                else:
                    opp_fdr = player_fdr
                    team_fdr = player_team_fdr
                    is_home = (
                        player_is_home
                        if player_is_home is not None
                        else True
                    )
                    expected_possession = 50.0
                    opp_dc_conceded_mult = max(
                        0.85,
                        min(1.20, 1.0 + (opp_fdr - 3.0) * 0.05)
                    )

                # Dynamic-FDR fixture differential. Higher own-team strength and
                # weaker opponent increase CS probability. Home advantage is small
                # because venue-specific historical defence is blended below.
                fdr_gap = float(team_fdr) - float(opp_fdr)
                home_cs_edge = 0.018 if is_home else -0.012

                heuristic_cs_prob = max(
                    0.08,
                    min(
                        0.65,
                        0.30 + (fdr_gap * 0.060) + home_cs_edge
                    )
                )

                cs_prob = blend_future_clean_sheet_probability(
                    heuristic_cs_prob,
                    historical_defensive_prior,
                    is_home,
                    opp_fdr,
                    team_fdr,
                )

                # Future possession should respond to BOTH team strengths, not
                # just the opponent's static FDR tier.
                expected_possession = max(
                    35.0,
                    min(
                        65.0,
                        50.0 + ((float(team_fdr) - float(opp_fdr)) * 4.0)
                        + (1.5 if is_home else -1.5),
                    ),
                )

            # Smooth attacking projections within an FDR tier using official
            # FPL strength metadata when available.
            attack_strength_mult = get_opponent_strength_multiplier(
                player_fix,
                side="defence",
            )

            # A calibrated fixture CS probability already incorporates the
            # market/model score distribution. Do NOT apply FDR/team-strength
            # again to that probability. For future GWs without a fixture-model
            # record, retain the previous small strength refinement.
            if calibrated_fixture:
                cs_prob = max(0.0, min(1.0, cs_prob))
            else:
                # Future CS already contains official FDR through Effective FDR,
                # Dynamic FDR, own-team strength, venue and the historical prior.
                # Do not multiply it by another opponent-strength factor here.
                cs_prob = max(0.05, min(0.70, cs_prob))

            # ------------------------------------------------------------------
            # [KEYWORD: TACTICAL_XDC_POSSESSION_FACTOR]
            # ------------------------------------------------------------------
            possession_factor = (
                50.0 / max(30.0, expected_possession)
            ) ** 0.65

            # NEXT-FIXTURE expected DC:
            # conditional DC rate × role/minutes × tactical fixture context.
            predicted_xdc = (
                regressed_base_xdc
                * max(0.0, min(1.0, expected_minutes / 90.0))
                * possession_factor
                * opp_dc_conceded_mult
            )

            predicted_saves = (
                raw_saves_per_90
                * max(0.0, min(1.0, expected_minutes / 90.0))
                * (1.0 + (opp_fdr - 3.0) * 0.10)
                * start_penalty
            )

            base_fdr_multiplier = (
                get_fdr_multiplier(opp_fdr, is_home)
                * attack_strength_mult
            )

            if calibrated_fixture:
                # 60% player-perspective FDR + 40% calibrated team-xG context.
                # This avoids replacing the player's long-run rate with team xG,
                # while ensuring the upgraded fixture model actually influences
                # player goal/assist expectation.
                fdr_multiplier = (
                    0.60 * base_fdr_multiplier
                    + 0.40 * fixture_attack_context
                )
            else:
                fdr_multiplier = base_fdr_multiplier

            appearance_xp = 2.0 * min_confidence

            # FPL DEF/GKP conceded-goal deductions are driven directly by the
            # opponent's calibrated xG when available.
            if calibrated_fixture and fixture_expected_gc_penalty is not None:
                # Best current-GW source: exact expectation from the fixture
                # model's final calibrated score distribution.
                goals_conceded_penalty = (
                    max(0.0, float(fixture_expected_gc_penalty))
                    * min_confidence
                )
            elif calibrated_fixture and fixture_opponent_xg is not None:
                # Backwards compatibility with older fixture JSON snapshots.
                goals_conceded_penalty = (
                    expected_goals_conceded_penalty(fixture_opponent_xg)
                    * min_confidence
                )
            else:
                future_opp_xg = expected_future_goals_conceded(
                    historical_defensive_prior,
                    is_home,
                    opp_fdr,
                    team_fdr,
                )
                if future_opp_xg is not None:
                    goals_conceded_penalty = (
                        expected_goals_conceded_penalty(future_opp_xg)
                        * min_confidence
                    )
                else:
                    goals_conceded_penalty = (1.0 - cs_prob) * 0.5

            # Expected disciplinary deduction from live official history.
            discipline_penalty = 0.0
            if has_current_data and history_profile["matches"] > 0:
                discipline_reliability = min(
                    0.50,
                    0.50
                    * min(1.0, history_profile["matches"] / 6.0)
                    * min(1.0, history_profile["minutes"] / 450.0),
                )
                discipline_penalty = (
                    (
                        history_profile["recent_yellow90"]
                        + 3.0 * history_profile["recent_red90"]
                    )
                    * min_confidence
                    * discipline_reliability
                )

            if pos in {"MID", "FWD"}:
                raw_dc_expected_xp = (
                    expected_defcon_points(predicted_xdc, 12)
                    * min_confidence
                    * dc_data_confidence
                )
            elif pos == "DEF":
                raw_dc_expected_xp = (
                    expected_defcon_points(predicted_xdc, 10)
                    * min_confidence
                    * dc_data_confidence
                )
            else:
                raw_dc_expected_xp = 0.0

            if gw == start_gw:
                immediate_dc_xp = raw_dc_expected_xp

            # Auditable xP components. These are the exact pre-pedigree/form
            # ingredients used below; keeping them explicit makes it possible to
            # verify why one defender ranks above another without changing xP.
            component_appearance = appearance_xp
            component_cs = 0.0
            component_goal = 0.0
            component_assist = 0.0
            component_dc = raw_dc_expected_xp
            component_saves = 0.0
            component_gc_penalty = goals_conceded_penalty if pos in {"DEF", "GKP"} else 0.0
            component_discipline_penalty = discipline_penalty

            if pos == "FWD":
                component_goal = base_xg_90 * 4.0 * fdr_multiplier
                component_assist = base_xa_90 * 3.0 * fdr_multiplier
            elif pos == "MID":
                component_goal = base_xg_90 * 5.0 * fdr_multiplier
                component_assist = base_xa_90 * 3.0 * fdr_multiplier
                component_cs = cs_prob * 1.0 * min_confidence
            elif pos == "DEF":
                component_goal = base_xg_90 * 6.0 * fdr_multiplier
                component_assist = base_xa_90 * 3.0 * fdr_multiplier
                component_cs = cs_prob * 4.0 * min_confidence
            else:  # GKP
                component_cs = cs_prob * 4.0 * min_confidence
                component_saves = (predicted_saves / 3.0) * min_confidence

            # ------------------------------------------------------------------
            # [KEYWORD: XP_POSITION_FORMULAS_AND_CEILINGS]
            # Existing xP formulas unchanged.
            # ------------------------------------------------------------------
            if pos == "FWD":
                match_event_xp = (
                    appearance_xp
                    + (base_xg_90 * 4.0 * fdr_multiplier)
                    + (base_xa_90 * 3.0 * fdr_multiplier)
                    + raw_dc_expected_xp
                    - discipline_penalty
                )
                ceiling_limit = 10.5

            elif pos == "MID":
                match_event_xp = (
                    appearance_xp
                    + (base_xg_90 * 5.0 * fdr_multiplier)
                    + (base_xa_90 * 3.0 * fdr_multiplier)
                    + (cs_prob * 1.0 * min_confidence)
                    + raw_dc_expected_xp
                    - discipline_penalty
                )
                ceiling_limit = 8.5

            elif pos == "DEF":
                match_event_xp = (
                    appearance_xp
                    + (
                        cs_prob
                        * 4.0
                        * min_confidence
                    )
                    + (base_xg_90 * 6.0 * fdr_multiplier)
                    + (base_xa_90 * 3.0 * fdr_multiplier)
                    + raw_dc_expected_xp
                    - discipline_penalty
                    - goals_conceded_penalty
                )
                ceiling_limit = 8.0

            else:  # GKP
                match_event_xp = (
                    appearance_xp
                    + (
                        cs_prob
                        * 4.0
                        * min_confidence
                    )
                    + ((predicted_saves / 3.0) * min_confidence)
                    - discipline_penalty
                    - goals_conceded_penalty
                )
                ceiling_limit = 7.5

            # Long-term pedigree remains the main quality adjustment.
            # Live form is deliberately capped and sample-size weighted.
            #
            # CURRENT-GW ATTACK OVERLAP DAMPING
            # ---------------------------------
            # For a calibrated immediate fixture, team-xG context is already part
            # of fdr_multiplier. When that team attack context is unusually strong,
            # allowing positive pedigree/form uplift to stack at full strength on
            # the same goal/assist expectation can count related evidence twice.
            #
            # We therefore damp ONLY the positive pedigree/form uplift on attacking
            # components, and only in proportion to how strong the calibrated team
            # attack context is. The underlying xG/xA rate, minutes, FDR and team-xG
            # fixture context are untouched. Negative quality/form adjustments are
            # also untouched. At the maximum 1.30 attack context, 60% of the extra
            # positive quality uplift is removed; the base attacking expectation is
            # never capped or hard-coded.
            # Current live form is useful for the near future but should not be
            # projected unchanged deep into a 13+ GW horizon.  Preserve full form
            # authority for the first five forecast weeks, then shrink only the
            # deviation from neutral by 10% every two further weeks.  Structural
            # xG/xA, pedigree, role/minutes and fixture strength remain untouched.
            _forecast_distance = max(0, int(gw) - int(start_gw))
            if _forecast_distance < 5:
                _form_horizon_authority = 1.0
            else:
                _form_horizon_authority = max(
                    0.45,
                    0.90 ** ((_forecast_distance - 4) / 2.0),
                )
            gw_form_multiplier = 1.0 + (float(form_multiplier) - 1.0) * _form_horizon_authority

            raw_quality_multiplier = float(pedigree_multiplier) * float(gw_form_multiplier)
            fixture_overlap_damping = 0.0
            effective_attack_quality_multiplier = raw_quality_multiplier

            if calibrated_fixture and raw_quality_multiplier > 1.0:
                strong_attack_context = max(
                    0.0,
                    min(1.0, (float(fixture_attack_context) - 1.0) / 0.30),
                )
                fixture_overlap_damping = 0.60 * strong_attack_context
                effective_attack_quality_multiplier = (
                    1.0
                    + (raw_quality_multiplier - 1.0)
                    * (1.0 - fixture_overlap_damping)
                )

            model_xp = (
                match_event_xp
                * raw_quality_multiplier
            )

            # Replace only the attacking portion's full positive quality uplift
            # with the overlap-damped uplift. Non-attacking components retain the
            # original pedigree/form treatment.
            if effective_attack_quality_multiplier != raw_quality_multiplier:
                attacking_component_xp = max(0.0, component_goal + component_assist)
                model_xp -= (
                    attacking_component_xp
                    * (raw_quality_multiplier - effective_attack_quality_multiplier)
                )

            capped_model_xp = min(
                model_xp,
                ceiling_limit,
            )

            if gw == start_gw:
                capped_model_xp *= current_availability_mult

            if TRANSPARENT_COMPONENT_XP:
                availability_for_gw = (
                    float(current_availability_mult) if gw == start_gw else 1.0
                )
                appearance_points_if_available = minutes_distribution['appearance_points']
                component_appearance = appearance_points_if_available * availability_for_gw

                predicted_goal_events = 0.0
                predicted_assist_events = 0.0
                if pos != "GKP":
                    predicted_goal_events = (
                        base_xg_90
                        * fdr_multiplier
                        * effective_attack_quality_multiplier
                        * float(xg_calibration_factor)
                        * availability_for_gw
                    )
                    predicted_assist_events = (
                        base_xa_90
                        * fdr_multiplier
                        * effective_attack_quality_multiplier
                        * float(xa_calibration_factor)
                        * availability_for_gw
                    )

                goal_points_per_event = {"FWD": 4.0, "MID": 5.0, "DEF": 6.0}.get(pos, 0.0)
                component_goal = predicted_goal_events * goal_points_per_event
                component_assist = predicted_assist_events * 3.0

                if pos == "MID":
                    component_cs = cs_prob * minutes_distribution['sixty_plus'] * availability_for_gw
                elif pos in {"DEF", "GKP"}:
                    component_cs = cs_prob * 4.0 * minutes_distribution['sixty_plus'] * availability_for_gw
                else:
                    component_cs = 0.0

                component_dc = raw_dc_expected_xp * availability_for_gw
                component_saves = (predicted_saves / 3.0) * availability_for_gw if pos == "GKP" else 0.0
                component_gc_penalty = (
                    goals_conceded_penalty * availability_for_gw
                    if pos in {"DEF", "GKP"} else 0.0
                )
                component_discipline_penalty = discipline_penalty * availability_for_gw

                match_event_xp = (
                    component_appearance + component_cs + component_goal + component_assist
                    + component_dc + component_saves
                    - component_gc_penalty - component_discipline_penalty
                )
                capped_model_xp = max(0.0, match_event_xp)

            # ------------------------------------------------------------------
            # [KEYWORD: PLAYER_FORECAST_RESIDUAL_CALIBRATION]
            #
            # Learn modestly from the model's OWN prior prediction errors.  If a
            # player has repeatedly beaten (or missed) pre-GW xP over meaningful
            # 60+ minute appearances, preserve a small part of that residual as an
            # explicit xP calibration component.  This is intentionally NOT folded
            # into xG/xA: it can represent finishing, bonus, DefCon and other FPL
            # realization that the event model may systematically under/overstate.
            #
            # The correction is strongest near-term and decays with the same
            # horizon authority used for current form.  It is capped upstream at
            # +/-0.35 xP/GW and cannot create points for an unavailable current-GW
            # player. No player/team names are hardcoded.
            # ------------------------------------------------------------------
            # Outfield defenders can also show repeatable prediction residuals.
            # Previously DEF residuals were silently discarded even when the
            # historical-calibration pipeline computed them.  Apply a smaller
            # fraction than for attackers: DEF outcomes are noisier because of
            # clean sheets / goals-conceded swings, already modelled upstream.
            # Keep GKP residual disabled pending a separate save/CS calibration.
            _forecast_residual_position_scale = (
                1.0 if pos in {"MID", "FWD"}
                else 0.65 if pos == "DEF"
                else 0.0
            )
            _forecast_residual_adjustment = (
                _forecast_residual_base_adjustment
                * _forecast_residual_position_scale
                * float(_form_horizon_authority)
            )
            # Calibrate systematic DEF overprediction against the more volatile
            # contributions (clean-sheet, goal, assist), NOT the repeatable
            # appearance/DefCon points.  Negative residuals are shrunk using
            # observed matches, and the adjustment is always bounded by the
            # original residual-calibration ceiling.  No club/player rules.
            # This strengthens the negative correction only when projected
            # volatile xP is material AND repeated prior returns are weak.
            if pos == "DEF" and _forecast_residual_adjustment < 0.0:
                _volatile_def_xp = max(
                    0.0, float(component_cs) + float(component_goal)
                    + float(component_assist)
                )
                _def_profile_n = int(_forecast_residual_profile.get("matches", 0) or 0)
                _def_actual_return = float(
                    _forecast_residual_profile.get("actual_return_rate", 0.0) or 0.0
                )
                _def_pred_return = float(
                    _forecast_residual_profile.get("predicted_return_rate", 0.0) or 0.0
                )
                # Do not infer poor conversion from a single blank, and do not
                # override evidence that actual returns are meeting forecasts.
                if _def_profile_n >= 4 and _def_actual_return <= _def_pred_return:
                    _volatile_exposure = min(1.0, _volatile_def_xp / 2.5)
                    _negative_multiplier = 1.0 + 0.65 * _volatile_exposure
                    _forecast_residual_adjustment = max(
                        -0.35,
                        _forecast_residual_adjustment * _negative_multiplier,
                    )
            if gw == start_gw:
                _forecast_residual_adjustment *= float(current_availability_mult)

            # [KEYWORD: SHRUNK_BONUS_EXPECTATION_V1]
            # Prior event xP omitted the bonus awarded by FPL's BPS system.
            # Use only completed gameweeks, shrink small samples strongly, and
            # require underlying BPS evidence rather than assuming that an
            # unusually large haul of bonus will repeat indefinitely.
            # A small part of positive historical residual calibration already
            # captures omitted bonus; offset it to avoid duplicate credit.
            _bonus_played = [
                h for h in (live_history if isinstance(live_history, list) else [])
                if isinstance(h, dict) and float(h.get("minutes", 0) or 0) >= 60
            ]
            _bonus_played = _bonus_played[-7:]
            _bonus_n = len(_bonus_played)
            _bonus_actual = sum(max(0.0, float(h.get("bonus", 0) or 0)) for h in _bonus_played)
            _bonus_bps = sum(max(0.0, float(h.get("bps", 0) or 0)) for h in _bonus_played)
            _bonus_rate = _bonus_actual / max(1, _bonus_n)
            _bps_rate = _bonus_bps / max(1, _bonus_n)
            # Shrunk actual bonus signal + BPS corroboration, capped to avoid
            # overpowering goal/assist/fixture-based forecasts.
            _bonus_sample = _bonus_n / (_bonus_n + 10.0)
            _bonus_bps_support = min(1.0, max(0.0, (_bps_rate - 12.0) / 14.0))
            _bonus_raw = min(0.42, _bonus_rate * _bonus_sample * (0.35 + 0.65 * _bonus_bps_support))
            _bonus_forecast = _bonus_raw * float(_form_horizon_authority)
            if gw == start_gw:
                _bonus_forecast *= float(current_availability_mult)
            # Historical residuals already contain unmodelled bonus.
            _bonus_residual_overlap = min(max(0.0, _forecast_residual_adjustment), _bonus_forecast * 0.65)
            _forecast_residual_adjustment -= _bonus_residual_overlap
            _forecast_residual_adjustment += _bonus_forecast

            _xp_before_residual_calibration = max(0.0, float(capped_model_xp))
            _xp_after_residual_calibration = min(
                float(ceiling_limit),
                max(0.0, _xp_before_residual_calibration + _forecast_residual_adjustment),
            )
            _forecast_residual_adjustment_applied = (
                _xp_after_residual_calibration - _xp_before_residual_calibration
            )
            capped_model_xp = _xp_after_residual_calibration

            xp_components_by_gw[gw_key] = {
                "appearance": round(component_appearance, 4),
                "clean_sheet": round(component_cs, 4),
                "goal": round(component_goal, 4),
                "assist": round(component_assist, 4),
                "defcon": round(component_dc, 4),
                "saves": round(component_saves, 4),
                "goals_conceded_penalty": round(component_gc_penalty, 4),
                "discipline_penalty": round(component_discipline_penalty, 4),
                "forecast_residual_calibration": round(float(_forecast_residual_adjustment_applied), 4),
                "bonus_projection": round(float(_bonus_forecast), 4),
                "bonus_residual_overlap": round(float(_bonus_residual_overlap), 4),
                "pre_multiplier_xp": round(match_event_xp, 4),
                "pedigree_multiplier": round(float(pedigree_multiplier), 4),
                "form_multiplier": round(float(gw_form_multiplier), 4),
                "base_form_multiplier": round(float(form_multiplier), 4),
                "form_horizon_authority": round(float(_form_horizon_authority), 4),
                "forecast_residual_base_adjustment": round(float(_forecast_residual_base_adjustment), 4),
                "forecast_residual_matches": int(_forecast_residual_profile.get("matches", 0) or 0),
                "forecast_residual_actual_return_rate": round(float(_forecast_residual_profile.get("actual_return_rate", 0.0) or 0.0), 4),
                "forecast_residual_predicted_return_rate": round(float(_forecast_residual_profile.get("predicted_return_rate", 0.0) or 0.0), 4),
                "attack_quality_multiplier_raw": round(float(raw_quality_multiplier), 4),
                "attack_quality_multiplier_effective": round(float(effective_attack_quality_multiplier), 4),
                "fixture_overlap_damping": round(float(fixture_overlap_damping), 4),
                "availability_multiplier": round(
                    float(current_availability_mult if gw == start_gw else 1.0), 4
                ),
                "final_xp_before_player_calibration": round(max(0.0, capped_model_xp), 4),
                "cs_probability": round(float(cs_prob) * 100.0, 2),
                "opponent_xg": (
                    round(float(fixture_opponent_xg), 3)
                    if calibrated_fixture and fixture_opponent_xg is not None
                    else None
                ),
                "gc_penalty_source": (
                    "fixture_calibrated_score_distribution"
                    if calibrated_fixture and fixture_expected_gc_penalty is not None
                    else (
                        "fixture_xg_poisson_fallback"
                        if calibrated_fixture and fixture_opponent_xg is not None
                        else "future_team_defence_model"
                    )
                ),

                # Exact current calculation state retained for the team-attack
                # reconciliation pass below. These are not alternative models;
                # they simply let the player layer respect the fixture model's
                # total team attacking budget without losing player shares.
                # Raw attacking expectations establish the player's share of the
                # calibrated team-xG budget. The overlap-damped expectation is
                # retained separately and applied AFTER budget reconciliation so
                # the team scaling step cannot give the damping back.
                "attack_goal_expectation_raw_pre_reconcile": round(
                    (component_goal / goal_points_per_event) if TRANSPARENT_COMPONENT_XP and goal_points_per_event > 0.0
                    else (
                        (component_goal / (4.0 if pos == "FWD" else 5.0 if pos == "MID" else 6.0 if pos == "DEF" else 1.0))
                        * float(raw_quality_multiplier)
                        * float(current_availability_mult if gw == start_gw else 1.0)
                    ),
                    6,
                ) if pos != "GKP" else 0.0,
                "attack_assist_expectation_raw_pre_reconcile": round(
                    (component_assist / 3.0) if TRANSPARENT_COMPONENT_XP
                    else (component_assist / 3.0) * float(raw_quality_multiplier) * float(current_availability_mult if gw == start_gw else 1.0),
                    6,
                ) if pos != "GKP" else 0.0,
                "attack_goal_expectation_pre_reconcile": round(
                    (component_goal / goal_points_per_event) if TRANSPARENT_COMPONENT_XP and goal_points_per_event > 0.0
                    else (
                        (component_goal / (4.0 if pos == "FWD" else 5.0 if pos == "MID" else 6.0 if pos == "DEF" else 1.0))
                        * float(effective_attack_quality_multiplier)
                        * float(current_availability_mult if gw == start_gw else 1.0)
                    ),
                    6,
                ) if pos != "GKP" else 0.0,
                "attack_assist_expectation_pre_reconcile": round(
                    (component_assist / 3.0) if TRANSPARENT_COMPONENT_XP
                    else (component_assist / 3.0) * float(effective_attack_quality_multiplier) * float(current_availability_mult if gw == start_gw else 1.0),
                    6,
                ) if pos != "GKP" else 0.0,
                "defender_xg_concentration_factor": round(float(defender_xg_concentration_factor), 4),
                "defender_recent_xg_authority": round(float(defender_recent_xg_authority),4),
                "defender_recent_xa_authority": round(float(defender_recent_xa_authority),4),
                "defender_robust_recent_xg90": round(float(recent_xg_rate),4) if pos=="DEF" else None,
                "defender_robust_recent_xa90": round(float(recent_xa_rate),4) if pos=="DEF" else None,
                "defender_xg_largest_match_share": round(float(defender_xg_largest_share), 4),
                "xg_calibration_factor": round(float(xg_calibration_factor), 4),
                "xa_calibration_factor": round(float(xa_calibration_factor), 4),
                "xp_residual_calibration_factor_diagnostic": round(float(_xp_calibration_factor), 4),
                "appearance_points_if_available": round(float(appearance_points_if_available if TRANSPARENT_COMPONENT_XP else appearance_xp), 2),
                "minutes_probabilities_if_available": {k: round(float(v), 6) for k,v in minutes_distribution.items()},
            }

            if gw == start_gw:
                immediate_fixture_cs_prob = float(cs_prob)
                immediate_fixture_team_xg = float(fixture_team_xg or 0.0)
                immediate_fixture_opponent_xg = float(fixture_opponent_xg or 0.0)

            # Horizon-level fixture diagnostics for audit/UI.
            fixture_cs_prob_by_gw[gw_key] = round(float(cs_prob) * 100.0, 2)
            dynamic_opponent_fdr_by_gw[gw_key] = round(
                float(opp_fdr if opp_fdr is not None else player_fdr),
                3,
            )
            dynamic_team_fdr_by_gw[gw_key] = round(
                float(team_fdr if team_fdr is not None else player_team_fdr),
                3,
            )

            if calibrated_fixture and fixture_opponent_xg is not None:
                projected_opponent_xg_by_gw[gw_key] = round(
                    float(fixture_opponent_xg),
                    3,
                )
            else:
                _future_diag_xg = projected_future_opponent_xg(
                    historical_defensive_prior,
                    is_home,
                    opp_fdr,
                    team_fdr,
                )
                projected_opponent_xg_by_gw[gw_key] = (
                    round(float(_future_diag_xg), 3)
                    if _future_diag_xg is not None
                    else None
                )

            gw_final_xp = round(max(0.0, capped_model_xp), 2)
            gw_xp_map[gw_key] = gw_final_xp

            optimizer_xp = risk_adjust_defensive_xp(
                gw_final_xp,
                appearance_xp
                * pedigree_multiplier
                * gw_form_multiplier
                * (current_availability_mult if gw == start_gw else 1.0),
                defensive_reliability,
                pos,
            )
            optimizer_gw_xp_map[gw_key] = round(max(0.0, optimizer_xp), 2)

        # ----------------------------------------------------------------------
        # [KEYWORD: IMMEDIATE_GW_SUMMARY]
        # Existing immediate-GW display fields.
        # ----------------------------------------------------------------------
        primary_fix_info = upcoming_fixtures.get(f"GW{start_gw}", {})
        primary_team_display = str(primary_fix_info.get("team_display", ""))

        primary_opp_fdr = float(
            primary_fix_info.get(
                "team_fdr",
                primary_fix_info.get(
                    "fdr",
                    row.get("team_fdr", row.get("fdr", 3.0))
                )
            )
        )

        if "(h)" in primary_team_display.lower():
            primary_is_home = True
        elif "(a)" in primary_team_display.lower():
            primary_is_home = False
        elif norm_team in gw_start_fixture_lookup:
            primary_is_home = gw_start_fixture_lookup[norm_team].get("is_home", True)
        else:
            primary_is_home = True

        if norm_team in gw_start_fixture_lookup:
            primary_ctx = gw_start_fixture_lookup[norm_team]
            primary_possession = primary_ctx.get("expected_possession", 50.0)
        else:
            primary_possession = 50.0

        primary_opp_dc_mult = max(
            0.85,
            min(1.20, 1.0 + (primary_opp_fdr - 3.0) * 0.05)
        )

        immediate_xp = gw_xp_map.get(f"GW{start_gw}", 0.0)
        immediate_optimizer_xp = optimizer_gw_xp_map.get(
            f"GW{start_gw}",
            immediate_xp,
        )

        # SAME fixture treatment used by the xP formula.
        primary_base_fdr_mult = (
            get_fdr_multiplier(
                primary_opp_fdr,
                primary_is_home,
            )
            * get_opponent_strength_multiplier(
                primary_fix_info,
                side="defence",
            )
        )

        if norm_team in gw_start_fixture_lookup:
            primary_attack_context = float(
                gw_start_fixture_lookup[norm_team].get("attack_context", 1.0)
                or 1.0
            )
            primary_fdr_mult = (
                0.60 * primary_base_fdr_mult
                + 0.40 * primary_attack_context
            )
        else:
            primary_attack_context = 1.0
            primary_fdr_mult = primary_base_fdr_mult

        # Same overlap-damped attacking quality multiplier used by current-GW xP.
        primary_raw_quality_multiplier = (
            float(pedigree_multiplier) * float(form_multiplier)
        )
        primary_effective_attack_quality_multiplier = primary_raw_quality_multiplier
        if norm_team in gw_start_fixture_lookup and primary_raw_quality_multiplier > 1.0:
            primary_context_strength = max(
                0.0,
                min(1.0, (float(primary_attack_context) - 1.0) / 0.30),
            )
            primary_overlap_damping = 0.60 * primary_context_strength
            primary_effective_attack_quality_multiplier = (
                1.0
                + (primary_raw_quality_multiplier - 1.0)
                * (1.0 - primary_overlap_damping)
            )

        primary_possession_factor = (
            50.0 / max(30.0, primary_possession)
        ) ** 0.65

        final_primary_xdc = (
            regressed_base_xdc
            * max(0.0, min(1.0, expected_minutes / 90.0))
            * primary_possession_factor
            * primary_opp_dc_mult
        )

        return pd.Series(
            [
                immediate_xp,
                gw_xp_map,
                round(
                    float(xp_components_by_gw.get(f"GW{start_gw}", {}).get(
                        "attack_goal_expectation_pre_reconcile", 0.0
                    ) or 0.0),
                    2
                ),
                round(
                    float(xp_components_by_gw.get(f"GW{start_gw}", {}).get(
                        "attack_assist_expectation_pre_reconcile", 0.0
                    ) or 0.0),
                    2
                ),
                round(raw_dc_per_90, 2),
                (
                    round(current_dc_per_90, 2)
                    if current_dc_per_90 is not None
                    else None
                ),
                round(final_primary_xdc * current_availability_mult, 2),
                round(
                    immediate_dc_xp
                    * pedigree_multiplier
                    * form_multiplier
                    * current_availability_mult,
                    2
                ),
                round(raw_saves_per_90, 2),
                round(expected_minutes, 1),
                round(role_start_probability if role_start_probability is not None else
                      (4.0 * max(0.03, min(0.90, prior_expected_minutes / 95.0)) +
                       float(history_profile.get("starts", 0) or 0)) /
                      (4.0 + max(0, role_opportunities)), 4),
                round(role_appearance_probability if role_appearance_probability is not None else
                      (4.0 * max(0.06, min(0.98, prior_expected_minutes / 78.0)) +
                       float(history_profile.get("appearances", 0) or 0)) /
                      (4.0 + max(0, role_opportunities)), 4),
                latest_role_round,
                bool(latest_role_started),
                round(latest_role_minutes, 1),
                latest_position_starters,
                latest_regular_absences,
                round(positional_opportunity_pressure, 3),
                round(team_selection_role_floor, 3),
                round(latest_selection_minutes_floor, 1),
                round(history_profile["recent_xg90"], 3),
                round(history_profile["recent_xa90"], 3),
                round(immediate_fixture_cs_prob * 100.0, 2),
                round(immediate_fixture_team_xg, 3),
                round(immediate_fixture_opponent_xg, 3),
                round(immediate_optimizer_xp, 2),
                optimizer_gw_xp_map,
                round(finishing_realization_multiplier, 4),
                round(creation_realization_multiplier, 4),
                round(finishing_realization_signal, 4),
                round(creation_realization_signal, 4),
                round(realization_max_effect, 4),
                round(_forecast_residual_base_adjustment, 4),
                int(_forecast_residual_profile.get("matches", 0) or 0),
                round(float(_forecast_residual_profile.get("weighted_residual", 0.0) or 0.0), 4),
                round(float(_forecast_residual_profile.get("actual_return_rate", 0.0) or 0.0), 4),
                round(float(_forecast_residual_profile.get("predicted_return_rate", 0.0) or 0.0), 4),
                round(defensive_reliability, 3),
                round(
                    defensive_team_strength_by_gw.get(f"GW{start_gw}", 3.0),
                    2,
                ),
                defensive_team_strength_by_gw,
                round(float(historical_defensive_prior.get("quality_index", 0.35)), 3),
                round(float(historical_defensive_prior.get("cs_rate", 0.25)) * 100.0, 2),
                round(float(historical_defensive_prior.get("gc_per_match", 1.45)), 3),
                fixture_cs_prob_by_gw,
                dynamic_opponent_fdr_by_gw,
                dynamic_team_fdr_by_gw,
                projected_opponent_xg_by_gw,
                xp_components_by_gw,
            ]
        )

    # ==========================================================================
    # [KEYWORD: OUTPUT_EXPORT_AND_SORTING]
    # Applies horizon calculation, sorts output dataframe, and writes to disk.
    # ==========================================================================
    df[
        [
            "predicted_xP",
            "predicted_xp_by_gw",
            "predicted_xg",
            "predicted_xa",
            "predicted_dc_per_90",   # internal/model DC rate prior
            "current_dc_per_90",     # pure observed 26/27 DC/90
            "predicted_xDC",         # expected next-fixture DC
            "predicted_dc_xP",
            "predicted_saves_per_90",
            "expected_minutes",
            "smoothed_start_probability",
            "smoothed_appearance_probability",
            "latest_role_round",
            "latest_role_started",
            "latest_role_minutes",
            "latest_position_starters",
            "latest_regular_absences",
            "positional_opportunity_pressure",
            "team_selection_role_floor",
            "latest_selection_minutes_floor",
            "recent_xg_per_90",
            "recent_xa_per_90",
            "fixture_cs_prob",
            "fixture_team_xg",
            "fixture_opponent_xg",
            "optimizer_xP",
            "optimizer_xp_by_gw",
            "finishing_realization_multiplier",
            "creation_realization_multiplier",
            "finishing_realization_signal",
            "creation_realization_signal",
            "realization_max_effect",
            "forecast_residual_xp_adjustment",
            "forecast_residual_matches",
            "forecast_residual_weighted_error",
            "forecast_actual_return_rate",
            "forecast_predicted_return_rate",
            "team_defensive_reliability",
            "team_defensive_strength",
            "defensive_team_strength_by_gw",
            "team_defensive_quality_index",
            "historical_team_cs_rate",
            "historical_team_gc_per_match",
            "fixture_cs_prob_by_gw",
            "dynamic_opponent_fdr_by_gw",
            "dynamic_team_fdr_by_gw",
            "projected_opponent_xg_by_gw",
            "xp_components_by_gw",
        ]
    ] = df.apply(calculate_horizon_metrics, axis=1)

    # ==========================================================================
    # [KEYWORD: CURRENT_GW_TEAM_ATTACK_BUDGET_RECONCILIATION]
    #
    # The fixture model is the authoritative source for CURRENT-GW team xG.
    # Individual player goal/assist expectations may be generated from personal
    # rates, role, minutes, FDR and form, but their aggregate cannot be allowed to
    # imply more attacking output than the fixture model gives the team.
    #
    # This is a CEILING-ONLY reconciliation:
    #   - if player xG shares already sum below team xG, nothing is inflated;
    #   - if they exceed team xG, all player goal expectations are scaled
    #     proportionally, preserving relative player shares;
    #   - assists are independently capped at team xG (never inflated), which is
    #     deliberately conservative and avoids inventing an arbitrary assist-rate.
    #
    # Only the immediate calibrated fixture is reconciled. Future GWs do not yet
    # have the same full market/model score distribution, so their existing
    # prediction-safe Dynamic-FDR logic remains unchanged.
    # ==========================================================================
    def _safe_component_map(value):
        return value if isinstance(value, dict) else {}

    current_gw_key = f"GW{start_gw}"

    # Build exact fixture-model team xG budgets keyed by normalized team name.
    current_team_xg_budget = {}
    for _team_key, _ctx in gw_start_fixture_lookup.items():
        try:
            _budget = float(_ctx.get("expected_xg"))
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(_budget) and _budget >= 0.0:
            current_team_xg_budget[_team_key] = _budget

    # Aggregate each team's appearance/role-weighted individual goal + assist
    # expectations before reconciliation.
    attack_totals = {}
    for _idx, _row in df.iterrows():
        _norm_team = normalize_team_name(_row.get("team_name", ""))
        if _norm_team not in current_team_xg_budget:
            continue

        _components_all = _safe_component_map(_row.get("xp_components_by_gw"))
        _components = _safe_component_map(_components_all.get(current_gw_key))

        try:
            _gx = max(
                0.0,
                float(_components.get("attack_goal_expectation_raw_pre_reconcile", _components.get("attack_goal_expectation_pre_reconcile", 0.0)) or 0.0),
            )
        except (TypeError, ValueError):
            _gx = 0.0
        try:
            _ax = max(
                0.0,
                float(_components.get("attack_assist_expectation_raw_pre_reconcile", _components.get("attack_assist_expectation_pre_reconcile", 0.0)) or 0.0),
            )
        except (TypeError, ValueError):
            _ax = 0.0

        _bucket = attack_totals.setdefault(
            _norm_team,
            {"goal": 0.0, "assist": 0.0},
        )
        _bucket["goal"] += _gx
        _bucket["assist"] += _ax

    attack_scales = {}
    for _team_key, _totals in attack_totals.items():
        _budget = max(0.0, float(current_team_xg_budget.get(_team_key, 0.0)))

        _goal_total = max(0.0, float(_totals.get("goal", 0.0)))
        _assist_total = max(0.0, float(_totals.get("assist", 0.0)))

        _goal_scale = (
            min(1.0, _budget / _goal_total)
            if _goal_total > 1e-9
            else 1.0
        )
        _assist_scale = (
            min(1.0, _budget / _assist_total)
            if _assist_total > 1e-9
            else 1.0
        )

        attack_scales[_team_key] = {
            "goal_scale": _goal_scale,
            "assist_scale": _assist_scale,
            "team_xg_budget": _budget,
            "raw_goal_total": _goal_total,
            "raw_assist_total": _assist_total,
        }

    # Apply the scales back to CURRENT-GW player components and xP only.
    for _idx, _row in df.iterrows():
        _norm_team = normalize_team_name(_row.get("team_name", ""))
        _scale_ctx = attack_scales.get(_norm_team)
        if not _scale_ctx:
            continue

        _goal_scale = float(_scale_ctx["goal_scale"])
        _assist_scale = float(_scale_ctx["assist_scale"])

        # If the team was already coherent, retain the player's exact output.
        if _goal_scale >= 0.999999 and _assist_scale >= 0.999999:
            _components_all = _safe_component_map(_row.get("xp_components_by_gw"))
            _components = _safe_component_map(_components_all.get(current_gw_key))
            if _components:
                _components["team_attack_xg_budget"] = round(
                    float(_scale_ctx["team_xg_budget"]), 4
                )
                _components["team_player_xg_sum_before_reconcile"] = round(
                    float(_scale_ctx["raw_goal_total"]), 4
                )
                _components["team_player_xa_sum_before_reconcile"] = round(
                    float(_scale_ctx["raw_assist_total"]), 4
                )
                _components["team_attack_goal_scale"] = 1.0
                _components["team_attack_assist_scale"] = 1.0
                _components["team_attack_budget_reconciled"] = False

                # Transparent xP audit fields: these must describe the SAME
                # goal/assist components that feed final xP. The Predictions
                # overlay reads these first, so never expose a pre-reconcile
                # event expectation beside a post-reconcile points component.
                _pos = str(_row.get("position", "") or "").upper()
                _goal_pts = {"FWD": 4.0, "MID": 5.0, "DEF": 6.0}.get(_pos, 0.0)
                if TRANSPARENT_COMPONENT_XP:
                    _components["attack_goal_expectation_final"] = round(
                        max(
                            0.0,
                            float(_components.get("goal", 0.0) or 0.0)
                            / _goal_pts,
                        ),
                        6,
                    ) if _goal_pts > 0.0 else 0.0
                    _components["attack_assist_expectation_final"] = round(
                        max(
                            0.0,
                            float(_components.get("assist", 0.0) or 0.0)
                            / 3.0,
                        ),
                        6,
                    ) if _pos != "GKP" else 0.0

                _components_all[current_gw_key] = _components
                df.at[_idx, "xp_components_by_gw"] = _components_all
            continue

        _components_all = _safe_component_map(_row.get("xp_components_by_gw"))
        _components = _safe_component_map(_components_all.get(current_gw_key))
        if not _components:
            continue

        _old_goal_component = float(_components.get("goal", 0.0) or 0.0)
        _old_assist_component = float(_components.get("assist", 0.0) or 0.0)
        _new_goal_component = _old_goal_component * _goal_scale
        _new_assist_component = _old_assist_component * _assist_scale

        _old_pre = float(_components.get("pre_multiplier_xp", 0.0) or 0.0)
        _new_pre = (
            _old_pre
            - _old_goal_component
            - _old_assist_component
            + _new_goal_component
            + _new_assist_component
        )

        _ped = float(_components.get("pedigree_multiplier", 1.0) or 1.0)
        _form = float(_components.get("form_multiplier", 1.0) or 1.0)
        _raw_quality = float(_components.get("attack_quality_multiplier_raw", _ped * _form) or (_ped * _form))
        _effective_attack_quality = float(_components.get("attack_quality_multiplier_effective", _raw_quality) or _raw_quality)
        _avail = float(_components.get("availability_multiplier", 1.0) or 1.0)

        _pos = str(_row.get("position", "") or "").upper()
        _ceiling = {
            "FWD": 10.5,
            "MID": 8.5,
            "DEF": 8.0,
            "GKP": 7.5,
        }.get(_pos, 8.5)

        # Rebuild xP with the same ordering as the intended model:
        # 1) establish team-budget share from RAW attacking quality;
        # 2) reconcile that share to the calibrated team xG ceiling;
        # 3) apply overlap damping only to the reconciled attacking portion.
        # Non-attacking components retain the original pedigree/form multiplier.
        _non_attack_pre = max(0.0, _new_pre - _new_goal_component - _new_assist_component)
        _attack_pre = max(0.0, _new_goal_component + _new_assist_component)
        _new_model_xp = (
            _non_attack_pre * _raw_quality
            + _attack_pre * _effective_attack_quality
        )
        _new_model_xp = min(_ceiling, max(0.0, _new_model_xp))
        _new_model_xp *= _avail
        _new_model_xp = max(0.0, _new_model_xp)

        if TRANSPARENT_COMPONENT_XP:
            # Team-xG reconciliation only changes goal/assist components. All
            # other FPL-rule components are already final. Preserve the explicit
            # player forecast-residual calibration component when re-summing.
            _residual_component = float(
                _components.get("forecast_residual_calibration", 0.0) or 0.0
            )
            _new_model_xp = min(
                _ceiling,
                max(0.0, _new_pre + _residual_component),
            )

        _components["goal"] = round(_new_goal_component, 4)
        _components["assist"] = round(_new_assist_component, 4)
        _components["pre_multiplier_xp"] = round(_new_pre, 4)
        _components["final_xp_before_player_calibration"] = round(_new_model_xp, 4)
        _components["team_attack_xg_budget"] = round(
            float(_scale_ctx["team_xg_budget"]), 4
        )
        _components["team_player_xg_sum_before_reconcile"] = round(
            float(_scale_ctx["raw_goal_total"]), 4
        )
        _components["team_player_xa_sum_before_reconcile"] = round(
            float(_scale_ctx["raw_assist_total"]), 4
        )
        _components["team_attack_goal_scale"] = round(_goal_scale, 4)
        _components["team_attack_assist_scale"] = round(_assist_scale, 4)
        _components["team_attack_budget_reconciled"] = True

        # Final event expectations are derived directly from the FINAL points
        # components. This guarantees, for example, that a MID displayed as
        # 0.560 xG also has exactly 0.560 × 5 = 2.80 goal xP.
        if TRANSPARENT_COMPONENT_XP:
            _goal_pts = {"FWD": 4.0, "MID": 5.0, "DEF": 6.0}.get(_pos, 0.0)
            _components["attack_goal_expectation_final"] = round(
                max(0.0, _new_goal_component / _goal_pts),
                6,
            ) if _goal_pts > 0.0 else 0.0
            _components["attack_assist_expectation_final"] = round(
                max(0.0, _new_assist_component / 3.0),
                6,
            ) if _pos != "GKP" else 0.0

        _components_all[current_gw_key] = _components
        df.at[_idx, "xp_components_by_gw"] = _components_all

        # Immediate display attacking expectations must describe the same
        # reconciled probabilities consumed by xP.
        try:
            if TRANSPARENT_COMPONENT_XP:
                _goal_pts = {"FWD": 4.0, "MID": 5.0, "DEF": 6.0}.get(_pos, 0.0)
                if _goal_pts > 0.0:
                    df.at[_idx, "predicted_xg"] = round(max(0.0, _new_goal_component / _goal_pts), 3)
                    df.at[_idx, "predicted_xa"] = round(max(0.0, _new_assist_component / 3.0), 3)
            else:
                df.at[_idx, "predicted_xg"] = round(
                    max(0.0, float(_row.get("predicted_xg", 0.0) or 0.0) * _goal_scale),
                    2,
                )
        except (TypeError, ValueError):
            pass
        if not TRANSPARENT_COMPONENT_XP:
            try:
                df.at[_idx, "predicted_xa"] = round(
                    max(0.0, float(_row.get("predicted_xa", 0.0) or 0.0) * _assist_scale),
                    2,
                )
            except (TypeError, ValueError):
                pass

        _gw_map = dict(_row.get("predicted_xp_by_gw", {}) or {})
        _gw_map[current_gw_key] = round(_new_model_xp, 2)
        df.at[_idx, "predicted_xp_by_gw"] = _gw_map
        df.at[_idx, "predicted_xP"] = round(_new_model_xp, 2)

        # Rebuild optimizer xP from the same reconciled player xP. MID/FWD pass
        # through unchanged; DEF/GKP retain their existing defensive-reliability
        # shrink toward appearance value.
        # In transparent-component mode, `appearance` is already the FINAL
        # current-GW appearance expectation and already includes availability.
        # Do not multiply by `_avail` a second time when rebuilding the defensive
        # decision floor after team-xG reconciliation.
        _appearance_floor = (
            float(_components.get("appearance", 0.0) or 0.0)
            * _ped
            * _form
            if TRANSPARENT_COMPONENT_XP
            else (
                float(_components.get("appearance", 0.0) or 0.0)
                * _ped
                * _form
                * _avail
            )
        )
        _reliability = float(_row.get("team_defensive_reliability", 1.0) or 1.0)
        _new_optimizer = risk_adjust_defensive_xp(
            round(_new_model_xp, 2),
            _appearance_floor,
            _reliability,
            _pos,
        )
        _opt_map = dict(_row.get("optimizer_xp_by_gw", {}) or {})
        _opt_map[current_gw_key] = round(max(0.0, _new_optimizer), 2)
        df.at[_idx, "optimizer_xp_by_gw"] = _opt_map
        df.at[_idx, "optimizer_xP"] = round(max(0.0, _new_optimizer), 2)

    df["predicted_points"] = df["predicted_xP"]

    availability_values = df.apply(get_player_availability, axis=1)
    df["availability_multiplier"] = availability_values.apply(lambda x: x[0])
    df["availability_label"] = availability_values.apply(lambda x: x[1])
    df["availability_chance"] = availability_values.apply(lambda x: x[2])


    # --------------------------------------------------------------------------
    # STEP 7 — BOUNDED POPULATION CALIBRATION
    # --------------------------------------------------------------------------
    # Applied after raw football-model outputs exist and before sorting/history/
    # export. Therefore the archive records exactly what downstream users saw.
    df = apply_bounded_player_calibration(
        df,
        player_model_calibration,
    )

    # Comparable-active-window decision calibration.  This does not overwrite
    # the event-component forecast or Dynamic FDR; it shrinks evidence from
    # established 60+ minute starts toward the existing fixture forecast.
    # In particular, matches before a signing/regular-role change are not
    # imputed as zero-point appearances.  The adjustment is bounded and its
    # authority increases only with genuine sample size.
    for _idx, _row in df.iterrows():
        _history = _row.get("current_season_history", [])
        if not isinstance(_history, list):
            continue
        _starts = sorted(
            (h for h in _history if isinstance(h, dict)
             and float(h.get("minutes", 0) or 0) >= 60),
            key=lambda h: int(h.get("round", 0) or 0),
        )
        if len(_starts) < 4:
            continue
        _recent = _starts[-6:]
        _observed = sum(float(h.get("total_points", 0) or 0) for h in _recent) / len(_recent)
        _authority = min(1.0, max(0.0, (len(_recent) - 2) / 4.0))
        _base_map = _row.get("predicted_xp_by_gw", {})
        _opt_map = _row.get("optimizer_xp_by_gw", {})
        if not isinstance(_base_map, dict) or not isinstance(_opt_map, dict):
            continue
        _new_map = dict(_opt_map)
        for _key, _base in _base_map.items():
            if _key not in _new_map:
                continue
            try:
                _forecast = max(0.0, float(_base or 0.0))
                _old = max(0.0, float(_new_map[_key] or 0.0))
            except (ValueError, TypeError):
                continue
            # Robust response to consistent returns; regression toward the
            # component forecast guards against brief finishing streaks.
            _gap = _observed - _forecast
            _bounded = max(-0.50, min(0.50, 0.16 * _authority * _gap))
            _new_map[_key] = round(max(0.0, _old + _bounded), 2)
        df.at[_idx, "optimizer_xp_by_gw"] = _new_map

    # --------------------------------------------------------------------------
    # FINAL PREDICTION CONTRACT — ONE PLAYER, ONE GW, ONE CANONICAL xP
    # --------------------------------------------------------------------------
    # `predicted_xp_by_gw` is the canonical football/FPL forecast. The top-level
    # `predicted_xP` and `predicted_points` fields are current-GW aliases only.
    # Likewise, `optimizer_xp_by_gw` is canonical for decision-only values and
    # `optimizer_xP` is only the current-GW alias.
    #
    # This synchronization happens after reconciliation + calibration and before
    # sorting/history/export, so every downstream page sees the exact same final
    # current-GW number and cannot drift between scalar and per-GW representations.
    current_gw_key = f"GW{start_gw}"

    for _idx, _row in df.iterrows():
        _pred_map = _row.get("predicted_xp_by_gw", {})
        if not isinstance(_pred_map, dict):
            _pred_map = {}
        else:
            _pred_map = dict(_pred_map)

        # Backward-compatible repair only: if an older/partial row lacks the
        # current-GW map entry, seed it from the existing scalar once.
        if current_gw_key not in _pred_map:
            try:
                _pred_map[current_gw_key] = round(
                    max(0.0, float(_row.get("predicted_xP", 0.0) or 0.0)),
                    2,
                )
            except (TypeError, ValueError):
                _pred_map[current_gw_key] = 0.0

        try:
            _canonical_pred_xp = round(
                max(0.0, float(_pred_map[current_gw_key] or 0.0)),
                2,
            )
        except (TypeError, ValueError):
            _canonical_pred_xp = 0.0
            _pred_map[current_gw_key] = 0.0

        df.at[_idx, "predicted_xp_by_gw"] = _pred_map
        df.at[_idx, "predicted_xP"] = _canonical_pred_xp
        df.at[_idx, "predicted_points"] = _canonical_pred_xp

        _opt_map = _row.get("optimizer_xp_by_gw", {})
        if not isinstance(_opt_map, dict):
            _opt_map = {}
        else:
            _opt_map = dict(_opt_map)

        if current_gw_key not in _opt_map:
            _fallback_opt = _row.get("optimizer_xP", _canonical_pred_xp)
            try:
                _opt_map[current_gw_key] = round(
                    max(0.0, float(_fallback_opt or 0.0)),
                    2,
                )
            except (TypeError, ValueError):
                _opt_map[current_gw_key] = _canonical_pred_xp

        try:
            _canonical_opt_xp = round(
                max(0.0, float(_opt_map[current_gw_key] or 0.0)),
                2,
            )
        except (TypeError, ValueError):
            _canonical_opt_xp = _canonical_pred_xp
            _opt_map[current_gw_key] = _canonical_opt_xp

        df.at[_idx, "optimizer_xp_by_gw"] = _opt_map
        df.at[_idx, "optimizer_xP"] = _canonical_opt_xp

    # Internal matching objects are not written to the public predictions JSON.
    df = df.drop(
        columns=["_preseason_entry", "_past_entry"],
        errors="ignore"
    )

    predictions_df = df.sort_values(
        by=["predicted_xP", "total_points", "ict_index"],
        ascending=[False, False, False],
    )

    # --------------------------------------------------------------------------
    # [KEYWORD: ARCHIVE_CURRENT_GW_PLAYER_PREDICTIONS]
    #
    # Archive the complete current-GW model opinion after successful publication.
    # This does not alter predictions_df or any model coefficient.
    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    # [KEYWORD: ATOMIC_PREDICTION_PUBLICATION]
    # Write a complete replacement before publishing it. A failed/locked write
    # must leave the previous valid page input intact and must not advance the
    # prediction history ahead of the publicly available forecast.
    # --------------------------------------------------------------------------
    from pathlib import Path
    output_path = Path("fpl_predictions_latest.json")
    _atomic_write_text(output_path, predictions_df.to_json(orient="records", indent=2))
    archive_player_predictions(predictions_df, start_gw)

    print(
        f"[Success] Generated predictions for {len(predictions_df)} players "
        f"across GWs {target_gws}."
    )
    return predictions_df


if __name__ == "__main__":
    generate_predictions(start_gw=None, max_horizon=None)
