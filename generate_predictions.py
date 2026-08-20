import os
import json
import unicodedata
import numpy as np
import pandas as pd
from scipy.stats import poisson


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
    """
    Dynamically determines the next upcoming/current Gameweek.

    Priority:
    1. `upcoming_fixtures` inside fpl_features.json.
       fetch_fpl_data.py builds this from the official FPL future-fixtures feed.
       Therefore, once GW1 is complete, the minimum key naturally becomes GW2.
    2. Explicit next_gameweek/event/gameweek fields in fpl_features.json.
    3. fpl_fixture_predictions.json only as a fallback.
    4. default_gw.

    This prevents a season-long fixture prediction file from keeping the player
    model permanently stuck on GW1.
    """
    if os.path.exists("fpl_features.json"):
        try:
            feat_df = pd.read_json("fpl_features.json")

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

            for gw_col in ["next_gameweek", "event", "gameweek"]:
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
# Once 26/27 begins, live-season weight grows linearly to 100% at 900 minutes.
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
    Blends 25/26, preseason and live 26/27 per-90 attacking rates.

    Returning PL player:
      - 25/26 remains the main prior.
      - preseason receives a sample-aware 10-35% of the non-live prior.

    New signing / promoted player with no meaningful 25/26 PL history:
      - preseason is the full prior source.
      - its attacking rates have already been heavily regressed toward a
        positional baseline by derive_preseason_rates().

    Live 26/27:
      - current-season weight rises linearly to 100% at 900 minutes.
    """
    minutes_26_27 = max(
        0.0,
        float(minutes_26_27 or 0.0),
    )

    if has_current:
        w_current = min(
            1.0,
            minutes_26_27 / 900.0,
        )
    else:
        w_current = 0.0

    w_remaining = 1.0 - w_current

    if has_past and has_preseason:
        preseason_share = get_preseason_share(
            preseason_minutes
        )

        w_preseason = (
            w_remaining
            * preseason_share
        )

        w_past = (
            w_remaining
            * (1.0 - preseason_share)
        )

    elif has_past:
        w_past = w_remaining
        w_preseason = 0.0

    elif has_preseason:
        # No PL history: preseason is the only prior stream.
        w_past = 0.0
        w_preseason = w_remaining

    else:
        w_past = 0.0
        w_preseason = 0.0

    total_weight = (
        w_current
        + w_past
        + w_preseason
    )

    if total_weight <= 0:
        return 0.0

    return (
        (float(metric_current) * w_current)
        + (float(metric_past) * w_past)
        + (float(metric_preseason) * w_preseason)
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
def build_live_history_profile(history):
    empty = {
        "matches": 0,
        "minutes": 0.0,
        "recent_minutes": 0.0,
        "recent_xg90": 0.0,
        "recent_xa90": 0.0,
        "recent_bps90": 0.0,
        "recent_bonus90": 0.0,
        "recent_yellow90": 0.0,
        "recent_red90": 0.0,
        "recent_xgc90": 0.0,
        "recent_saves90": 0.0,
    }
    if not isinstance(history, list) or not history:
        return empty

    valid = []
    for m in history:
        if not isinstance(m, dict):
            continue
        try:
            rnd = int(m.get("round", 0) or 0)
        except (TypeError, ValueError):
            rnd = 0
        try:
            mins = max(0.0, float(m.get("minutes", 0.0) or 0.0))
        except (TypeError, ValueError):
            mins = 0.0
        if mins > 0:
            valid.append((rnd, mins, m))

    if not valid:
        return empty

    valid.sort(key=lambda x: x[0])
    recent = valid[-5:]
    weights = np.arange(1.0, len(recent) + 1.0)

    weighted_minutes = sum(
        w * mins for w, (_, mins, _) in zip(weights, recent)
    )
    recent_minutes = weighted_minutes / max(float(weights.sum()), 1.0)

    def weighted_per90(field):
        num = 0.0
        den = 0.0
        for w, (_, mins, m) in zip(weights, recent):
            try:
                value = max(0.0, float(m.get(field, 0.0) or 0.0))
            except (TypeError, ValueError):
                value = 0.0
            num += w * value
            den += w * mins
        return (num / den) * 90.0 if den > 0 else 0.0

    return {
        "matches": len(valid),
        "minutes": sum(x[1] for x in valid),
        "recent_minutes": max(0.0, min(90.0, recent_minutes)),
        "recent_xg90": weighted_per90("expected_goals"),
        "recent_xa90": weighted_per90("expected_assists"),
        "recent_bps90": weighted_per90("bps"),
        "recent_bonus90": weighted_per90("bonus"),
        "recent_yellow90": weighted_per90("yellow_cards"),
        "recent_red90": weighted_per90("red_cards"),
        "recent_xgc90": weighted_per90("expected_goals_conceded"),
        "recent_saves90": weighted_per90("saves"),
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
    fdr_int = int(round(float(fdr)))
    fdr_int = max(1, min(5, fdr_int))

    fdr_table = {1: 1.35, 2: 1.15, 3: 1.00, 4: 0.65, 5: 0.50}
    multiplier = fdr_table[fdr_int]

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
    After ~8 live matches, reliability converges toward 1.00.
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

        live_share = min(1.0, float(info["live_matches"]) / 8.0)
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
def build_team_historical_defensive_quality(team_venue_stats, team_defensive_reliability):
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

        result[team] = {
            "quality_index": max(0.10, min(1.00, quality)),
            "cs_rate": max(0.05, min(0.65, float(stats.get("cs_rate", league_cs) or league_cs))),
            "home_cs_rate": max(0.05, min(0.70, float(stats.get("home_cs_rate", league_cs) or league_cs))),
            "away_cs_rate": max(0.04, min(0.65, float(stats.get("away_cs_rate", league_cs) or league_cs))),
            "gc_per_match": max(0.45, min(2.80, float(stats.get("gc_per_match", league_gc) or league_gc))),
            "home_gc_per_match": max(0.40, min(2.80, float(stats.get("home_gc_per_match", league_gc) or league_gc))),
            "away_gc_per_match": max(0.45, min(3.00, float(stats.get("away_gc_per_match", league_gc) or league_gc))),
            "reliability": reliability,
            "matches": matches,
        }

    return result


def blend_future_clean_sheet_probability(
    heuristic_cs_prob,
    team_defensive_prior,
    is_home,
    opponent_fdr,
):
    """
    Blend future-GW fixture difficulty with real historical team defence.

    The calibrated immediate fixture is never passed through this function.
    """
    if not isinstance(team_defensive_prior, dict):
        return max(0.05, min(0.70, float(heuristic_cs_prob)))

    historical_cs = float(
        team_defensive_prior.get(
            "home_cs_rate" if is_home else "away_cs_rate",
            team_defensive_prior.get("cs_rate", heuristic_cs_prob),
        )
        or heuristic_cs_prob
    )
    reliability = max(
        0.65,
        min(1.0, float(team_defensive_prior.get("reliability", 0.65) or 0.65)),
    )

    # Historical defence is a strong long-horizon prior, while opponent FDR
    # remains the fixture-specific signal.
    hist_weight = 0.55 * reliability
    fixture_weight = 1.0 - hist_weight

    blended = (
        hist_weight * historical_cs
        + fixture_weight * float(heuristic_cs_prob)
    )

    # Small universal opponent-quality refinement.
    opp_adjust = 1.0 + ((float(opponent_fdr) - 3.0) * 0.04)
    blended *= opp_adjust

    return max(0.05, min(0.70, blended))


def expected_future_goals_conceded(team_defensive_prior, is_home, opponent_fdr):
    """
    Expected goals conceded for uncalibrated future fixtures.

    Uses historical team defence plus opponent difficulty. This replaces the old
    generic (1-CS)*0.5 deduction approximation for DEF/GKP.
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

    # Harder opponent (higher FDR) -> more expected goals conceded.
    opp_mult = {
        1: 0.76,
        2: 0.88,
        3: 1.00,
        4: 1.16,
        5: 1.34,
    }.get(int(round(max(1.0, min(5.0, float(opponent_fdr))))), 1.0)

    return max(0.35, min(3.20, base_gc * opp_mult))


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


def generate_predictions(start_gw=None, max_horizon=None):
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

    # Real long-term team defensive prior. This is used only for future
    # uncalibrated fixtures; GW1 market-calibrated CS remains authoritative.
    team_historical_defensive_quality = build_team_historical_defensive_quality(
        team_venue_stats,
        team_defensive_reliability,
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

                # Fixture attack context compares the calibrated team xG with
                # that club's own venue scoring baseline. This lets the player
                # model react to the new market-informed fixture xG without
                # replacing long-run player quality.
                home_attack_context = max(
                    0.72,
                    min(
                        1.35,
                        h_xg / max(float(h_stats.get("home_att", 1.35)), 0.50),
                    ),
                )
                away_attack_context = max(
                    0.72,
                    min(
                        1.35,
                        a_xg / max(float(a_stats.get("away_att", 1.10)), 0.50),
                    ),
                )

                gw_start_fixture_lookup[norm_h] = {
                    "cs_prob": home_cs_prob,
                    "expected_xg": h_xg,
                    "opponent_xg": a_xg,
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
    def calculate_horizon_metrics(row):
        pos = str(row.get("position", "MID")).upper()
        team_name = str(row.get("team_name", ""))
        norm_team = normalize_team_name(team_name)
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

        # Near-term availability applies only to the immediate upcoming GW.
        current_availability_mult, availability_label, availability_chance = (
            get_player_availability(row)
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
                + history_profile["recent_xg90"] * recent_rate_weight
            )
            current_xa_90 = (
                current_xa_90 * (1.0 - recent_rate_weight)
                + history_profile["recent_xa90"] * recent_rate_weight
            )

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
            min_confidence = prior_role_confidence

        else:
            current_minutes_confidence = min(
                1.0,
                minutes_26_27 / 2700.0
            )
            current_starts_confidence = min(
                1.0,
                starts_26_27 / 30.0
            )

            live_role_confidence = (
                0.75 * current_starts_confidence
                + 0.25 * current_minutes_confidence
            )

            # Live 26/27 availability evidence gains authority over ~900 minutes,
            # matching the attacking-rate blend's transition horizon.
            live_role_weight = min(
                1.0,
                minutes_26_27 / 900.0
            )

            min_confidence = (
                prior_role_confidence * (1.0 - live_role_weight)
                + live_role_confidence * live_role_weight
            )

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

        # Expected minutes: live match minutes gradually refine the role prior.
        # Early GWs remain strongly regressed to historical/preseason role.
        prior_expected_minutes = 90.0 * min_confidence
        expected_minutes = prior_expected_minutes
        if has_current_data and history_profile["matches"] > 0:
            minutes_reliability = min(
                0.70,
                0.70
                * min(1.0, history_profile["matches"] / 5.0)
                * min(1.0, history_profile["minutes"] / 360.0),
            )
            expected_minutes = (
                prior_expected_minutes * (1.0 - minutes_reliability)
                + history_profile["recent_minutes"] * minutes_reliability
            )
            min_confidence = max(
                0.0,
                min(1.0, expected_minutes / 90.0)
            )

        base_xg_90 = blended_xg_90 * min_confidence
        base_xa_90 = blended_xa_90 * min_confidence

        # ----------------------------------------------------------------------
        # [KEYWORD: RAW_DC_METRICS]
        # Restored from the last stable xDC/DC-per-90 implementation.
        #
        # Small samples are regressed toward a sensible baseline before being
        # displayed or passed into tactical xDC. This prevents 1 defensive
        # action in 1 minute from becoming 90 DC/90.
        # ----------------------------------------------------------------------
        defcon_total = float(row.get('defcon', 0.0) or 0.0)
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

        # For GW1, use last-season starts as the xDC sample credibility.
        # For later GWs, current-season starts gradually take over.
        if start_gw <= 1:
            credibility_starts = past_starts if has_past_data else 0.0
        else:
            credibility_starts = starts_26_27

        sample_credibility = min(
            1.0,
            credibility_starts / 28.0
        )

        regressed_base_xdc = (
            raw_dc_per_90 * sample_credibility
            + role_baseline * (1.0 - sample_credibility)
        )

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
        # - Maximum final effect is +/-8%.
        # - Influence ramps to full strength over 450 live minutes.
        # - A single early haul/blank therefore cannot dominate the model.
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

            if has_past_data:
                estimated_past_apps = max(
                    1.0,
                    past_starts,
                    past_minutes / 90.0,
                )

                prior_ppm = max(
                    1.0,
                    past_total_points
                    / estimated_past_apps,
                )

            else:
                # Conservative prior for new/promoted PL players.
                prior_ppm = {
                    "GKP": 3.5,
                    "DEF": 3.5,
                    "MID": 4.0,
                    "FWD": 4.0,
                }.get(
                    pos,
                    4.0,
                )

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

            live_form_weight = min(
                1.0,
                minutes_26_27 / 450.0,
            )

            form_multiplier = (
                1.0
                + (
                    bounded_form_signal
                    * 0.08
                    * live_form_weight
                )
            )

        else:
            form_multiplier = 1.0

        # Immediate-GW audit values populated inside the horizon loop.
        immediate_dc_xp = 0.0
        immediate_fixture_cs_prob = 0.0
        immediate_fixture_team_xg = 0.0
        immediate_fixture_opponent_xg = 0.0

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

            player_fdr = float(
                player_fix.get(
                    "team_fdr",
                    player_fix.get("fdr", row.get("team_fdr", row.get("fdr", 3.0)))
                )
            )
            player_team_fdr = float(
                player_fix.get(
                    "opponent_fdr",
                    row.get("opponent_fdr", 3.0) or 3.0
                )
            )

            # Structural quality of the PLAYER'S OWN TEAM.
            # This is exported for decision-making only; raw xP is unchanged.
            own_team_strength = max(1.0, min(5.0, float(player_team_fdr)))
            defensive_team_strength_by_gw[gw_key] = round(own_team_strength, 2)

            if "(h)" in player_team_display.lower():
                player_is_home = True
            elif "(a)" in player_team_display.lower():
                player_is_home = False
            else:
                player_is_home = None

            calibrated_fixture = False
            fixture_team_xg = None
            fixture_opponent_xg = None
            fixture_attack_context = 1.0

            if gw == start_gw and norm_team in gw_start_fixture_lookup:
                ctx = gw_start_fixture_lookup[norm_team]

                # Authoritative final fixture-model CS probability.
                cs_prob = float(ctx["cs_prob"])
                calibrated_fixture = bool(ctx.get("calibrated_fixture", False))
                fixture_team_xg = ctx.get("expected_xg")
                fixture_opponent_xg = ctx.get("opponent_xg")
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

                heuristic_cs_prob = max(
                    0.10,
                    min(
                        0.60,
                        0.30 + ((opp_fdr - team_fdr) * 0.05)
                    )
                )

                cs_prob = blend_future_clean_sheet_probability(
                    heuristic_cs_prob,
                    historical_defensive_prior,
                    is_home,
                    opp_fdr,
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
                # Future CS already blends fixture FDR with historical team
                # defensive quality. Apply only the small official-strength
                # refinement when real official team strength is available.
                cs_strength_mult = get_opponent_strength_multiplier(
                    player_fix,
                    side="attack",
                )
                cs_prob = max(0.05, min(0.70, cs_prob * cs_strength_mult))

            # ------------------------------------------------------------------
            # [KEYWORD: TACTICAL_XDC_POSSESSION_FACTOR]
            # ------------------------------------------------------------------
            possession_factor = (
                50.0 / max(30.0, expected_possession)
            ) ** 0.65

            predicted_xdc = (
                regressed_base_xdc
                * possession_factor
                * opp_dc_conceded_mult
                * start_penalty
            )

            predicted_saves = (
                raw_saves_per_90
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
            if calibrated_fixture and fixture_opponent_xg is not None:
                goals_conceded_penalty = (
                    expected_goals_conceded_penalty(fixture_opponent_xg)
                    * min_confidence
                )
            else:
                future_opp_xg = expected_future_goals_conceded(
                    historical_defensive_prior,
                    is_home,
                    opp_fdr,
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
                        * (1.0 if calibrated_fixture else fdr_multiplier)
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
                        * (1.0 if calibrated_fixture else fdr_multiplier)
                    )
                    + ((predicted_saves / 3.0) * min_confidence)
                    - discipline_penalty
                    - goals_conceded_penalty
                )
                ceiling_limit = 7.5

            # Long-term pedigree remains the main quality adjustment.
            # Live form is deliberately capped and sample-size weighted.
            model_xp = (
                match_event_xp
                * pedigree_multiplier
                * form_multiplier
            )

            capped_model_xp = min(
                model_xp,
                ceiling_limit,
            )

            if gw == start_gw:
                capped_model_xp *= current_availability_mult

            if gw == start_gw:
                immediate_fixture_cs_prob = float(cs_prob)
                immediate_fixture_team_xg = float(fixture_team_xg or 0.0)
                immediate_fixture_opponent_xg = float(fixture_opponent_xg or 0.0)

            gw_final_xp = round(max(0.0, capped_model_xp), 2)
            gw_xp_map[gw_key] = gw_final_xp

            optimizer_xp = risk_adjust_defensive_xp(
                gw_final_xp,
                appearance_xp
                * pedigree_multiplier
                * form_multiplier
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
            primary_fdr_mult = primary_base_fdr_mult

        primary_possession_factor = (
            50.0 / max(30.0, primary_possession)
        ) ** 0.65

        final_primary_xdc = (
            regressed_base_xdc
            * primary_possession_factor
            * primary_opp_dc_mult
            * start_penalty
        )

        return pd.Series(
            [
                immediate_xp,
                gw_xp_map,
                round(
                    base_xg_90
                    * primary_fdr_mult
                    * pedigree_multiplier
                    * form_multiplier
                    * current_availability_mult,
                    2
                ),
                round(
                    base_xa_90
                    * primary_fdr_mult
                    * pedigree_multiplier
                    * form_multiplier
                    * current_availability_mult,
                    2
                ),
                round(raw_dc_per_90, 2),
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
                round(history_profile["recent_xg90"], 3),
                round(history_profile["recent_xa90"], 3),
                round(immediate_fixture_cs_prob * 100.0, 2),
                round(immediate_fixture_team_xg, 3),
                round(immediate_fixture_opponent_xg, 3),
                round(immediate_optimizer_xp, 2),
                optimizer_gw_xp_map,
                round(defensive_reliability, 3),
                round(
                    defensive_team_strength_by_gw.get(f"GW{start_gw}", 3.0),
                    2,
                ),
                defensive_team_strength_by_gw,
                round(float(historical_defensive_prior.get("quality_index", 0.35)), 3),
                round(float(historical_defensive_prior.get("cs_rate", 0.25)) * 100.0, 2),
                round(float(historical_defensive_prior.get("gc_per_match", 1.45)), 3),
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
            "predicted_dc_per_90",
            "predicted_xDC",
            "predicted_dc_xP",
            "predicted_saves_per_90",
            "expected_minutes",
            "recent_xg_per_90",
            "recent_xa_per_90",
            "fixture_cs_prob",
            "fixture_team_xg",
            "fixture_opponent_xg",
            "optimizer_xP",
            "optimizer_xp_by_gw",
            "team_defensive_reliability",
            "team_defensive_strength",
            "defensive_team_strength_by_gw",
            "team_defensive_quality_index",
            "historical_team_cs_rate",
            "historical_team_gc_per_match",
        ]
    ] = df.apply(calculate_horizon_metrics, axis=1)

    df["predicted_points"] = df["predicted_xP"]

    availability_values = df.apply(get_player_availability, axis=1)
    df["availability_multiplier"] = availability_values.apply(lambda x: x[0])
    df["availability_label"] = availability_values.apply(lambda x: x[1])
    df["availability_chance"] = availability_values.apply(lambda x: x[2])

    # Internal matching objects are not written to the public predictions JSON.
    df = df.drop(
        columns=["_preseason_entry", "_past_entry"],
        errors="ignore"
    )

    predictions_df = df.sort_values(
        by=["predicted_xP", "total_points", "ict_index"],
        ascending=[False, False, False],
    )

    predictions_df.to_json(
        "fpl_predictions_latest.json",
        orient="records",
        indent=2
    )

    print(
        f"[Success] Generated predictions for {len(predictions_df)} players "
        f"across GWs {target_gws}."
    )
    return predictions_df


if __name__ == "__main__":
    generate_predictions(start_gw=None, max_horizon=None)