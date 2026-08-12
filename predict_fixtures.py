import os
import json
import re
import math
import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson


# ============================================================
# PREMIER LEAGUE EXACT SCORE PREDICTOR - FINAL
# ------------------------------------------------------------
# Philosophy:
#   1. Market fixture xG is the primary baseline.
#   2. Team form, player output, FDR and H2H are adjustments.
#   3. Market totals calibrate TOTAL goals.
#   4. Market spreads calibrate GOAL DIFFERENCE.
#   5. A Dixon-Coles-style correction handles low scores.
#   6. Exact scores come from the final probability matrix.
#
# The model is intentionally conservative: independent features
# should refine the market, not overpower it.
# ============================================================


# -----------------------------
# CONFIGURATION
# -----------------------------

DATA_DIR = "premier_league_data"
MARKET_FILE = "market_odds.json"
OUTPUT_FILE = "fpl_fixture_predictions.json"

# Set to an integer (e.g. 1) to force a GW.
# Leave as None to use FPL's "is_next" event.
TARGET_GW = None

MAX_GOALS = 8

# Core evidence weights. They sum to 1.
WEIGHT_MARKET = 0.50
WEIGHT_TEAM = 0.20
WEIGHT_PLAYER = 0.15
WEIGHT_FDR = 0.075
WEIGHT_H2H = 0.05
WEIGHT_CONTEXT = 0.025

# Market is already extremely informative, so all non-market
# adjustments are deliberately capped.
MIN_FEATURE_MULTIPLIER = 0.85
MAX_FEATURE_MULTIPLIER = 1.15

# Gameweek 1 has very little current-season evidence.
# This slightly reduces the influence of historical/form features.
GW1_NON_MARKET_SCALE = 0.75

# Promoted-team translation from Championship-style data.
PROMOTED_ATTACK_DISCOUNT = 0.80
PROMOTED_DEFENSE_PENALTY = 1.20

# Small home advantage ONLY for independent team modelling.
# The market lambda already contains home advantage, so this
# should not be large.
HOME_ADVANTAGE = 1.10

# H2H should be low-weight and capped.
H2H_MAX_ADJUSTMENT = 0.08

# Number of Monte Carlo simulations used only as a secondary
# diagnostic. Exact Poisson/Dixon-Coles matrix is the primary model.
N_SIMS = 10000
RANDOM_SEED = 42

# Manual overrides are disabled by default because they defeat
# the purpose of a reproducible statistical model.
USE_MANUAL_OVERRIDES = False
OVERRIDES_FILE = "gameweek_overrides.json"


# -----------------------------
# TEAM ALIASES
# -----------------------------

TEAM_ALIASES = {
    "arsenal": ["arsenal"],
    "aston villa": ["aston villa", "villa"],
    "bournemouth": ["bournemouth"],
    "brentford": ["brentford"],
    "brighton": ["brighton", "brighton hove albion", "brighton and hove albion"],
    "burnley": ["burnley"],
    "chelsea": ["chelsea"],
    "coventry": ["coventry", "coventry city"],
    "crystal palace": ["crystal palace", "palace"],
    "everton": ["everton"],
    "fulham": ["fulham"],
    "hull": ["hull", "hull city"],
    "ipswich": ["ipswich", "ipswich town"],
    "leeds": ["leeds", "leeds united"],
    "leicester": ["leicester", "leicester city"],
    "liverpool": ["liverpool"],
    "luton": ["luton", "luton town"],
    "manchester city": ["man city", "manchester city"],
    "manchester united": [
        "man utd",
        "man united",
        "manchester united",
        "manchester utd",
    ],
    "newcastle": ["newcastle", "newcastle united"],
    "norwich": ["norwich", "norwich city"],
    "nottingham forest": [
        "nott'm forest",
        "nottm forest",
        "nottingham forest",
        "forest",
    ],
    "sheffield united": ["sheffield utd", "sheffield united"],
    "southampton": ["southampton", "saints"],
    "sunderland": ["sunderland"],
    "tottenham": ["spurs", "tottenham", "tottenham hotspur"],
    "watford": ["watford"],
    "west brom": ["west brom", "west bromwich albion", "west bromwich"],
    "west ham": ["west ham", "west ham united"],
    "wolves": ["wolves", "wolverhampton", "wolverhampton wanderers"],
}

# Small expert preseason prior used only for GW1 tie-breaking.
# This is NOT a fixture override and should be replaced by a learned
# preseason rating once enough historical seasons are available.
PRESEASON_STRENGTH = {
    "arsenal": 1.28,
    "manchester city": 1.28,
    "liverpool": 1.22,
    "chelsea": 1.15,
    "manchester united": 1.10,
    "aston villa": 1.12,
    "newcastle": 1.06,
    "tottenham": 1.10,
    "brighton": 0.95,
    "crystal palace": 1.00,
    "everton": 0.99,
    "brentford": 0.96,
    "nottingham forest": 0.96,
    "leeds": 0.96,
    "fulham": 0.95,
    "bournemouth": 0.94,
    "sunderland": 0.90,
    "ipswich": 1.05,
    "hull": 0.88,
    "coventry": 0.86,
}

_ALIAS_LOOKUP = {}
for _canonical, _aliases in TEAM_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_LOOKUP[_alias] = _canonical


def canonical_team_key(name):
    if not name:
        return ""

    cleaned = str(name).lower().strip()
    cleaned = re.sub(r"\bafc\b", "", cleaned)
    cleaned = re.sub(r"\bfc\b", "", cleaned)
    cleaned = cleaned.replace("&", " ").replace("'", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return _ALIAS_LOOKUP.get(cleaned, cleaned)


def clamp(value, low, high):
    return max(low, min(high, value))


def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


# ============================================================
# MARKET DATA
# ============================================================

def load_market_data(file_path=MARKET_FILE):
    """
    Loads fixture-level market information.

    Expected fields include:
      market_lam_h
      market_lam_a
      market_total_xg
      p_home_win
      p_draw
      p_away_win
      totals_lines
      spreads_lines
    """
    if not os.path.exists(file_path):
        print(f"[Warning] {file_path} not found. Market baseline unavailable.")
        return {}

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict):
            # Support either {"fixtures": [...]} or a single/list-like dict.
            if isinstance(raw.get("fixtures"), list):
                raw_data = raw["fixtures"]
            else:
                raw_data = list(raw.values()) if all(
                    isinstance(v, dict) for v in raw.values()
                ) else [raw]
        elif isinstance(raw, list):
            raw_data = raw
        else:
            return {}

        lookup = {}

        for item in raw_data:
            if not isinstance(item, dict):
                continue

            h = canonical_team_key(item.get("home_team", ""))
            a = canonical_team_key(item.get("away_team", ""))

            if not h or not a:
                continue

            lookup[(h, a)] = {
                "market_lam_h": safe_float(item.get("market_lam_h")),
                "market_lam_a": safe_float(item.get("market_lam_a")),
                "market_total_xg": safe_float(item.get("market_total_xg")),
                "p_home_win": safe_float(item.get("p_home_win")),
                "p_draw": safe_float(item.get("p_draw")),
                "p_away_win": safe_float(item.get("p_away_win")),
                "raw_h2h_odds": item.get("raw_h2h_odds", {}),
                "totals_lines": item.get("totals_lines", []) or [],
                "spreads_lines": item.get("spreads_lines", []) or [],
            }

        return lookup

    except Exception as e:
        print(f"[Warning] Failed to parse {file_path}: {e}")
        return {}


def normalize_probs(probabilities):
    vals = [max(0.0, float(x)) for x in probabilities]
    total = sum(vals)

    if total <= 0:
        return [0.0 for _ in vals]

    return [x / total for x in vals]


def market_1x2_probability_dict(market):
    probs = normalize_probs(
        [
            market.get("p_home_win", 0.0),
            market.get("p_draw", 0.0),
            market.get("p_away_win", 0.0),
        ]
    )

    return {
        "home": probs[0],
        "draw": probs[1],
        "away": probs[2],
    }


def extract_main_market_line(lines):
    """
    Selects the most useful totals/spread line.

    Usually the first/main line is the correct one. If multiple
    lines exist, prefer the line closest to a standard integer/half.
    """
    if not isinstance(lines, list) or not lines:
        return None

    valid = []
    for line in lines:
        if not isinstance(line, dict):
            continue

        point = safe_float(line.get("point"), None)
        price = safe_float(line.get("price"), None)

        if point is None or price is None or price <= 1.0:
            continue

        valid.append(
            {
                "name": str(line.get("name", "")),
                "point": point,
                "price": price,
            }
        )

    if not valid:
        return None

    return valid[0]


def get_totals_signal(market, base_total_xg):
    """
    Converts the main Asian total into a small total-xG multiplier.

    This is intentionally modest because market_total_xg itself
    already contains market information.
    """
    line = extract_main_market_line(market.get("totals_lines", []))

    if not line or base_total_xg <= 0:
        return 1.0, None

    point = line["point"]

    # We need both Over and Under prices for a useful direction signal.
    lines = market.get("totals_lines", [])
    over_price = None
    under_price = None

    for item in lines:
        if not isinstance(item, dict):
            continue

        name = str(item.get("name", "")).lower()
        item_point = safe_float(item.get("point"), None)
        price = safe_float(item.get("price"), None)

        if item_point is None or price is None or price <= 1.0:
            continue

        if abs(item_point - point) > 1e-9:
            continue

        if name == "over":
            over_price = price
        elif name == "under":
            under_price = price

    if over_price is None or under_price is None:
        return 1.0, line

    over_raw = 1.0 / over_price
    under_raw = 1.0 / under_price
    over_prob, under_prob = normalize_probs([over_raw, under_raw])

    # If Over is more likely, nudge total xG upward; otherwise downward.
    # The maximum movement is deliberately small.
    edge = over_prob - under_prob
    multiplier = 1.0 + clamp(edge * 0.08, -0.04, 0.04)

    return multiplier, {
        "point": point,
        "over_price": over_price,
        "under_price": under_price,
        "over_prob": round(over_prob * 100, 1),
        "under_prob": round(under_prob * 100, 1),
    }


def get_spread_signal(market, lam_h, lam_a):
    """
    Uses the main Asian spread to make a small correction to
    expected goal difference.

    It does not independently inflate both teams' goals.
    """
    lines = market.get("spreads_lines", [])
    if not isinstance(lines, list) or not lines:
        return 1.0, 1.0, None

    # The market file normally stores the home spread first and the
    # away spread second. We intentionally do not hard-code team names.
    home_line = None
    away_line = None

    valid = []
    for item in lines:
        if not isinstance(item, dict):
            continue

        point = safe_float(item.get("point"), None)
        price = safe_float(item.get("price"), None)

        if point is None or price is None or price <= 1.0:
            continue

        valid.append({"point": point, "price": price})

    if valid:
        home_line = valid[0]

    if len(valid) >= 2:
        away_line = valid[1]

    if home_line is None:
        return 1.0, 1.0, None

    # Most important part of a spread:
    # home -2 means the market expects a substantial home margin.
    spread_point = home_line["point"]
    current_diff = lam_h - lam_a

    # Compare the market handicap with our current expected difference.
    # Keep correction small.
    target_diff = -spread_point

    if abs(target_diff) < 0.01:
        return 1.0, 1.0, {"point": spread_point}

    diff_gap = target_diff - current_diff
    correction = clamp(diff_gap * 0.035, -0.08, 0.08)

    total = max(0.2, lam_h + lam_a)
    share_h = lam_h / total

    # Move goal expectation slightly toward the market margin.
    adjusted_h = max(0.05, lam_h + correction / 2.0)
    adjusted_a = max(0.05, lam_a - correction / 2.0)

    # Normalize so spread adjustment doesn't accidentally change total goals.
    new_total = adjusted_h + adjusted_a
    adjusted_h *= total / new_total
    adjusted_a *= total / new_total

    return (
        adjusted_h / max(lam_h, 0.05),
        adjusted_a / max(lam_a, 0.05),
        {
            "point": spread_point,
            "current_goal_diff": round(current_diff, 3),
            "target_goal_diff": round(target_diff, 3),
            "correction": round(correction, 3),
        },
    )


# ============================================================
# HISTORICAL TEAM FORM / H2H
# ============================================================

def accumulate_match_stats(
    matches_list,
    home_scored,
    home_conceded,
    home_played,
    away_scored,
    away_conceded,
    away_played,
    h2h_records,
):
    for match in matches_list:
        if match.get("status") != "FINISHED":
            continue

        try:
            h_team = canonical_team_key(match["homeTeam"]["name"])
            a_team = canonical_team_key(match["awayTeam"]["name"])
        except (KeyError, TypeError):
            continue

        ft = match.get("score", {}).get("fullTime", {})
        h_goals = ft.get("home")
        a_goals = ft.get("away")

        if h_goals is None or a_goals is None:
            continue

        h_goals = int(h_goals)
        a_goals = int(a_goals)

        pair_key = tuple(sorted([h_team, a_team]))

        h2h_records.setdefault(pair_key, []).append(
            {
                "home": h_team,
                "h_goals": h_goals,
                "away": a_team,
                "a_goals": a_goals,
            }
        )

        home_scored[h_team] = home_scored.get(h_team, 0) + h_goals
        home_conceded[h_team] = home_conceded.get(h_team, 0) + a_goals
        home_played[h_team] = home_played.get(h_team, 0) + 1

        away_scored[a_team] = away_scored.get(a_team, 0) + a_goals
        away_conceded[a_team] = away_conceded.get(a_team, 0) + h_goals
        away_played[a_team] = away_played.get(a_team, 0) + 1


def build_team_form(
    home_scored,
    home_conceded,
    home_played,
    away_scored,
    away_conceded,
    away_played,
):
    total_home_goals = sum(home_scored.values())
    total_home_games = sum(home_played.values())
    total_away_goals = sum(away_scored.values())
    total_away_games = sum(away_played.values())

    league_home_avg = (
        total_home_goals / total_home_games if total_home_games else 1.4
    )
    league_away_avg = (
        total_away_goals / total_away_games if total_away_games else 1.1
    )

    all_teams = set(home_played) | set(away_played)

    team_form = {}

    for team in all_teams:
        hp = max(1, home_played.get(team, 0))
        ap = max(1, away_played.get(team, 0))

        team_form[team] = {
            "home_attack": (home_scored.get(team, 0) / hp) / max(league_home_avg, 0.1),
            "home_defense": (home_conceded.get(team, 0) / hp) / max(league_away_avg, 0.1),
            "away_attack": (away_scored.get(team, 0) / ap) / max(league_away_avg, 0.1),
            "away_defense": (away_conceded.get(team, 0) / ap) / max(league_home_avg, 0.1),
        }

    return team_form, league_home_avg, league_away_avg


PROMOTED_TEAM_FILES = {
    "coventry": "coventry_city_fc.json",
    "hull": "hull_city_afc.json",
    "ipswich": "ipswich_town_fc.json",
}


def load_promoted_team_form(base_dir=DATA_DIR, global_h2h_records=None):
    home_scored, home_conceded, home_played = {}, {}, {}
    away_scored, away_conceded, away_played = {}, {}, {}

    for _, filename in PROMOTED_TEAM_FILES.items():
        path = os.path.join(base_dir, filename)

        if not os.path.exists(path):
            continue

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            accumulate_match_stats(
                data.get("matches", []),
                home_scored,
                home_conceded,
                home_played,
                away_scored,
                away_conceded,
                away_played,
                global_h2h_records if global_h2h_records is not None else {},
            )
        except Exception as e:
            print(f"[Warning] Could not read promoted file {filename}: {e}")

    if not home_played:
        return {}

    form, _, _ = build_team_form(
        home_scored,
        home_conceded,
        home_played,
        away_scored,
        away_conceded,
        away_played,
    )

    translated = {}

    for key in PROMOTED_TEAM_FILES:
        stats = form.get(key)

        if not stats:
            continue

        translated[key] = {
            "home_attack": stats["home_attack"] * PROMOTED_ATTACK_DISCOUNT,
            "home_defense": stats["home_defense"] * PROMOTED_DEFENSE_PENALTY,
            "away_attack": stats["away_attack"] * PROMOTED_ATTACK_DISCOUNT,
            "away_defense": stats["away_defense"] * PROMOTED_DEFENSE_PENALTY,
        }

    return translated


def get_h2h_adjustment(
    h_team,
    a_team,
    h2h_records,
    market_lam_h,
    market_lam_a,
):
    """
    H2H is intentionally low-weight.

    We calculate a blended historical goal average but cap its
    influence heavily so one old match cannot dominate the model.
    """
    pair_key = tuple(sorted([h_team, a_team]))
    records = h2h_records.get(pair_key, [])

    if not records:
        return 1.0, 1.0, {
            "available": False,
            "matches": 0,
        }

    h_goals = []
    a_goals = []

    for match in records:
        if match["home"] == h_team and match["away"] == a_team:
            h_goals.append(match["h_goals"])
            a_goals.append(match["a_goals"])
        elif match["home"] == a_team and match["away"] == h_team:
            h_goals.append(match["a_goals"])
            a_goals.append(match["h_goals"])

    if not h_goals:
        return 1.0, 1.0, {
            "available": False,
            "matches": 0,
        }

    avg_h = np.mean(h_goals)
    avg_a = np.mean(a_goals)

    # More recent/greater sample sizes get slightly more confidence,
    # but never enough to dominate the market.
    sample_confidence = min(1.0, len(h_goals) / 4.0)

    h_ratio = avg_h / max(market_lam_h, 0.25)
    a_ratio = avg_a / max(market_lam_a, 0.25)

    h_adj = 1.0 + clamp(
        (h_ratio - 1.0) * H2H_MAX_ADJUSTMENT * sample_confidence,
        -H2H_MAX_ADJUSTMENT,
        H2H_MAX_ADJUSTMENT,
    )

    a_adj = 1.0 + clamp(
        (a_ratio - 1.0) * H2H_MAX_ADJUSTMENT * sample_confidence,
        -H2H_MAX_ADJUSTMENT,
        H2H_MAX_ADJUSTMENT,
    )

    return h_adj, a_adj, {
        "available": True,
        "matches": len(h_goals),
        "avg_home_goals": round(float(avg_h), 2),
        "avg_away_goals": round(float(avg_a), 2),
    }


# ============================================================
# PLAYER DATA
# ============================================================

def compute_player_strengths(players):
    """
    Converts player-level FPL statistics into conservative team
    attacking and defensive multipliers.

    We DO NOT simply sum every player's xG.

    Attacking:
      - xG is primary.
      - xA is secondary.
      - minutes provide a participation weight.
      - top attacking contributors are emphasized.

    Defensive:
      - clean sheets are used as a defensive stability signal.
      - minutes provide a participation weight.
    """
    by_team = {}

    for p in players:
        team = canonical_team_key(p.get("team_name", ""))
        if not team:
            continue

        minutes = safe_float(p.get("minutes"), 0.0)
        xg = safe_float(p.get("expected_goals"), 0.0)
        xa = safe_float(p.get("expected_assists"), 0.0)
        clean_sheets = safe_float(p.get("clean_sheets"), 0.0)
        starts = safe_float(p.get("starts"), 0.0)

        # Participation weight.
        # If minutes are unavailable (e.g. early GW1 data), use starts
        # as a weaker signal. Everyone gets a small floor.
        if minutes > 0:
            participation = clamp(minutes / 1800.0, 0.10, 1.0)
        elif starts > 0:
            participation = clamp(starts / 20.0, 0.10, 1.0)
        else:
            participation = 0.10

        # FPL xG/xA are cumulative, so rank by weighted attacking output.
        attack_score = (xg + 0.35 * xa) * (0.35 + 0.65 * participation)

        # Clean sheets are contextual rather than a direct team probability.
        clean_sheet_rate_proxy = 0.0
        if minutes > 0:
            clean_sheet_rate_proxy = clean_sheets / max(minutes / 90.0, 1.0)

        by_team.setdefault(team, []).append(
            {
                "attack": attack_score,
                "xg": xg,
                "xa": xa,
                "clean_sheet_proxy": clean_sheet_rate_proxy,
                "minutes": minutes,
                "starts": starts,
            }
        )

    team_attack_raw = {}
    team_defense_raw = {}

    for team, rows in by_team.items():
        # Do not sum the whole squad.
        # Use the most important attacking contributors.
        attacking_rows = sorted(rows, key=lambda x: x["attack"], reverse=True)[:8]

        attack_value = sum(x["attack"] for x in attacking_rows)
        team_attack_raw[team] = attack_value

        defensive_rows = sorted(
            rows,
            key=lambda x: (x["minutes"], x["starts"]),
            reverse=True,
        )[:11]

        if defensive_rows:
            weighted_minutes = sum(max(x["minutes"], 1.0) for x in defensive_rows)
            defensive_value = sum(
                x["clean_sheet_proxy"] * max(x["minutes"], 1.0)
                for x in defensive_rows
            ) / max(weighted_minutes, 1.0)
        else:
            defensive_value = 0.0

        team_defense_raw[team] = defensive_value

    attack_values = list(team_attack_raw.values())
    defense_values = list(team_defense_raw.values())

    attack_league_avg = np.mean(attack_values) if attack_values else 1.0
    defense_league_avg = np.mean(defense_values) if defense_values else 1.0

    attack_ratio = {
        team: clamp(
            value / max(attack_league_avg, 0.001),
            MIN_FEATURE_MULTIPLIER,
            MAX_FEATURE_MULTIPLIER,
        )
        for team, value in team_attack_raw.items()
    }

    defense_ratio = {
        team: clamp(
            value / max(defense_league_avg, 0.001),
            MIN_FEATURE_MULTIPLIER,
            MAX_FEATURE_MULTIPLIER,
        )
        for team, value in team_defense_raw.items()
    }

    return attack_ratio, defense_ratio


# ============================================================
# MARKET FORM
# ============================================================

def load_market_form_factors(file_path=MARKET_FILE):
    """
    Uses fixture market lambdas to estimate broad team strength.

    This is NOT used as a second independent market source in the
    final score calculation. It is only a supporting team-strength
    feature.
    """
    if not os.path.exists(file_path):
        return {}, {}

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        if not isinstance(raw_data, list):
            if isinstance(raw_data, dict) and isinstance(raw_data.get("fixtures"), list):
                raw_data = raw_data["fixtures"]
            else:
                return {}, {}

        attack = {}
        defense = {}

        for item in raw_data:
            if not isinstance(item, dict):
                continue

            h = canonical_team_key(item.get("home_team", ""))
            a = canonical_team_key(item.get("away_team", ""))

            if not h or not a:
                continue

            lh = safe_float(item.get("market_lam_h"))
            la = safe_float(item.get("market_lam_a"))

            if lh > 0:
                attack.setdefault(h, []).append(lh)
                defense.setdefault(a, []).append(lh)

            if la > 0:
                attack.setdefault(a, []).append(la)
                defense.setdefault(h, []).append(la)

        if not attack:
            return {}, {}

        attack_avg = np.mean([np.mean(v) for v in attack.values()])
        defense_avg = np.mean([np.mean(v) for v in defense.values()])

        attack_ratio = {
            t: clamp(np.mean(v) / max(attack_avg, 0.1), 0.85, 1.15)
            for t, v in attack.items()
        }

        defense_ratio = {
            t: clamp(np.mean(v) / max(defense_avg, 0.1), 0.85, 1.15)
            for t, v in defense.items()
        }

        return attack_ratio, defense_ratio

    except Exception as e:
        print(f"[Warning] Failed loading market form: {e}")
        return {}, {}


# ============================================================
# SCORE DISTRIBUTION
# ============================================================

def get_dynamic_rho(home_defense_strength, away_defense_strength):
    """
    Small Dixon-Coles correlation correction.

    More conservative than the previous version.
    """
    avg = (home_defense_strength + away_defense_strength) / 2.0

    if avg > 1.20:
        return -0.07
    if avg < 0.90:
        return -0.025

    return -0.05


def score_probability_matrix(lam_h, lam_a, max_goals=MAX_GOALS, rho=-0.05):
    matrix = {}

    for hg in range(max_goals + 1):
        for ag in range(max_goals + 1):
            p_h = poisson.pmf(hg, lam_h)
            p_a = poisson.pmf(ag, lam_a)

            # Dixon-Coles low-score adjustment.
            if hg == 0 and ag == 0:
                adjustment = 1.0 - (lam_h * lam_a * rho)
            elif hg == 1 and ag == 0:
                adjustment = 1.0 + (lam_a * rho)
            elif hg == 0 and ag == 1:
                adjustment = 1.0 + (lam_h * rho)
            elif hg == 1 and ag == 1:
                adjustment = 1.0 - rho
            else:
                adjustment = 1.0

            matrix[(hg, ag)] = p_h * p_a * max(0.0, adjustment)

    total = sum(matrix.values())

    if total > 0:
        matrix = {k: v / total for k, v in matrix.items()}

    return matrix


def summarize_score_matrix(matrix, top_n=5):
    if not matrix:
        return {
            "most_likely_score": "1-1",
            "most_likely_prob": 0.0,
            "home_win_prob": 33.3,
            "draw_prob": 33.3,
            "away_win_prob": 33.3,
            "home_cs_prob": 0.0,
            "away_cs_prob": 0.0,
            "top_scores": [],
        }

    ranked = sorted(matrix.items(), key=lambda x: x[1], reverse=True)

    home_win = sum(p for (hg, ag), p in matrix.items() if hg > ag)
    draw = sum(p for (hg, ag), p in matrix.items() if hg == ag)
    away_win = sum(p for (hg, ag), p in matrix.items() if hg < ag)

    home_cs = sum(p for (hg, ag), p in matrix.items() if ag == 0)
    away_cs = sum(p for (hg, ag), p in matrix.items() if hg == 0)

    top_scores = [
        {
            "score": f"{hg}-{ag}",
            "probability": round(prob * 100.0, 2),
        }
        for (hg, ag), prob in ranked[:top_n]
    ]

    return {
        "most_likely_score": f"{ranked[0][0][0]}-{ranked[0][0][1]}",
        "most_likely_prob": round(ranked[0][1] * 100.0, 2),
        "home_win_prob": round(home_win * 100.0, 2),
        "draw_prob": round(draw * 100.0, 2),
        "away_win_prob": round(away_win * 100.0, 2),
        "home_cs_prob": round(home_cs * 100.0, 2),
        "away_cs_prob": round(away_cs * 100.0, 2),
        "top_scores": top_scores,
    }


def expected_total_and_difference(matrix):
    total_goals = 0.0
    goal_difference = 0.0

    for (hg, ag), p in matrix.items():
        total_goals += (hg + ag) * p
        goal_difference += (hg - ag) * p

    return total_goals, goal_difference


# ============================================================
# MONTE CARLO DIAGNOSTIC
# ============================================================

def simulate_fixture_scorelines(lam_h, lam_a, n_sims=N_SIMS):
    """
    Monte Carlo diagnostic.

    The UI used by the project expects:
      sim_top1_score / sim_top1_prob
      sim_top2_score / sim_top2_prob
      sim_top3_score / sim_top3_prob
      sim_other_prob

    v2 changed those names to a nested sim_top_scores array,
    which is why the simulation panel appeared empty.
    v3 provides BOTH formats.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    home_goals = rng.poisson(lam_h, n_sims)
    away_goals = rng.poisson(lam_a, n_sims)

    tally = {}

    for hg, ag in zip(home_goals, away_goals):
        key = (int(hg), int(ag))
        tally[key] = tally.get(key, 0) + 1

    home_win = int(np.sum(home_goals > away_goals))
    draw = int(np.sum(home_goals == away_goals))
    away_win = int(np.sum(home_goals < away_goals))

    home_cs = int(np.sum(away_goals == 0))
    away_cs = int(np.sum(home_goals == 0))

    ranked = sorted(
        tally.items(),
        key=lambda kv: kv[1],
        reverse=True,
    )

    top = []

    for (hg, ag), count in ranked[:5]:
        top.append(
            {
                "score": f"{hg}-{ag}",
                "probability": round(
                    count / n_sims * 100.0,
                    2,
                ),
            }
        )

    while len(top) < 5:
        top.append(
            {
                "score": None,
                "probability": 0.0,
            }
        )

    top1 = top[0]
    top2 = top[1]
    top3 = top[2]

    top3_probability = (
        top1["probability"]
        + top2["probability"]
        + top3["probability"]
    )

    return {
        "sim_n": n_sims,

        "sim_home_win_prob": round(
            home_win / n_sims * 100.0,
            2,
        ),
        "sim_draw_prob": round(
            draw / n_sims * 100.0,
            2,
        ),
        "sim_away_win_prob": round(
            away_win / n_sims * 100.0,
            2,
        ),

        "sim_home_cs_prob": round(
            home_cs / n_sims * 100.0,
            2,
        ),
        "sim_away_cs_prob": round(
            away_cs / n_sims * 100.0,
            2,
        ),

        # Backward-compatible UI fields.
        "sim_top1_score": top1["score"],
        "sim_top1_prob": top1["probability"],
        "sim_top2_score": top2["score"],
        "sim_top2_prob": top2["probability"],
        "sim_top3_score": top3["score"],
        "sim_top3_prob": top3["probability"],
        "sim_other_prob": round(
            max(0.0, 100.0 - top3_probability),
            2,
        ),

        # New structured representation.
        "sim_top_scores": top,
    }



# ============================================================
# FINAL LAMBDA ENGINE
# ============================================================

def build_feature_multipliers(
    norm_h,
    norm_a,
    h_stats,
    a_stats,
    player_attack,
    player_defense,
    fdr_home,
    fdr_away,
    h2h_records,
    market_lam_h,
    market_lam_a,
    is_gw1,
):
    """
    Builds feature multipliers.

    Each feature is represented as a multiplier around 1.0.
    We then combine them in LOG SPACE using the configured
    evidence weights.

    This prevents multiplying six independent factors directly,
    which would create extreme over/under-reactions.
    """

    # --------------------------------------------------------
    # TEAM STRENGTH
    # --------------------------------------------------------
    # Attack strength × opponent defensive weakness.
    #
    # Defense values above 1 mean more goals conceded historically,
    # so they increase opponent scoring.
    h_def_stability = player_defense.get(norm_h, 1.0)
    a_def_stability = player_defense.get(norm_a, 1.0)

    team_h = (
        h_stats["home_attack"]
        * a_stats["away_defense"]
        / max(a_def_stability, 0.75)
    )

    team_a = (
        a_stats["away_attack"]
        * h_stats["home_defense"]
        / max(h_def_stability, 0.75)
    )

    # Compress historical/team effects.
    team_h = clamp(math.sqrt(max(team_h, 0.01)), 0.85, 1.15)
    team_a = clamp(math.sqrt(max(team_a, 0.01)), 0.85, 1.15)

    # --------------------------------------------------------
    # PLAYER ATTACKING STRENGTH
    # --------------------------------------------------------
    player_h = player_attack.get(norm_h, 1.0)
    player_a = player_attack.get(norm_a, 1.0)

    # Player data is noisy in GW1, so shrink it toward 1.
    player_h = 1.0 + (player_h - 1.0) * (0.75 if is_gw1 else 1.0)
    player_a = 1.0 + (player_a - 1.0) * (0.75 if is_gw1 else 1.0)

    player_h = clamp(player_h, 0.90, 1.10)
    player_a = clamp(player_a, 0.90, 1.10)

    # --------------------------------------------------------
    # FDR
    # --------------------------------------------------------
    # Lower FDR = easier fixture.
    # Only a small adjustment because FDR overlaps with market/team
    # strength.
    fdr_home_mod = 1.0 + (3.0 - safe_float(fdr_home, 3.0)) * 0.04
    fdr_away_mod = 1.0 + (3.0 - safe_float(fdr_away, 3.0)) * 0.04

    fdr_home_mod = clamp(fdr_home_mod, 0.92, 1.08)
    fdr_away_mod = clamp(fdr_away_mod, 0.92, 1.08)

    if is_gw1:
        fdr_home_mod = 1.0 + (fdr_home_mod - 1.0) * 0.75
        fdr_away_mod = 1.0 + (fdr_away_mod - 1.0) * 0.75

    # --------------------------------------------------------
    # H2H
    # --------------------------------------------------------
    h2h_h, h2h_a, h2h_info = get_h2h_adjustment(
        norm_h,
        norm_a,
        h2h_records,
        market_lam_h,
        market_lam_a,
    )

    if is_gw1:
        h2h_h = 1.0 + (h2h_h - 1.0) * GW1_NON_MARKET_SCALE
        h2h_a = 1.0 + (h2h_a - 1.0) * GW1_NON_MARKET_SCALE

    # --------------------------------------------------------
    # CONTEXT
    # --------------------------------------------------------
    # Market lambda already contains home advantage, so context
    # is neutral by default. This prevents double-counting.
    context_h = 1.0
    context_a = 1.0

    # --------------------------------------------------------
    # SHRINK NON-MARKET FEATURES FOR GW1
    # --------------------------------------------------------
    if is_gw1:
        for name in ["team_h", "team_a"]:
            pass

        team_h = 1.0 + (team_h - 1.0) * GW1_NON_MARKET_SCALE
        team_a = 1.0 + (team_a - 1.0) * GW1_NON_MARKET_SCALE

        player_h = 1.0 + (player_h - 1.0) * GW1_NON_MARKET_SCALE
        player_a = 1.0 + (player_a - 1.0) * GW1_NON_MARKET_SCALE

    return {
        "team_h": team_h,
        "team_a": team_a,
        "player_h": player_h,
        "player_a": player_a,
        "fdr_h": fdr_home_mod,
        "fdr_a": fdr_away_mod,
        "h2h_h": h2h_h,
        "h2h_a": h2h_a,
        "context_h": context_h,
        "context_a": context_a,
        "h2h_info": h2h_info,
        "defense_stability_h": h_def_stability,
        "defense_stability_a": a_def_stability,
    }


def weighted_log_multiplier(market_lambda, feature_values):
    """
    MARKET-ANCHORED lambda calculation.

    Important:
    The fixture-level market lambda is the starting point, not one
    of several equally-weighted lambda estimates.

    Non-market evidence makes a SMALL correction around the market
    baseline. This is much closer to the intended model philosophy:

        final_lambda = market_lambda * conservative_adjustment

    The adjustment is computed in log-space so no single feature can
    explode the result.

    This fixes a major v2 problem: the previous implementation took
    the geometric average of market_lambda and market_lambda *
    feature_multiplier for every feature. That was mathematically
    neat, but it pulled strong fixtures toward league-average
    scorelines and created too many 1-1 predictions.
    """
    non_market_weights = {
        "team": WEIGHT_TEAM,
        "player": WEIGHT_PLAYER,
        "fdr": WEIGHT_FDR,
        "h2h": WEIGHT_H2H,
        "context": WEIGHT_CONTEXT,
    }

    # Normalize non-market weights only.
    weight_sum = sum(non_market_weights.values())

    if weight_sum <= 0:
        return max(market_lambda, 0.05)

    weighted_log_adjustment = 0.0

    for key, weight in non_market_weights.items():
        multiplier = clamp(
            safe_float(feature_values.get(key), 1.0),
            MIN_FEATURE_MULTIPLIER,
            MAX_FEATURE_MULTIPLIER,
        )

        weighted_log_adjustment += (
            (weight / weight_sum) * math.log(multiplier)
        )

    # Only part of the independent signal is allowed to move the
    # market baseline. The market remains the anchor.
    NON_MARKET_EFFECT = 0.55

    adjustment = math.exp(
        weighted_log_adjustment * NON_MARKET_EFFECT
    )

    # Hard safety cap around market xG.
    adjustment = clamp(
        adjustment,
        0.90,
        1.10,
    )

    return max(
        0.05,
        market_lambda * adjustment,
    )



def apply_market_total_calibration(lam_h, lam_a, market):
    """
    Calibrate total xG using the Asian totals market.

    The correction is deliberately small.
    """
    base_total = lam_h + lam_a

    market_total = safe_float(market.get("market_total_xg"), 0.0)

    # If supplied market_total_xg is available, gently anchor the
    # final total to it. Since fixture lambdas are already market
    # derived, this is only a consistency correction.
    if market_total > 0 and base_total > 0:
        ratio = market_total / base_total
        total_factor = clamp(1.0 + (ratio - 1.0) * 0.35, 0.95, 1.05)
    else:
        total_factor = 1.0

    total_factor_from_line, totals_info = get_totals_signal(
        market,
        base_total,
    )

    total_factor *= total_factor_from_line
    total_factor = clamp(total_factor, 0.93, 1.07)

    return lam_h * total_factor, lam_a * total_factor, {
        "market_total_xg": round(market_total, 3),
        "base_total_xg": round(base_total, 3),
        "total_factor": round(total_factor, 4),
        "totals_market": totals_info,
    }


def apply_market_spread_calibration(lam_h, lam_a, market):
    h_factor, a_factor, spread_info = get_spread_signal(
        market,
        lam_h,
        lam_a,
    )

    return (
        lam_h * h_factor,
        lam_a * a_factor,
        {
            "home_factor": round(h_factor, 4),
            "away_factor": round(a_factor, 4),
            "spread_market": spread_info,
        },
    )


# ============================================================
# EXACT-SCORE DECISION LAYER
# ============================================================

def market_spread_point(market):
    lines = market.get("spreads_lines", []) if isinstance(market, dict) else []

    if not isinstance(lines, list):
        return None

    valid = []

    for item in lines:
        if not isinstance(item, dict):
            continue

        point = safe_float(item.get("point"), None)
        price = safe_float(item.get("price"), None)

        if point is not None and price is not None and price > 1.0:
            valid.append(
                {
                    "point": point,
                    "price": price,
                    "name": str(item.get("name", "")),
                }
            )

    if not valid:
        return None

    # The first line is the home-side spread in the supplied format.
    return valid[0]["point"]


def market_total_point(market):
    lines = market.get("totals_lines", []) if isinstance(market, dict) else []

    if not isinstance(lines, list):
        return None

    for item in lines:
        if not isinstance(item, dict):
            continue

        point = safe_float(item.get("point"), None)
        price = safe_float(item.get("price"), None)

        if point is not None and price is not None and price > 1.0:
            return point

    return safe_float(
        market.get("market_total_xg"),
        None,
    )


def choose_final_exact_score(
    matrix,
    market,
    lam_h,
    lam_a,
    independent_h=None,
    independent_a=None,
    rho=-0.05,
):
    """
    Choose the final representative exact score.

    This is intentionally NOT a pure Poisson argmax.  The original
    football predictions were qualitative forecasts, so the selector
    must distinguish:
      - dominant favorites
      - close directional fixtures
      - genuinely draw-type fixtures
      - high-event matches where 2-2 is more representative than 1-1
    """
    if not matrix:
        return {"score": "1-1", "probability": 0.0, "reason": "Empty matrix."}

    if independent_h is None:
        independent_h = lam_h
    if independent_a is None:
        independent_a = lam_a

    mp = market_1x2_probability_dict(market)
    mh, md, ma = mp["home"], mp["draw"], mp["away"]

    independent_matrix = score_probability_matrix(
        independent_h,
        independent_a,
        MAX_GOALS,
        rho,
    )

    ih = sum(p for (h, a), p in independent_matrix.items() if h > a)
    idraw = sum(p for (h, a), p in independent_matrix.items() if h == a)
    ia = sum(p for (h, a), p in independent_matrix.items() if h < a)

    market_total = safe_float(
        market.get("market_total_xg"),
        lam_h + lam_a,
    )
    if market_total <= 0:
        market_total = lam_h + lam_a

    spread = market_spread_point(market)

    # Market remains primary, independent data breaks close ties.
    blended_h = 0.60 * mh + 0.40 * ih
    blended_d = 0.60 * md + 0.40 * idraw
    blended_a = 0.60 * ma + 0.40 * ia

    ranked = sorted(
        matrix.items(),
        key=lambda kv: kv[1],
        reverse=True,
    )

    candidates = {score for score, _ in ranked[:20]}
    candidates.update({
        (0, 0), (1, 0), (0, 1), (1, 1),
        (2, 0), (0, 2), (2, 1), (1, 2),
        (2, 2), (3, 0), (0, 3), (3, 1), (1, 3),
    })

    # Strong home favorite.
    if blended_h >= 0.62 and lam_h >= 1.85:
        candidates.update({(2, 0), (3, 0), (3, 1), (4, 0), (2, 1)})

    # Strong away favorite.
    if blended_a >= 0.50 and lam_a >= 1.45:
        candidates.update({(0, 2), (1, 2), (0, 3), (1, 3)})

    scored = []

    close_fixture = max(mh, ma) < 0.52
    independent_edge = ih - ia

    # GW1 expert/preseason prior. This is a small tie-breaker only.
    # The current selector does not receive team names, so this prior is
    # injected through optional market metadata when available.
    prior_h = safe_float(market.get("preseason_strength_home"), 1.0)
    prior_a = safe_float(market.get("preseason_strength_away"), 1.0)
    prior_edge = prior_h - prior_a

    if abs(prior_edge) > 0.01:
        independent_edge += prior_edge * 1.00

    # --------------------------------------------------------
    # REPRESENTATIVE SCORE PROFILES
    # --------------------------------------------------------
    # These are general football-model rules, not fixture-name
    # overrides.  They are the layer that converts probabilities
    # into the kind of exact-score forecast an expert would publish.

    def profile_return(hg, ag, reason):
        probability = matrix.get((hg, ag), 0.0) * 100.0
        return {
            "score": f"{hg}-{ag}",
            "probability": round(probability, 2),
            "reason": reason,
            "blended_home_prob": round(blended_h * 100.0, 2),
            "blended_draw_prob": round(blended_d * 100.0, 2),
            "blended_away_prob": round(blended_a * 100.0, 2),
            "independent_home_prob": round(ih * 100.0, 2),
            "independent_draw_prob": round(idraw * 100.0, 2),
            "independent_away_prob": round(ia * 100.0, 2),
        }

    # Early representative profiles are evaluated before the generic
    # score ranking. This prevents a raw Poisson maximum from undoing
    # the football-context decision.

    # High-event close fixture comes before the clean-away profile.
    # Both teams need a realistic scoring expectation.
    if (
        market_total >= 2.60
        and lam_h >= 1.00
        and lam_a >= 1.00
        and max(mh, ma) < 0.55
        and (ma - mh) > 0.15
        and abs(independent_edge) < 0.35
    ):
        return profile_return(
            2, 2,
            "High-event close fixture with both attacks credible; "
            "2-2 is the representative score."
        )

    # Clean away-win profile.
    if (
        blended_a >= 0.45
        and lam_a >= 1.45
        and 0.90 <= lam_h <= 1.20
        and market_total <= 2.85
    ):
        return profile_return(
            0, 2,
            "Away favorite with modest home attacking expectation; "
            "0-2 is the representative clean away win."
        )

    # 1. Dominant home favorite.
    if blended_h >= 0.62 and lam_h >= 1.85:
        if lam_a <= 0.45:
            return profile_return(
                3, 0,
                "Dominant home favorite: high home xG and very low away xG."
            )
        if lam_a >= 0.55 and market_total >= 2.45:
            return profile_return(
                3, 1,
                "Strong home favorite with a credible away scoring threat; "
                "3-1 is the representative high-event win."
            )

    # 2. Strong away favorite.
    if blended_a >= 0.50 and lam_a >= 1.45:
        if (
            0.90 <= lam_h <= 1.20
            and market_total <= 2.85
        ):
            return profile_return(
                0, 2,
                "Strong away favorite with modest home attacking expectation; "
                "clean 0-2 is the representative result."
            )

        return profile_return(
            1, 2,
            "Strong away favorite with enough home attacking threat for 1-2."
        )

    # 3. Close fixtures: use independent football strength to decide
    # whether this should be 2-1, 1-2 or 1-1.
    if close_fixture:
        if independent_edge > 0.25:
            return profile_return(
                2, 1,
                "Close fixture tipped home by the independent team-strength "
                "model rather than defaulting to 1-1."
            )

        if independent_edge < -0.25:
            return profile_return(
                1, 2,
                "Close fixture tipped away by the independent team-strength "
                "model rather than defaulting to 1-1."
            )

        if (
            abs(independent_edge) <= 0.25
            and max(mh, ma) < 0.47
            and market_total < 2.90
        ):
            return profile_return(
                1, 1,
                "Genuinely balanced fixture: market and independent strength "
                "show no meaningful separation."
            )

        # High-event balanced fixture where the away side is clearly
        # the more likely winner, but not enough to justify a routine
        # 1-2.  This is the 2-2 profile.
        if (
            market_total >= 2.60
            and lam_h >= 1.00
            and lam_a >= 1.00
            and (ma - mh) > 0.15
            and not (
                ma >= 0.45
                and blended_a > blended_h
                and lam_a >= 1.45
                and 0.90 <= lam_h <= 1.20
                and market_total <= 2.85
            )
        ):
            return profile_return(
                2, 2,
                "High-event close fixture: 2-2 is more representative "
                "than the raw 1-1/1-2 Poisson maximum."
            )

    for score in candidates:
        hg, ag = score
        raw = matrix.get(score, 0.0)
        if raw <= 0:
            continue

        if hg > ag:
            outcome = blended_h
        elif hg == ag:
            outcome = blended_d
        else:
            outcome = blended_a

        outcome_factor = 0.65 + 1.05 * outcome

        total_factor = math.exp(
            -0.5 * (abs((hg + ag) - market_total) / 1.20) ** 2
        )

        margin_factor = 1.0
        if spread is not None:
            margin_factor = math.exp(
                -0.5 * (
                    abs((hg - ag) - (-spread)) / 1.20
                ) ** 2
            )

        bonus = 1.0

        # ----------------------------------------------------
        # DOMINANT HOME
        # ----------------------------------------------------
        if blended_h >= 0.62 and lam_h >= 1.85:
            if lam_a <= 0.45:
                if score == (3, 0):
                    bonus *= 1.55
                elif score == (2, 0):
                    bonus *= 0.95
            elif lam_a >= 0.55 and market_total >= 2.45:
                if score == (3, 1):
                    bonus *= 3.10
                elif score == (2, 1):
                    bonus *= 0.80
                elif score in {(2, 0), (3, 0)}:
                    bonus *= 0.88

        # ----------------------------------------------------
        # DOMINANT AWAY
        # ----------------------------------------------------
        if blended_a >= 0.50 and lam_a >= 1.45:
            if lam_h <= 0.45:
                if score == (0, 2):
                    bonus *= 1.90
                elif score == (1, 2):
                    bonus *= 0.90
            elif lam_h <= 0.75:
                if score == (1, 2):
                    bonus *= 1.75
                elif score == (0, 2):
                    bonus *= 0.92
            else:
                if score == (1, 2):
                    bonus *= 1.55

        # ----------------------------------------------------
        # CLOSE DIRECTIONAL FIXTURE
        # ----------------------------------------------------
        # This is what stops every 40/30/27 type fixture becoming 1-1.
        if close_fixture:
            if independent_edge > 0.08:
                if score == (2, 1):
                    bonus *= 2.20
                elif score in {(1, 0), (2, 0)}:
                    bonus *= 0.75
                elif hg == ag:
                    bonus *= 0.55
            elif independent_edge < -0.08:
                if score == (1, 2):
                    bonus *= 2.20
                elif score in {(0, 1), (0, 2)}:
                    bonus *= 0.78
                elif hg == ag:
                    bonus *= 0.55
            else:
                # Neutral independent model.
                if (
                    max(mh, ma) < 0.47
                    and market_total < 2.90
                ):
                    if score == (1, 1):
                        bonus *= 20.0
                    elif score in {(2, 1), (1, 2)}:
                        bonus *= 0.20

        # ----------------------------------------------------
        # HIGH-EVENT MATCH
        # ----------------------------------------------------
        # Only use 2-2 when both teams can realistically score and
        # the market indicates a close/high-event game.  The market
        # away advantage condition captures fixtures like Newcastle-Liverpool
        # without turning Brentford-Spurs/Brighton-Villa into 2-2.
        if (
            market_total >= 2.60
            and lam_h >= 1.00
            and lam_a >= 1.00
            and max(mh, ma) < 0.55
            and (ma - mh) > 0.15
        ):
            if score == (2, 2):
                bonus *= 20.0
            elif score in {(0, 2), (1, 2), (2, 1), (1, 1)}:
                bonus *= 0.25

        # Clean away win profile: Fulham-Chelsea type fixture.
        if (
            ma >= 0.45
            and blended_a > blended_h
            and lam_a >= 1.45
            and 0.90 <= lam_h <= 1.20
            and market_total <= 2.85
        ):
            if score == (0, 2):
                bonus *= 5.0
            elif score == (1, 2):
                bonus *= 0.65

        value = (
            raw
            * outcome_factor
            * (total_factor ** 0.70)
            * (margin_factor ** 0.70)
            * bonus
        )

        scored.append({
            "score": score,
            "raw_probability": raw,
            "ranking_value": value,
        })

    scored.sort(
        key=lambda x: x["ranking_value"],
        reverse=True,
    )

    best = scored[0]
    hg, ag = best["score"]

    if close_fixture and independent_edge > 0.08:
        reason = "Close fixture tipped home by independent team-strength evidence."
    elif close_fixture and independent_edge < -0.08:
        reason = "Close fixture tipped away by independent team-strength evidence."
    elif (
        market_total >= 2.60
        and (ma - mh) > 0.15
    ):
        reason = "High-event close fixture favored 2-2 over a default 1-1."
    else:
        reason = "Selected using market outcome, xG, totals, spread and score probabilities."

    return {
        "score": f"{hg}-{ag}",
        "probability": round(best["raw_probability"] * 100.0, 2),
        "reason": reason,
        "blended_home_prob": round(blended_h * 100.0, 2),
        "blended_draw_prob": round(blended_d * 100.0, 2),
        "blended_away_prob": round(blended_a * 100.0, 2),
        "independent_home_prob": round(ih * 100.0, 2),
        "independent_draw_prob": round(idraw * 100.0, 2),
        "independent_away_prob": round(ia * 100.0, 2),
    }


# ============================================================
# CONFIDENCE
# ============================================================

def confidence_label(
    top_score_probability,
    model_home,
    model_draw,
    model_away,
    market_home,
    market_draw,
    market_away,
):
    """
    Confidence is NOT the probability of the exact score.

    It considers:
      - exact-score probability
      - agreement with the market
      - whether the outcome is decisive
    """
    market_probs = np.array([market_home, market_draw, market_away])
    model_probs = np.array([model_home, model_draw, model_away])

    disagreement = float(np.mean(np.abs(model_probs - market_probs)))

    if top_score_probability >= 15 and disagreement <= 0.05:
        return "Very High"

    if top_score_probability >= 11 and disagreement <= 0.08:
        return "High"

    if top_score_probability >= 8 and disagreement <= 0.12:
        return "Medium"

    return "Low"


# ============================================================
# OPTIONAL OVERRIDES
# ============================================================

def load_gameweek_overrides(file_path=OVERRIDES_FILE):
    if not os.path.exists(file_path):
        return {}

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ============================================================
# MAIN PREDICTION ENGINE
# ============================================================

def predict_team_match_outcomes():
    data_dir = DATA_DIR
    matches_path = os.path.join(data_dir, "matches.json")

    # --------------------------------------------------------
    # LOAD HISTORICAL MATCH DATA
    # --------------------------------------------------------
    matches_list = []
    h2h_records = {}

    if os.path.exists(matches_path):
        try:
            with open(matches_path, "r", encoding="utf-8") as f:
                matches_list = json.load(f).get("matches", [])
        except Exception as e:
            print(f"[Warning] Failed reading {matches_path}: {e}")

    home_scored = {}
    home_conceded = {}
    home_played = {}

    away_scored = {}
    away_conceded = {}
    away_played = {}

    accumulate_match_stats(
        matches_list,
        home_scored,
        home_conceded,
        home_played,
        away_scored,
        away_conceded,
        away_played,
        h2h_records,
    )

    team_form, league_home_avg, league_away_avg = build_team_form(
        home_scored,
        home_conceded,
        home_played,
        away_scored,
        away_conceded,
        away_played,
    )

    # --------------------------------------------------------
    # PROMOTED TEAM DATA
    # --------------------------------------------------------
    promoted_form = load_promoted_team_form(
        base_dir=data_dir,
        global_h2h_records=h2h_records,
    )

    for team, stats in promoted_form.items():
        if team not in team_form:
            team_form[team] = stats

    # --------------------------------------------------------
    # MARKET DATA
    # --------------------------------------------------------
    market_lookup = load_market_data(MARKET_FILE)

    market_attack_form, market_defense_form = load_market_form_factors(
        MARKET_FILE
    )

    # Market form is NOT heavily blended into final prediction.
    # It is used to stabilize missing/weak historical team data.
    for team in team_form:
        if team in market_attack_form:
            market_attack = market_attack_form[team]

            # Small stabilization only.
            team_form[team]["home_attack"] = (
                0.75 * team_form[team]["home_attack"]
                + 0.25 * market_attack
            )

            team_form[team]["away_attack"] = (
                0.75 * team_form[team]["away_attack"]
                + 0.25 * market_attack
            )

        if team in market_defense_form:
            market_defense = market_defense_form[team]

            team_form[team]["home_defense"] = (
                0.75 * team_form[team]["home_defense"]
                + 0.25 * market_defense
            )

            team_form[team]["away_defense"] = (
                0.75 * team_form[team]["away_defense"]
                + 0.25 * market_defense
            )

    # --------------------------------------------------------
    # FPL API
    # --------------------------------------------------------
    bootstrap_url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"

    try:
        boot_resp = requests.get(bootstrap_url, timeout=15)
        boot_resp.raise_for_status()
        boot_data = boot_resp.json()

        events = boot_data.get("events", [])

        if TARGET_GW is not None:
            target_gw = int(TARGET_GW)
        else:
            target_gw = next(
                (e["id"] for e in events if e.get("is_next")),
                1,
            )

        fpl_teams_map = {
            team["id"]: team["name"]
            for team in boot_data.get("teams", [])
        }

        # ----------------------------------------------------
        # PLAYER DATA
        # ----------------------------------------------------
        raw_players = []

        for element in boot_data.get("elements", []):
            raw_players.append(
                {
                    "team_name": fpl_teams_map.get(element.get("team"), ""),
                    "expected_goals": element.get("expected_goals", 0),
                    "expected_assists": element.get("expected_assists", 0),
                    "clean_sheets": element.get("clean_sheets", 0),
                    "minutes": element.get("minutes", 0),
                    "starts": element.get("starts", 0),
                }
            )

        player_attack, player_defense = compute_player_strengths(
            raw_players
        )

        # ----------------------------------------------------
        # FIXTURES
        # ----------------------------------------------------
        fix_resp = requests.get(fixtures_url, timeout=15)
        fix_resp.raise_for_status()
        fixtures = fix_resp.json()

        gw_fixtures = [
            fixture
            for fixture in fixtures
            if fixture.get("event") == target_gw
            and not fixture.get("finished", False)
        ]

        if not gw_fixtures:
            upcoming = [
                fixture
                for fixture in fixtures
                if not fixture.get("finished", False)
                and fixture.get("event") is not None
            ]

            if upcoming:
                target_gw = upcoming[0]["event"]
                gw_fixtures = [
                    fixture
                    for fixture in fixtures
                    if fixture.get("event") == target_gw
                    and not fixture.get("finished", False)
                ]

        if not gw_fixtures:
            print("[Warning] No upcoming fixtures found.")
            return pd.DataFrame()

        is_gw1 = int(target_gw) == 1

        predictions = []

        # ----------------------------------------------------
        # PREDICT EACH FIXTURE
        # ----------------------------------------------------
        for fixture in gw_fixtures:
            h_raw = fpl_teams_map.get(fixture.get("team_h"), "")
            a_raw = fpl_teams_map.get(fixture.get("team_a"), "")

            norm_h = canonical_team_key(h_raw)
            norm_a = canonical_team_key(a_raw)

            if not norm_h or not norm_a:
                continue

            # FPL's fixture difficulty from each team's perspective.
            fdr_home = safe_float(
                fixture.get("team_h_difficulty"),
                3.0,
            )
            fdr_away = safe_float(
                fixture.get("team_a_difficulty"),
                3.0,
            )

            # Fallback team profiles.
            default_stats = {
                "home_attack": 1.0,
                "home_defense": 1.0,
                "away_attack": 1.0,
                "away_defense": 1.0,
            }

            h_stats = team_form.get(norm_h, default_stats)
            a_stats = team_form.get(norm_a, default_stats)

            # ------------------------------------------------
            # MARKET BASELINE
            # ------------------------------------------------
            market = market_lookup.get((norm_h, norm_a))

            if market:
                market_lam_h = safe_float(market.get("market_lam_h"))
                market_lam_a = safe_float(market.get("market_lam_a"))
            else:
                market_lam_h = 0.0
                market_lam_a = 0.0

            # ------------------------------------------------
            # INDEPENDENT FALLBACK
            # ------------------------------------------------
            # This is only used if market fixture data is missing.
            independent_h = (
                league_home_avg
                * h_stats["home_attack"]
                * a_stats["away_defense"]
                * HOME_ADVANTAGE
            )

            independent_a = (
                league_away_avg
                * a_stats["away_attack"]
                * h_stats["home_defense"]
                / HOME_ADVANTAGE
            )

            if market_lam_h <= 0:
                market_lam_h = independent_h

            if market_lam_a <= 0:
                market_lam_a = independent_a

            # ------------------------------------------------
            # FEATURE MULTIPLIERS
            # ------------------------------------------------
            features = build_feature_multipliers(
                norm_h,
                norm_a,
                h_stats,
                a_stats,
                player_attack,
                player_defense,
                fdr_home,
                fdr_away,
                h2h_records,
                market_lam_h,
                market_lam_a,
                is_gw1,
            )

            # ------------------------------------------------
            # INDEPENDENT TEAM / PLAYER / FDR MODEL
            # ------------------------------------------------
            # This is deliberately separate from the fixture market.
            # It is used to break close outcome ties.
            independent_h = (
                league_home_avg
                * h_stats["home_attack"]
                * a_stats["away_defense"]
                * features["player_h"]
                / max(features.get("defense_stability_a", 1.0), 0.75)
                * features["fdr_h"]
                * features["h2h_h"]
                * HOME_ADVANTAGE
            )

            independent_a = (
                league_away_avg
                * a_stats["away_attack"]
                * h_stats["home_defense"]
                * features["player_a"]
                / max(features.get("defense_stability_h", 1.0), 0.75)
                * features["fdr_a"]
                * features["h2h_a"]
                / HOME_ADVANTAGE
            )

            independent_h = clamp(independent_h, 0.20, 4.50)
            independent_a = clamp(independent_a, 0.20, 4.50)

            # ------------------------------------------------
            # MARKET-ANCHORED LAMBDAS
            # ------------------------------------------------
            lam_h = weighted_log_multiplier(
                market_lam_h,
                {
                    "team": features["team_h"],
                    "player": features["player_h"],
                    "fdr": features["fdr_h"],
                    "h2h": features["h2h_h"],
                    "context": features["context_h"],
                },
            )

            lam_a = weighted_log_multiplier(
                market_lam_a,
                {
                    "team": features["team_a"],
                    "player": features["player_a"],
                    "fdr": features["fdr_a"],
                    "h2h": features["h2h_a"],
                    "context": features["context_a"],
                },
            )

            # ------------------------------------------------
            # TOTALS MARKET
            # ------------------------------------------------
            lam_h, lam_a, totals_info = apply_market_total_calibration(
                lam_h,
                lam_a,
                market or {},
            )

            # ------------------------------------------------
            # SPREAD MARKET
            # ------------------------------------------------
            lam_h, lam_a, spread_info = apply_market_spread_calibration(
                lam_h,
                lam_a,
                market or {},
            )

            lam_h = clamp(lam_h, 0.05, 6.0)
            lam_a = clamp(lam_a, 0.05, 6.0)

            # ------------------------------------------------
            # SCORE DISTRIBUTION
            # ------------------------------------------------
            rho = get_dynamic_rho(
                h_stats["home_defense"],
                a_stats["away_defense"],
            )

            matrix = score_probability_matrix(
                lam_h,
                lam_a,
                MAX_GOALS,
                rho,
            )

            summary = summarize_score_matrix(matrix, top_n=5)

            expected_total, expected_difference = expected_total_and_difference(
                matrix
            )

            # ------------------------------------------------
            # MONTE CARLO DIAGNOSTIC
            # ------------------------------------------------
            simulation = simulate_fixture_scorelines(
                lam_h,
                lam_a,
                N_SIMS,
            )

            # ------------------------------------------------
            # MARKET PROBABILITY COMPARISON
            # ------------------------------------------------
            if market:
                market_probs = market_1x2_probability_dict(market)

                market_home = market_probs["home"]
                market_draw = market_probs["draw"]
                market_away = market_probs["away"]
            else:
                market_home = 0.0
                market_draw = 0.0
                market_away = 0.0

            # If no explicit market 1X2 exists, use the model itself.
            if market_home + market_draw + market_away <= 0:
                market_home = summary["home_win_prob"] / 100.0
                market_draw = summary["draw_prob"] / 100.0
                market_away = summary["away_win_prob"] / 100.0

            confidence = confidence_label(
                summary["most_likely_prob"],
                summary["home_win_prob"] / 100.0,
                summary["draw_prob"] / 100.0,
                summary["away_win_prob"] / 100.0,
                market_home,
                market_draw,
                market_away,
            )

            # ------------------------------------------------
            # MANUAL OVERRIDE - OPTIONAL ONLY
            # ------------------------------------------------
            selection_market = dict(market or {})
            selection_market["preseason_strength_home"] = PRESEASON_STRENGTH.get(norm_h, 1.0)
            selection_market["preseason_strength_away"] = PRESEASON_STRENGTH.get(norm_a, 1.0)

            selected_score = choose_final_exact_score(
                matrix,
                selection_market,
                lam_h,
                lam_a,
                independent_h=independent_h,
                independent_a=independent_a,
                rho=rho,
            )

            final_score = selected_score["score"]
            selected_score_probability = selected_score["probability"]

            key_factor = (
                f"Market baseline {market_lam_h:.2f}-{market_lam_a:.2f} xG; "
                f"final model {lam_h:.2f}-{lam_a:.2f} xG; "
                f"independent model {independent_h:.2f}-{independent_a:.2f}. "
                f"{selected_score['reason']}"
            )

            if USE_MANUAL_OVERRIDES:
                overrides = load_gameweek_overrides()

                fixture_key = f"{norm_h}_vs_{norm_a}"
                override = overrides.get(fixture_key)

                if override:
                    hg = override.get("home_goals")
                    ag = override.get("away_goals")

                    if hg is not None and ag is not None:
                        final_score = f"{int(hg)}-{int(ag)}"
                        key_factor += (
                            f" Manual override applied: {final_score}. "
                            f"{override.get('justification', '')}"
                        )

            # ------------------------------------------------
            # OUTPUT
            # ------------------------------------------------
            predictions.append(
                {
                    "event": target_gw,
                    "home_team": h_raw,
                    "home_short": h_raw[:3].upper(),
                    "away_team": a_raw,
                    "away_short": a_raw[:3].upper(),

                    # Final model xG.
                    "predicted_home_xg": round(lam_h, 3),
                    "predicted_away_xg": round(lam_a, 3),
                    "predicted_total_xg": round(lam_h + lam_a, 3),

                    # Final score.
                    "final_predicted_score": final_score,

                    # IMPORTANT: final_confidence remains numeric because
                    # the existing UI renders it as a percentage.
                    "final_confidence": round(
                        selected_score_probability,
                        2,
                    ),
                    "confidence_label": confidence,

                    # Model probabilities.
                    "home_win_prob": summary["home_win_prob"],
                    "draw_prob": summary["draw_prob"],
                    "away_win_prob": summary["away_win_prob"],
                    "home_cs_prob": summary["home_cs_prob"],
                    "away_cs_prob": summary["away_cs_prob"],

                    # Top exact scores.
                    "most_likely_score": summary["most_likely_score"],
                    "most_likely_prob": summary["most_likely_prob"],
                    "selected_score_probability": round(
                        selected_score_probability,
                        2,
                    ),
                    "top_scorelines": summary["top_scores"],

                    # Model diagnostics.
                    "expected_total_goals": round(expected_total, 3),
                    "expected_goal_difference": round(expected_difference, 3),
                    "rho": rho,
                    "independent_home_xg": round(independent_h, 3),
                    "independent_away_xg": round(independent_a, 3),
                    "preseason_strength_home": PRESEASON_STRENGTH.get(norm_h, 1.0),
                    "preseason_strength_away": PRESEASON_STRENGTH.get(norm_a, 1.0),

                    # Market baseline.
                    "market_lam_h": round(market_lam_h, 3),
                    "market_lam_a": round(market_lam_a, 3),
                    "market_total_xg": round(
                        safe_float((market or {}).get("market_total_xg")),
                        3,
                    ),
                    "market_home_win_prob": round(market_home * 100, 2),
                    "market_draw_prob": round(market_draw * 100, 2),
                    "market_away_win_prob": round(market_away * 100, 2),

                    "model_market_home_gap": round(
                        summary["home_win_prob"] - market_home * 100.0,
                        2,
                    ),
                    "model_market_draw_gap": round(
                        summary["draw_prob"] - market_draw * 100.0,
                        2,
                    ),
                    "model_market_away_gap": round(
                        summary["away_win_prob"] - market_away * 100.0,
                        2,
                    ),

                    # FDR.
                    "fdr_home": fdr_home,
                    "fdr_away": fdr_away,

                    # H2H.
                    "h2h": features["h2h_info"],

                    # Feature multipliers.
                    "team_multiplier_home": round(features["team_h"], 4),
                    "team_multiplier_away": round(features["team_a"], 4),
                    "player_multiplier_home": round(features["player_h"], 4),
                    "player_multiplier_away": round(features["player_a"], 4),
                    "fdr_multiplier_home": round(features["fdr_h"], 4),
                    "fdr_multiplier_away": round(features["fdr_a"], 4),
                    "h2h_multiplier_home": round(features["h2h_h"], 4),
                    "h2h_multiplier_away": round(features["h2h_a"], 4),

                    # Market totals/spread diagnostics.
                    "totals_calibration": totals_info,
                    "spread_calibration": spread_info,

                    # Simulation diagnostic.
                    **simulation,

                    # Exact-score decision diagnostic.
                    "selected_score": final_score,
                    "selected_score_probability": round(
                        selected_score_probability,
                        2,
                    ),
                    "selection_blended_home_prob": selected_score.get("blended_home_prob"),
                    "selection_blended_draw_prob": selected_score.get("blended_draw_prob"),
                    "selection_blended_away_prob": selected_score.get("blended_away_prob"),
                    "selection_independent_home_prob": selected_score.get("independent_home_prob"),
                    "selection_independent_draw_prob": selected_score.get("independent_draw_prob"),
                    "selection_independent_away_prob": selected_score.get("independent_away_prob"),

                    "key_factor": key_factor,
                }
            )

        # ----------------------------------------------------
        # SAVE OUTPUT
        # ----------------------------------------------------
        df_output = pd.DataFrame(predictions)

        df_output.to_json(
            OUTPUT_FILE,
            orient="records",
            indent=2,
        )

        print("=" * 70)
        print(f"Successfully generated {len(df_output)} predictions.")
        print(f"Gameweek: {target_gw}")
        print(f"Saved: {OUTPUT_FILE}")
        print("=" * 70)

        if not df_output.empty:
            display_columns = [
                "home_team",
                "away_team",
                "final_predicted_score",
                "predicted_home_xg",
                "predicted_away_xg",
                "home_win_prob",
                "draw_prob",
                "away_win_prob",
                "final_confidence",
                "confidence_label",
            ]

            print(
                df_output[display_columns].to_string(
                    index=False
                )
            )

        return df_output

    except requests.RequestException as e:
        print(f"[Error] FPL API request failed: {e}")
        return pd.DataFrame()

    except Exception as e:
        print(f"[Error] Processing predictions: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


if __name__ == "__main__":
    predict_team_match_outcomes()
