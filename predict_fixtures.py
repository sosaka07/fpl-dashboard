"""Premier League fixture prediction model — Score Distribution v3.2.

Combines the independent football baseline with bookmaker market information,
team/FDR context, player attacking quality, clean-sheet context, meaningful H2H
and live team form. Market information remains the strongest external anchor, with evidence-aware authority.

Do not add player-, team- or fixture-specific prediction hacks here. Aliases and
historical recovery metadata are acceptable; prediction logic must stay generic."""

import os
import json
import re
import math
import requests
import numpy as np
import pandas as pd

from scipy.stats import poisson, nbinom
from dynamic_fdr import load_dynamic_team_ratings, effective_fdr
from validate_scoreline_calibration import poisson_conditional


# ============================================================
# PREMIER LEAGUE EXACT SCORE PREDICTOR
# ============================================================
#
# MODEL PHILOSOPHY
#
# 1. Last-season team performance is the football baseline.
# 2. FDR adjusts the quality/context of the fixture.
# 3. Top-15 player xG/xA provides attacking personnel strength.
# 4. Clean-sheet data provides a secondary defensive signal.
# 5. H2H is used only when there is meaningful history.
# 6. Market fixture xG is a strong independent external signal.
# 7. Market 1X2 calibrates the final outcome distribution.
# 8. Totals and Asian spread calibrate goal environment/margin.
# 9. Exact score is selected LAST from the full calibrated distribution.
#
# Important:
# The model does NOT hardcode Arsenal, Everton, Chelsea,
# Ipswich, Sunderland, etc.
#
# Every fixture goes through the same logic.
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "premier_league_data"

MARKET_FILE = "market_odds.json"

OUTPUT_FILE = "fpl_fixture_predictions.json"

# Permanent audit file. The first prediction saved for a Gameweek/fixture is
# preserved as the canonical pre-deadline model prediction.
FIXTURE_HISTORY_FILE = "fixture_prediction_history.json"
FIXTURE_CALIBRATION_FILE = "fixture_model_calibration.json"
FPL_ACTUAL_HISTORY_FILE = "fpl_actual_history_26_27.json"

OVERRIDES_FILE = "gameweek_overrides.json"

# None = automatically detect next FPL gameweek.
# Set to an integer such as 1 if you want a specific GW.
TARGET_GW = None

MAX_GOALS = 8

# Monte-Carlo simulation.
N_SIMS = 10000

RANDOM_SEED = 42

# ------------------------------------------------------------
# MODEL WEIGHTS
# ------------------------------------------------------------

# Market/model base blend.
#
# The market remains the single strongest external source, but the independent
# football model now has enough base authority to express a meaningful opinion.
MARKET_FIXTURE_WEIGHT = 0.55
INDEPENDENT_XG_WEIGHT = 0.45

# Evidence-aware adaptive market anchoring.
#
# 0.55 is the normal market share.
# 0.50 is permitted only when the football components are internally coherent
# and disagree with the market.
# Up to 0.72 is permitted when the football components are internally mixed,
# so noisy early-season disagreement does not overpower the market.
ADAPTIVE_MARKET_WEIGHT_MIN = 0.50
ADAPTIVE_MARKET_WEIGHT_MAX = 0.72
ADAPTIVE_DISAGREEMENT_SCALE = 0.30

# How strongly internal component agreement can change the base market share.
EVIDENCE_AWARE_MARKET_RELIEF_MAX = 0.05
EVIDENCE_AWARE_MARKET_BOOST_MAX = 0.17
EVIDENCE_INTERNAL_SIGNAL_MIN = 0.04
EVIDENCE_STRONG_CONSISTENCY = 0.67

# Maximum allowed independent-model deviation from the market team split
# after the independent xG pair has been rescaled to the market total.
# This prevents an independent model error from creating an implausibly
# inflated underdog scoring expectation.
MAX_INDEPENDENT_MARKET_SHARE_GAP = 0.22

# Player xG contribution inside independent model.
PLAYER_XG_BLEND_WEIGHT = 0.35

# Small, bounded personnel-quality modifier built from player xG/xA per 90.
# This captures attacking ceiling/concentration that a simple team aggregate can
# miss, while avoiding double-counting the main PLAYER_XG_BLEND_WEIGHT signal.
PLAYER_ATTACK_PROFILE_WEIGHT = 0.10
PLAYER_ATTACK_PROFILE_MOD_MIN = 0.94
PLAYER_ATTACK_PROFILE_MOD_MAX = 1.06

# Goal-count dispersion is team- and matchup-aware. The previous version
# widened both teams too similarly, which could make a dominant favourite LESS
# likely to win even when Dynamic FDR, live form and xG all moved in its favour.
#
# This version keeps the Negative-Binomial capability, but weak/scoreless sides
# do not automatically receive the same fat upper tail as an elite attack.
GOAL_DISPERSION_BASE = 0.025
GOAL_DISPERSION_MIN = 0.005
GOAL_DISPERSION_MAX = 0.14
GOAL_DISPERSION_PROFILE_WEIGHT = 0.055
GOAL_DISPERSION_HIGH_TOTAL_WEIGHT = 0.012
GOAL_DISPERSION_LOW_TOTAL_WEIGHT = 0.010
GOAL_DISPERSION_LIVE_ATTACK_WEIGHT = 0.055
GOAL_DISPERSION_STRENGTH_EDGE_WEIGHT = 0.020

# Score Distribution v3: sample-gated team scoring volatility alters the SHAPE
# of the goal distribution without changing the expected-goal mean.
GOAL_DISPERSION_VOLATILITY_WEIGHT = 0.045
GOAL_DISPERSION_ZERO_RATE_WEIGHT = 0.020
GOAL_DISPERSION_HIGH_SCORE_RATE_WEIGHT = 0.025

# Evidence-aware clean-sheet calibration.
CS_LIVE_MAX_AUTHORITY = 0.20
CS_MAX_ABSOLUTE_SHIFT = 0.07
CS_MIN_PROBABILITY = 0.04
CS_MAX_PROBABILITY = 0.78
CS_MATRIX_IPF_ITERATIONS = 16

# Headline outcome conviction. This is not a favourite-forcing rule: it combines
# the final calibrated 1X2 view with the independent model, xG edge, Dynamic FDR
# strength edge and current-season form. Draw is retained when those signals
# are genuinely balanced.
REPRESENTATIVE_CONVICTION_MIN = 0.070
REPRESENTATIVE_DRAW_COMPETITIVE_GAP = 0.045
REPRESENTATIVE_RAZOR_CLOSE_SIDE_GAP = 0.055
REPRESENTATIVE_RAZOR_CLOSE_XG_GAP = 0.22

# Clean-sheet information is a secondary defensive signal.
CLEAN_SHEET_BLEND_WEIGHT = 0.15

# Market-derived team form contribution.
MARKET_FORM_BLEND_WEIGHT = 0.00

# H2H is deliberately small.
H2H_WEIGHT = 0.08

# FDR effect.
FDR_STRENGTH = 0.10

# Home advantage belongs mainly to the independent model.
# Market xG already contains the market's view of home advantage.
HOME_ADVANTAGE = 1.05

# Current-season home advantage is learned only as a small residual around the
# established baseline. The historical league home/away scoring environment
# already contains venue effects, so this layer is deliberately slow and bounded.
HOME_ADVANTAGE_PRIOR_MATCHES = 100.0
HOME_ADVANTAGE_MIN = 1.00
HOME_ADVANTAGE_MAX = 1.07

# Lineup availability is a residual modifier only. Bookmaker odds already
# incorporate team news, so missing/doubtful players are allowed to move the
# football-only lambdas by only a few percent. No player is hardcoded.
LINEUP_ATTACK_MAX_PENALTY = 0.05
LINEUP_DEFENCE_MAX_PENALTY = 0.05
LINEUP_ABSENCE_AMPLIFIER = 1.60

# Adaptive Dixon-Coles low-score dependence. The existing -0.05 value remains
# the prior; completed pre-deadline fixture predictions only nudge it gradually.
DIXON_COLES_RHO_PRIOR = -0.05
DIXON_COLES_RHO_MIN = -0.12
DIXON_COLES_RHO_MAX = 0.02
DIXON_COLES_RHO_PRIOR_MATCHES = 80.0
DIXON_COLES_RHO_MIN_SAMPLES = 20
DIXON_COLES_RHO_GRID_STEP = 0.0025
DIXON_COLES_DEFENCE_OFFSET = 0.03


# ------------------------------------------------------------
# SCORE DISTRIBUTION CALIBRATION
# ------------------------------------------------------------

# Market 1X2 is a strong external calibration signal, but it does
# not replace the football model. These weights determine how much
# the market outcome distribution influences the final distribution.
SCORE_MARKET_WEIGHT = 0.40
SCORE_MODEL_WEIGHT = 0.60

# The football-model side of the 60/40 model-market blend is itself an
# ensemble of two genuinely different engines:
#   - analytical distribution model
#   - independent Monte Carlo model
# Monte Carlo does NOT sample the analytical/calibrated score matrix.
FOOTBALL_ANALYTIC_WEIGHT = 0.55
FOOTBALL_MONTE_CARLO_WEIGHT = 0.45

# Independent Monte Carlo input model. These weights construct MC-only scoring
# rates from football evidence before the stochastic Gamma-Poisson simulation.
# No market input is used here.
MC_DYNAMIC_FDR_WEIGHT = 0.30
MC_LIVE_FORM_WEIGHT = 0.25
MC_INDEPENDENT_ATTACK_WEIGHT = 0.25
MC_PLAYER_PROFILE_WEIGHT = 0.10
MC_H2H_WEIGHT = 0.05
MC_HOME_ADVANTAGE_WEIGHT = 0.05

# Maximum number of proportional-fitting passes used to make the
# scoreline matrix consistent with the final 1X2 probabilities.
SCORE_CALIBRATION_ITERATIONS = 8

# Representative scoreline is no longer hard-conditioned on the winning H/D/A
# category. Historical GW2-5 review showed that hard conditioning collapsed many
# close away leans into 0-1. Instead, exact-score probability from both engines
# leads the decision, with only a small coherence bonus for matching the leading
# H/D/A category. This keeps score predictions probabilistic rather than forced.
SCORE_OUTCOME_COHERENCE_BONUS = 0.15

# Score Distribution v4.1: representative-score performance profile.
# The underlying probability distribution remains untouched. These values only
# help choose a believable single headline score from several near-equal cells.
# Completed-match team performance and xG process automatically refresh each GW.
SCORE_PROFILE_MIN_SHARE = 0.15
SCORE_PROFILE_MAX_SHARE = 0.35
SCORE_PROFILE_DISTANCE_WEIGHT = 0.22
SCORE_PROFILE_MIN_MATCHES = 2
SCORE_PROFILE_TOP_N_DIAGNOSTIC = 5

# Minimum market probability required before using market calibration.
MIN_VALID_MARKET_PROBABILITY = 0.001

# ------------------------------------------------------------
# PROMOTED TEAM ADJUSTMENTS
# ------------------------------------------------------------

PROMOTED_ATTACK_DISCOUNT = 0.80

PROMOTED_DEFENSE_PENALTY = 1.20

# The market is the anchor for the fixture total-goal environment.
# Independent football evidence changes the team split, not the total.
MARKET_TOTAL_ANCHOR = True


# ------------------------------------------------------------
# LIVE 26/27 TEAM PERFORMANCE
# ------------------------------------------------------------
# [KEYWORD: LIVE_TEAM_FORM_STREAM]
#
# The independent fixture model must learn from completed 26/27 league matches,
# but one result must never erase the established prior. These weights are
# intentionally bounded and grow only as the sample becomes meaningful.
#
# Approximate live authority:
#   1 match  -> 8%
#   5 matches -> 30%
#   10 matches -> 50%
#   20 matches -> 72%
#
# The market layer is NOT changed by this feature. This stream only updates the
# independent football model before the existing market ensemble is applied.
LIVE_TEAM_WEIGHT_MATCH_1 = 0.08
LIVE_TEAM_WEIGHT_MATCH_5 = 0.30
LIVE_TEAM_WEIGHT_MATCH_10 = 0.50
LIVE_TEAM_WEIGHT_MATCH_20 = 0.72
LIVE_TEAM_WEIGHT_MAX = 0.75

# Extreme one-match scorelines are capped before blending. The influence still
# grows naturally as more matches accumulate.
LIVE_TEAM_FACTOR_MIN = 0.55
LIVE_TEAM_FACTOR_MAX = 1.45

# Current-season process form: expected goals are less outcome-noisy than raw
# goals, so when archived FPL xG is available it carries the larger share of
# the live attack/defence signal. This REPLACES part of the goals-only signal;
# it does not add extra live-form authority.
LIVE_XG_PROCESS_SHARE = 0.65
LIVE_XG_PROCESS_FACTOR_MIN = 0.60
LIVE_XG_PROCESS_FACTOR_MAX = 1.40

# Within the xG-process stream, use an opponent-adjusted latent attack/defence
# estimate rather than trusting raw xG averages alone. This does NOT add extra
# live-form authority; it only improves the quality of the existing xG signal.
LIVE_XG_LATENT_SHARE = 0.70
LIVE_XG_LATENT_PRIOR_MATCHES = 3.0
LIVE_XG_LATENT_RECENCY_DECAY = 0.90
LIVE_XG_LATENT_ITERATIONS = 8
LIVE_XG_LATENT_FACTOR_MIN = 0.70
LIVE_XG_LATENT_FACTOR_MAX = 1.30


# ============================================================
# TEAM ALIASES
# ============================================================

TEAM_ALIASES = {
    "arsenal": ["arsenal"],

    "aston villa": [
        "aston villa",
        "villa",
    ],

    "bournemouth": [
        "bournemouth",
    ],

    "brentford": [
        "brentford",
    ],

    "brighton": [
        "brighton",
        "brighton hove albion",
        "brighton and hove albion",
    ],

    "burnley": [
        "burnley",
    ],

    "chelsea": [
        "chelsea",
    ],

    "coventry": [
        "coventry",
        "coventry city",
    ],

    "crystal palace": [
        "crystal palace",
        "palace",
    ],

    "everton": [
        "everton",
    ],

    "fulham": [
        "fulham",
    ],

    "hull": [
        "hull",
        "hull city",
    ],

    "ipswich": [
        "ipswich",
        "ipswich town",
    ],

    "leeds": [
        "leeds",
        "leeds united",
    ],

    "leicester": [
        "leicester",
        "leicester city",
    ],

    "liverpool": [
        "liverpool",
    ],

    "luton": [
        "luton",
        "luton town",
    ],

    "manchester city": [
        "man city",
        "manchester city",
    ],

    "manchester united": [
        "man utd",
        "man united",
        "manchester united",
        "manchester utd",
    ],

    "newcastle": [
        "newcastle",
        "newcastle united",
    ],

    "norwich": [
        "norwich",
        "norwich city",
    ],

    "nottingham forest": [
        "nott'm forest",
        "nottm forest",
        "nottingham forest",
        "forest",
    ],

    "sheffield united": [
        "sheffield utd",
        "sheffield united",
    ],

    "southampton": [
        "southampton",
        "saints",
    ],

    "sunderland": [
        "sunderland",
    ],

    "tottenham": [
        "spurs",
        "tottenham",
        "tottenham hotspur",
    ],

    "watford": [
        "watford",
    ],

    "west brom": [
        "west brom",
        "west bromwich albion",
        "west bromwich",
    ],

    "west ham": [
        "west ham",
        "west ham united",
    ],

    "wolves": [
        "wolves",
        "wolverhampton",
        "wolverhampton wanderers",
    ],
}


_ALIAS_LOOKUP = {}

for _canonical, _aliases in TEAM_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_LOOKUP[_alias] = _canonical


# ============================================================
# GENERAL UTILITIES
# ============================================================

def safe_float(value, default=0.0):
    try:
        if value is None:
            return default

        if isinstance(value, str):
            value = value.strip()

            if not value:
                return default

            value = value.replace("%", "")

        return float(value)

    except Exception:
        return default


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def normalize_probs(values):
    """
    Normalize a list of non-negative probabilities.
    """
    cleaned = [max(0.0, safe_float(v, 0.0)) for v in values]

    total = sum(cleaned)

    if total <= 0:
        return [1.0 / len(cleaned)] * len(cleaned)

    return [v / total for v in cleaned]


def canonical_team_key(name):
    if not name:
        return ""

    cleaned = str(name).lower().strip()

    cleaned = re.sub(r"\bafc\b", "", cleaned)
    cleaned = re.sub(r"\bfc\b", "", cleaned)

    cleaned = cleaned.replace("&", " ")
    cleaned = cleaned.replace("'", "")

    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return _ALIAS_LOOKUP.get(cleaned, cleaned)


# ============================================================
# MARKET DATA
# ============================================================

def normalize_market_record(item):
    """
    Preserve ALL useful market information.

    Older versions of this script only loaded market lambdas and
    1X2 probabilities. That meant totals, spreads and raw bookmaker
    odds were silently discarded.
    """

    if not isinstance(item, dict):
        return None

    home = canonical_team_key(item.get("home_team", ""))
    away = canonical_team_key(item.get("away_team", ""))

    if not home or not away:
        return None

    record = {
        "home_team": item.get("home_team", ""),
        "away_team": item.get("away_team", ""),

        "market_lam_h": safe_float(
            item.get("market_lam_h"),
            0.0,
        ),

        "market_lam_a": safe_float(
            item.get("market_lam_a"),
            0.0,
        ),

        "market_total_xg": safe_float(
            item.get("market_total_xg"),
            0.0,
        ),

        "market_total_line": safe_float(
            item.get("market_total_line"),
            None,
        ),

        "market_total_method": str(
            item.get("market_total_method", "") or ""
        ),

        "market_lambda_method": str(
            item.get("market_lambda_method", "") or ""
        ),

        "p_home_win": safe_float(
            item.get("p_home_win"),
            0.0,
        ),

        "p_draw": safe_float(
            item.get("p_draw"),
            0.0,
        ),

        "p_away_win": safe_float(
            item.get("p_away_win"),
            0.0,
        ),

        "raw_h2h_odds": (
            item.get("raw_h2h_odds", {})
            if isinstance(item.get("raw_h2h_odds", {}), dict)
            else {}
        ),

        "totals_lines": (
            item.get("totals_lines", [])
            if isinstance(item.get("totals_lines", []), list)
            else []
        ),

        "spreads_lines": (
            item.get("spreads_lines", [])
            if isinstance(item.get("spreads_lines", []), list)
            else []
        ),

        "btts_odds": (
            item.get("btts_odds", {})
            if isinstance(item.get("btts_odds", {}), dict)
            else {}
        ),

        "bookmaker_used": item.get(
            "bookmaker_used",
            "",
        ),

        "last_update": item.get(
            "last_update",
            "",
        ),
    }

    return record


def load_market_data(file_path=MARKET_FILE):
    """
    Load the complete market dataset.

    Returns:
        {(home_key, away_key): market_record}
    """

    if not os.path.exists(file_path):
        print(
            f"[Warning] Market file '{file_path}' not found. "
            "Predictions will use the independent model."
        )

        return {}

    try:
        with open(
            file_path,
            "r",
            encoding="utf-8",
        ) as f:
            raw_data = json.load(f)

    except Exception as e:
        print(
            f"[Warning] Failed to read {file_path}: {e}"
        )

        return {}

    if isinstance(raw_data, dict):
        raw_data = raw_data.get(
            "fixtures",
            raw_data.get("data", []),
        )

    if not isinstance(raw_data, list):
        return {}

    lookup = {}

    for item in raw_data:
        record = normalize_market_record(item)

        if record is None:
            continue

        h = canonical_team_key(
            record["home_team"]
        )

        a = canonical_team_key(
            record["away_team"]
        )

        lookup[(h, a)] = record

    return lookup


# ============================================================
# MARKET 1X2
# ============================================================

def raw_h2h_market_probabilities(market):
    """
    Convert bookmaker 1X2 decimal odds into normalized implied
    probabilities.

    This is NOT used as a replacement for p_home_win/p_draw/
    p_away_win. It is an additional bookmaker signal.
    """

    if not isinstance(market, dict):
        return None

    odds = market.get(
        "raw_h2h_odds",
        {},
    )

    if not isinstance(odds, dict) or not odds:
        return None

    home_name = canonical_team_key(
        market.get("home_team", "")
    )

    away_name = canonical_team_key(
        market.get("away_team", "")
    )

    home_odd = None
    away_odd = None
    draw_odd = None

    for name, price in odds.items():

        p = safe_float(price, 0.0)

        if p <= 1.0:
            continue

        key = canonical_team_key(name)

        if key == home_name:
            home_odd = p

        elif key == away_name:
            away_odd = p

        elif key == "draw":
            draw_odd = p

    if (
        home_odd is None
        or away_odd is None
        or draw_odd is None
    ):
        return None

    raw = [
        1.0 / home_odd,
        1.0 / draw_odd,
        1.0 / away_odd,
    ]

    probs = normalize_probs(raw)

    return {
        "home": probs[0],
        "draw": probs[1],
        "away": probs[2],
    }


def market_1x2_probability_dict(market):
    """
    Produce the final market 1X2 probabilities.

    Primary source:
        p_home_win / p_draw / p_away_win

    Secondary source:
        raw bookmaker 1X2 odds.

    The explicit probability fields remain dominant.
    """

    if not isinstance(market, dict):
        return {
            "home": 1 / 3,
            "draw": 1 / 3,
            "away": 1 / 3,
        }

    explicit = [
        safe_float(
            market.get("p_home_win"),
            0.0,
        ),

        safe_float(
            market.get("p_draw"),
            0.0,
        ),

        safe_float(
            market.get("p_away_win"),
            0.0,
        ),
    ]

    if sum(explicit) > 0:
        explicit = normalize_probs(explicit)

    else:
        explicit = [
            1 / 3,
            1 / 3,
            1 / 3,
        ]

    raw_probs = raw_h2h_market_probabilities(
        market
    )

    if raw_probs is None:
        final = explicit

    else:
        # Explicit market probabilities are the main signal.
        # Bookmaker odds provide a secondary cross-check.
        final = normalize_probs(
            [
                0.80 * explicit[0]
                + 0.20 * raw_probs["home"],

                0.80 * explicit[1]
                + 0.20 * raw_probs["draw"],

                0.80 * explicit[2]
                + 0.20 * raw_probs["away"],
            ]
        )

    return {
        "home": final[0],
        "draw": final[1],
        "away": final[2],
    }


# ============================================================
# MARKET TOTALS
# ============================================================

def get_totals_signal(market):
    """
    Read the bookmaker's MAIN Over/Under pair and return its de-vigged
    directional probabilities.

    If multiple total lines are present, prefer a complete Over/Under pair
    with prices closest to an even market rather than blindly taking the
    first line returned by the API.
    """

    if not isinstance(market, dict):
        return {
            "point": None,
            "over_prob": 0.5,
            "under_prob": 0.5,
        }

    lines = market.get("totals_lines", [])
    if not isinstance(lines, list):
        lines = []

    grouped = {}

    for item in lines:
        if not isinstance(item, dict):
            continue

        point = safe_float(item.get("point"), None)
        price = safe_float(item.get("price"), None)
        name = str(item.get("name", "")).strip().lower()

        if (
            point is None
            or price is None
            or price <= 1.0
            or name not in {"over", "under"}
        ):
            continue

        grouped.setdefault(point, {})[name] = price

    candidates = []

    for point, prices in grouped.items():
        if "over" not in prices or "under" not in prices:
            continue

        # Main lines are usually the pair closest to even money.
        balance = abs(math.log(prices["over"] / prices["under"]))
        candidates.append((balance, point, prices))

    if not candidates:
        return {
            "point": None,
            "over_prob": 0.5,
            "under_prob": 0.5,
        }

    candidates.sort(key=lambda x: x[0])
    _, point, prices = candidates[0]

    probs = normalize_probs([
        1.0 / prices["over"],
        1.0 / prices["under"],
    ])

    return {
        "point": point,
        "over_prob": probs[0],
        "under_prob": probs[1],
    }


# ============================================================
# MARKET SPREAD / ASIAN HANDICAP
# ============================================================

def market_spread_point(market):
    """
    Return expected HOME goal-margin target.

    Example:

        Everton -0.25
            -> +0.25 expected home margin

        Liverpool away +0.50
            -> +0.50 home target interpretation handled
               through the away line.

    We identify the team by name rather than assuming line order.
    """

    if not isinstance(market, dict):
        return None

    lines = market.get(
        "spreads_lines",
        [],
    )

    if not isinstance(lines, list):
        return None

    home_key = canonical_team_key(
        market.get("home_team", "")
    )

    away_key = canonical_team_key(
        market.get("away_team", "")
    )

    home_point = None
    away_point = None

    for item in lines:

        if not isinstance(item, dict):
            continue

        point = safe_float(
            item.get("point"),
            None,
        )

        price = safe_float(
            item.get("price"),
            None,
        )

        if (
            point is None
            or price is None
            or price <= 1.0
        ):
            continue

        name = canonical_team_key(
            item.get("name", "")
        )

        if name == home_key:
            home_point = point

        elif name == away_key:
            away_point = point

    if home_point is not None:
        return -home_point

    if away_point is not None:
        return away_point

    return None


# ============================================================
# MARKET XG CALIBRATION
# ============================================================

def calibrate_market_xg(
    lam_h,
    lam_a,
    market,
):
    """
    Apply only SECONDARY market constraints after the football-model xG and
    fixture market xG have already been blended.

    New market_odds.json records produced by the upgraded odds_calibration.py
    already infer total xG from the Asian total and split home/away lambdas by
    fitting 1X2 + Asian handicap. In that case we deliberately DO NOT apply
    the same total/spread information again here.

    Older market files remain backwards-compatible and still receive the
    previous gentle totals/spread refinement.
    """

    if not isinstance(market, dict) or not market:
        return max(0.05, lam_h), max(0.05, lam_a)

    market_total = safe_float(market.get("market_total_xg"), 0.0)

    # blend_xg_evidence already anchors the final total to market xG.
    if market_total > 0:
        pass

    total_method = str(market.get("market_total_method", "") or "").lower()
    lambda_method = str(market.get("market_lambda_method", "") or "").lower()

    total_already_fitted = total_method.startswith("asian_total_fit")
    spread_already_fitted = lambda_method.startswith("joint_1x2_spread_fit")

    # Backwards compatibility for old market_odds.json files only.
    if not total_already_fitted:
        totals = get_totals_signal(market)
        over_edge = totals["over_prob"] - totals["under_prob"]
        if abs(over_edge) > 0.01:
            total_multiplier = clamp(
                1.0 + over_edge * 0.04,
                0.985,
                1.015,
            )
            lam_h *= total_multiplier
            lam_a *= total_multiplier

    # Backwards compatibility for old lambdas that did not already use spread.
    if not spread_already_fitted:
        spread_target = market_spread_point(market)
        if spread_target is not None:
            current_difference = lam_h - lam_a
            correction = clamp(
                (spread_target - current_difference) * 0.03,
                -0.08,
                0.08,
            )
            total = max(lam_h + lam_a, 0.20)
            lam_h = max(0.05, lam_h + correction / 2.0)
            lam_a = max(0.05, lam_a - correction / 2.0)
            new_total = lam_h + lam_a
            if new_total > 0:
                lam_h *= total / new_total
                lam_a *= total / new_total

    return max(0.05, lam_h), max(0.05, lam_a)


# ============================================================
# MARKET / FOOTBALL XG ENSEMBLE
# ============================================================

def _signal_sign(value, threshold=EVIDENCE_INTERNAL_SIGNAL_MIN):
    value = safe_float(value, 0.0)
    if value > threshold:
        return 1
    if value < -threshold:
        return -1
    return 0


def _dynamic_momentum(team_name, dynamic_payload):
    """
    Current Dynamic-FDR movement relative to that team's own starting prior.

    This is intentionally momentum rather than absolute team strength because
    long-run strength is already present inside the independent xG baseline.
    Positive = team has strengthened; negative = team has weakened.
    """
    if not isinstance(dynamic_payload, dict):
        return 0.0

    teams = dynamic_payload.get("teams", {}) or {}
    key = canonical_team_key(team_name)
    entry = teams.get(key, {}) if isinstance(teams, dict) else {}

    if not isinstance(entry, dict):
        return 0.0

    current = safe_float(entry.get("prediction_model_fdr"), 3.0)
    start = safe_float(
        entry.get("model_start_fdr", entry.get("official_prior_fdr")),
        current,
    )
    return current - start


def blend_xg_evidence(
    lam_h_independent,
    lam_a_independent,
    market,
    *,
    live_h=None,
    live_a=None,
    live_h_weight=0.0,
    live_a_weight=0.0,
    dynamic_home_momentum=0.0,
    dynamic_away_momentum=0.0,
):
    """
    Evidence-aware market / football xG ensemble.

    The market remains the base anchor at 55%, but disagreement no longer
    automatically means "trust the market more".

    Internal football direction is assessed from:
      1. the independent xG split;
      2. current-season live attack/defence direction;
      3. Dynamic-FDR momentum relative to each team's starting prior.

    If those components are coherent and collectively disagree with the market,
    market authority may fall as low as 50%. If they are internally conflicted,
    market authority may rise as high as 72%.

    The market total-goal environment remains the common total anchor; only the
    home/away allocation is blended here.
    """
    ind_h = max(0.05, safe_float(lam_h_independent, 0.05))
    ind_a = max(0.05, safe_float(lam_a_independent, 0.05))

    neutral_diag = {
        "market_weight": 0.0,
        "model_weight": 1.0,
        "market_model_disagreement": False,
        "market_direction": 0.0,
        "independent_direction": 0.0,
        "live_direction": 0.0,
        "dynamic_momentum_direction": 0.0,
        "internal_direction": 0.0,
        "internal_signal_consistency": 1.0,
        "share_gap": 0.0,
        "weight_reason": "no_market_available",
    }

    if not isinstance(market, dict) or not market:
        return ind_h, ind_a, neutral_diag

    market_h = safe_float(market.get("market_lam_h"), 0.0)
    market_a = safe_float(market.get("market_lam_a"), 0.0)
    market_total = safe_float(market.get("market_total_xg"), 0.0)

    if market_h <= 0 or market_a <= 0:
        return ind_h, ind_a, neutral_diag

    if market_total <= 0:
        market_total = market_h + market_a

    independent_total = ind_h + ind_a

    # Preserve the independent model's team split while putting both sources
    # onto the same total-goal environment.
    if independent_total > 0 and market_total > 0:
        scale = market_total / independent_total
        scaled_ind_h = ind_h * scale
        scaled_ind_a = ind_a * scale
    else:
        scaled_ind_h, scaled_ind_a = ind_h, ind_a

    market_share_h = market_h / max(market_total, 0.10)
    independent_share_h = scaled_ind_h / max(market_total, 0.10)
    share_gap = abs(independent_share_h - market_share_h)

    # ------------------------------------------------------------
    # COMPONENT DIRECTIONS
    # ------------------------------------------------------------
    # Positive = home-side evidence. Negative = away-side evidence.
    market_direction = math.tanh((market_h - market_a) / 1.25)
    independent_direction = math.tanh(
        (scaled_ind_h - scaled_ind_a) / 1.25
    )

    live_h_attack = safe_float(
        live_h.get("attack_factor", 1.0) if isinstance(live_h, dict) else 1.0,
        1.0,
    )
    live_a_attack = safe_float(
        live_a.get("attack_factor", 1.0) if isinstance(live_a, dict) else 1.0,
        1.0,
    )
    live_h_def = safe_float(
        live_h.get("defence_factor", 1.0) if isinstance(live_h, dict) else 1.0,
        1.0,
    )
    live_a_def = safe_float(
        live_a.get("defence_factor", 1.0) if isinstance(live_a, dict) else 1.0,
        1.0,
    )

    live_authority = clamp(
        0.5 * (
            safe_float(live_h_weight, 0.0)
            + safe_float(live_a_weight, 0.0)
        ) / 0.50,
        0.0,
        1.0,
    )
    live_raw_direction = (
        (live_h_attack - live_a_attack)
        + (live_a_def - live_h_def)
    )
    live_direction = math.tanh(live_raw_direction) * live_authority

    # Dynamic-FDR uses *movement from prior*, not absolute strength, to avoid
    # counting the long-run team-strength prior twice.
    dynamic_raw = safe_float(dynamic_home_momentum, 0.0) - safe_float(
        dynamic_away_momentum, 0.0
    )
    dynamic_momentum_direction = math.tanh(dynamic_raw / 0.25)

    # Independent xG is the primary internal component; live form and Dynamic
    # momentum confirm or challenge it.
    internal_components = [
        ("independent", independent_direction, 0.55),
        ("live", live_direction, 0.25),
        ("dynamic", dynamic_momentum_direction, 0.20),
    ]

    active = [
        (name, value, weight)
        for name, value, weight in internal_components
        if abs(value) >= EVIDENCE_INTERNAL_SIGNAL_MIN
    ]

    if active:
        weighted_sum = sum(value * weight for _, value, weight in active)
        weight_sum = sum(weight for _, _, weight in active)
        internal_direction = weighted_sum / max(weight_sum, 1e-9)

        consensus_sign = _signal_sign(internal_direction)
        aligned_weight = sum(
            weight
            for _, value, weight in active
            if _signal_sign(value) == consensus_sign
        )
        internal_signal_consistency = (
            aligned_weight / weight_sum if consensus_sign != 0 else 0.0
        )
    else:
        internal_direction = 0.0
        internal_signal_consistency = 0.0

    market_sign = _signal_sign(market_direction)
    internal_sign = _signal_sign(internal_direction)

    market_model_disagreement = (
        market_sign != 0
        and internal_sign != 0
        and market_sign != internal_sign
    )

    disagreement_strength = clamp(
        share_gap / max(ADAPTIVE_DISAGREEMENT_SCALE, 0.01),
        0.0,
        1.0,
    )

    # ------------------------------------------------------------
    # EVIDENCE-AWARE MARKET AUTHORITY
    # ------------------------------------------------------------
    adaptive_market_weight = MARKET_FIXTURE_WEIGHT
    weight_reason = "base_55_45"

    if market_model_disagreement:
        if (
            internal_signal_consistency >= EVIDENCE_STRONG_CONSISTENCY
            and abs(internal_direction) >= 0.10
        ):
            # Coherent football model gets room to disagree.
            relief = (
                EVIDENCE_AWARE_MARKET_RELIEF_MAX
                * disagreement_strength
                * internal_signal_consistency
            )
            adaptive_market_weight -= relief
            weight_reason = "coherent_internal_signals_against_market"
        else:
            # The football components disagree among themselves, so market gets
            # extra authority rather than a noisy internal signal deciding.
            boost = (
                EVIDENCE_AWARE_MARKET_BOOST_MAX
                * disagreement_strength
                * (1.0 - internal_signal_consistency)
            )
            adaptive_market_weight += boost
            weight_reason = "internal_conflict_market_protection"
    elif internal_signal_consistency < 0.60 and disagreement_strength > 0.10:
        boost = (
            0.08
            * disagreement_strength
            * (1.0 - internal_signal_consistency)
        )
        adaptive_market_weight += boost
        weight_reason = "weak_internal_consistency"

    adaptive_market_weight = clamp(
        adaptive_market_weight,
        ADAPTIVE_MARKET_WEIGHT_MIN,
        ADAPTIVE_MARKET_WEIGHT_MAX,
    )
    adaptive_independent_weight = 1.0 - adaptive_market_weight

    # ------------------------------------------------------------
    # LIMIT EXTREME INDEPENDENT SPLIT DEVIATION
    # ------------------------------------------------------------
    bounded_independent_share_h = clamp(
        independent_share_h,
        market_share_h - MAX_INDEPENDENT_MARKET_SHARE_GAP,
        market_share_h + MAX_INDEPENDENT_MARKET_SHARE_GAP,
    )
    bounded_independent_share_h = clamp(
        bounded_independent_share_h,
        0.05,
        0.95,
    )
    bounded_independent_share_a = 1.0 - bounded_independent_share_h

    bounded_independent_h = market_total * bounded_independent_share_h
    bounded_independent_a = market_total * bounded_independent_share_a

    final_h = (
        adaptive_market_weight * market_h
        + adaptive_independent_weight * bounded_independent_h
    )
    final_a = (
        adaptive_market_weight * market_a
        + adaptive_independent_weight * bounded_independent_a
    )

    # Preserve the market total. This change is about allocation/side strength,
    # not globally inflating or deflating Premier League goal totals.
    final_total = final_h + final_a
    if final_total > 0 and market_total > 0:
        total_anchor = market_total / final_total
        final_h *= total_anchor
        final_a *= total_anchor

    diagnostics = {
        "market_weight": adaptive_market_weight,
        "model_weight": adaptive_independent_weight,
        "market_model_disagreement": market_model_disagreement,
        "market_direction": market_direction,
        "independent_direction": independent_direction,
        "live_direction": live_direction,
        "dynamic_momentum_direction": dynamic_momentum_direction,
        "internal_direction": internal_direction,
        "internal_signal_consistency": internal_signal_consistency,
        "share_gap": share_gap,
        "weight_reason": weight_reason,
    }

    return max(0.05, final_h), max(0.05, final_a), diagnostics


# ============================================================
# LOAD MARKET FIXTURE DATA
# ============================================================

def load_market_fixture_lambdas(
    file_path=MARKET_FILE,
):
    """
    Backwards-compatible name.

    It now returns the COMPLETE market fixture record rather
    than throwing away totals/spreads/bookmaker information.
    """

    return load_market_data(
        file_path
    )


# ============================================================
# MARKET FORM FACTORS
# ============================================================

def load_market_form_factors(
    file_path=MARKET_FILE,
    league_home_avg=1.4,
    league_away_avg=1.1,
):
    if not os.path.exists(file_path):
        return {}, {}

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8",
        ) as f:
            raw_data = json.load(f)

        if isinstance(raw_data, dict):
            raw_data = raw_data.get(
                "fixtures",
                raw_data.get("data", []),
            )

        team_market_attacks = {}
        team_market_defenses = {}

        for item in raw_data:

            record = normalize_market_record(
                item
            )

            if record is None:
                continue

            h_team = canonical_team_key(
                record["home_team"]
            )

            a_team = canonical_team_key(
                record["away_team"]
            )

            m_lam_h = safe_float(
                record.get("market_lam_h"),
                league_home_avg,
            )

            m_lam_a = safe_float(
                record.get("market_lam_a"),
                league_away_avg,
            )

            team_market_attacks.setdefault(
                h_team,
                [],
            ).append(
                m_lam_h
            )

            team_market_defenses.setdefault(
                h_team,
                [],
            ).append(
                m_lam_a
            )

            team_market_attacks.setdefault(
                a_team,
                [],
            ).append(
                m_lam_a
            )

            team_market_defenses.setdefault(
                a_team,
                [],
            ).append(
                m_lam_h
            )

        market_attack_form = {
            team:
                np.mean(values)
                / max(league_home_avg, 0.1)
            for team, values
            in team_market_attacks.items()
        }

        market_defense_form = {
            team:
                np.mean(values)
                / max(league_away_avg, 0.1)
            for team, values
            in team_market_defenses.items()
        }

        return (
            market_attack_form,
            market_defense_form,
        )

    except Exception as e:

        print(
            "[Warning] Could not calculate "
            f"market form factors: {e}"
        )

        return {}, {}


# ============================================================
# MATCH STATISTICS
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
            h_team = canonical_team_key(
                match["homeTeam"]["name"]
            )

            a_team = canonical_team_key(
                match["awayTeam"]["name"]
            )

        except Exception:
            continue

        ft = match.get(
            "score",
            {},
        ).get(
            "fullTime",
            {},
        )

        h_goals = ft.get("home")
        a_goals = ft.get("away")

        if (
            h_goals is None
            or a_goals is None
        ):
            continue

        h_goals = int(h_goals)
        a_goals = int(a_goals)

        pair_key = tuple(
            sorted(
                [h_team, a_team]
            )
        )

        h2h_records.setdefault(
            pair_key,
            [],
        ).append(
            {
                "home": h_team,
                "h_goals": h_goals,
                "away": a_team,
                "a_goals": a_goals,
            }
        )

        home_scored[h_team] = (
            home_scored.get(
                h_team,
                0,
            )
            + h_goals
        )

        home_conceded[h_team] = (
            home_conceded.get(
                h_team,
                0,
            )
            + a_goals
        )

        home_played[h_team] = (
            home_played.get(
                h_team,
                0,
            )
            + 1
        )

        away_scored[a_team] = (
            away_scored.get(
                a_team,
                0,
            )
            + a_goals
        )

        away_conceded[a_team] = (
            away_conceded.get(
                a_team,
                0,
            )
            + h_goals
        )

        away_played[a_team] = (
            away_played.get(
                a_team,
                0,
            )
            + 1
        )


# ============================================================
# TEAM FORM
# ============================================================

def build_team_form(
    home_scored,
    home_conceded,
    home_played,
    away_scored,
    away_conceded,
    away_played,
):

    total_home_goals = sum(
        home_scored.values()
    )

    total_home_games = sum(
        home_played.values()
    )

    total_away_goals = sum(
        away_scored.values()
    )

    total_away_games = sum(
        away_played.values()
    )

    league_home_avg = (
        total_home_goals
        / total_home_games
        if total_home_games
        else 1.4
    )

    league_away_avg = (
        total_away_goals
        / total_away_games
        if total_away_games
        else 1.1
    )

    all_teams = (
        set(home_played.keys())
        | set(away_played.keys())
    )

    team_form = {}

    for team in all_teams:

        hp = max(
            1,
            home_played.get(
                team,
                0,
            ),
        )

        ap = max(
            1,
            away_played.get(
                team,
                0,
            ),
        )

        team_form[team] = {

            "home_attack":
                (
                    home_scored.get(
                        team,
                        0,
                    )
                    / hp
                )
                / max(
                    league_home_avg,
                    0.1,
                ),

            "home_defense":
                (
                    home_conceded.get(
                        team,
                        0,
                    )
                    / hp
                )
                / max(
                    league_away_avg,
                    0.1,
                ),

            "away_attack":
                (
                    away_scored.get(
                        team,
                        0,
                    )
                    / ap
                )
                / max(
                    league_away_avg,
                    0.1,
                ),

            "away_defense":
                (
                    away_conceded.get(
                        team,
                        0,
                    )
                    / ap
                )
                / max(
                    league_home_avg,
                    0.1,
                ),
        }

    return (
        team_form,
        league_home_avg,
        league_away_avg,
    )


# ============================================================
# PROMOTED TEAM DATA
# ============================================================

def load_promoted_team_form(base_dir=DATA_DIR, global_h2h_records=None):
    """
    Discover promoted/newly represented teams from available team JSON files.

    No club names or filenames are hardcoded. Files containing historical
    match lists are inspected, and their team statistics are translated into
    a conservative league-level prior. These stats are only used when a team
    has insufficient Premier League history in matches.json.
    """
    if not os.path.isdir(base_dir):
        return {}

    home_scored, home_conceded, home_played = {}, {}, {}
    away_scored, away_conceded, away_played = {}, {}, {}

    for filename in os.listdir(base_dir):
        if not filename.lower().endswith('.json'):
            continue
        if filename in {
            'matches.json', 'competition.json', 'standings.json',
            'teams.json', 'market_odds.json', 'fpl_fixture_predictions.json'
        }:
            continue

        path = os.path.join(base_dir, filename)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            matches = data.get('matches', []) if isinstance(data, dict) else []
            if not isinstance(matches, list) or not matches:
                continue
            # Build statistics only; do not add these duplicate team-file
            # matches to global H2H records.
            accumulate_match_stats(
                matches, home_scored, home_conceded, home_played,
                away_scored, away_conceded, away_played, {}
            )
        except Exception:
            continue

    if not home_played and not away_played:
        return {}

    source_form, _, _ = build_team_form(
        home_scored, home_conceded, home_played,
        away_scored, away_conceded, away_played
    )

    translated = {}
    for team, stats in source_form.items():
        translated[team] = {
            'home_attack': stats['home_attack'] * PROMOTED_ATTACK_DISCOUNT,
            'home_defense': stats['home_defense'] * PROMOTED_DEFENSE_PENALTY,
            'away_attack': stats['away_attack'] * PROMOTED_ATTACK_DISCOUNT,
            'away_defense': stats['away_defense'] * PROMOTED_DEFENSE_PENALTY,
        }
    return translated


# ============================================================
# DIXON-COLES RHO
# ============================================================

def get_dynamic_rho(
    h_defense,
    a_defense,
    base_rho=DIXON_COLES_RHO_PRIOR,
):
    """Fixture-specific rho around a learned population-level baseline.

    The historical behaviour is preserved as a small +/-0.03 defence-context
    adjustment, but it now moves around the adaptively learned base rho rather
    than around a permanently hardcoded -0.05.
    """
    avg_defense = (h_defense + a_defense) / 2.0
    rho = safe_float(base_rho, DIXON_COLES_RHO_PRIOR)

    if avg_defense > 1.2:
        rho -= DIXON_COLES_DEFENCE_OFFSET
    elif avg_defense < 0.9:
        rho += DIXON_COLES_DEFENCE_OFFSET

    return clamp(rho, DIXON_COLES_RHO_MIN, DIXON_COLES_RHO_MAX)


def learn_adaptive_dixon_coles_rho(
    history_file=FIXTURE_HISTORY_FILE,
    target_gw=None,
):
    """Learn a conservative global Dixon-Coles rho from prior GWs only.

    Uses each fixture's archived canonical pre-deadline xG and final score.
    A grid-search maximises exact-score log likelihood, then the estimate is
    heavily shrunk toward the existing -0.05 prior. No current/future GW is
    allowed into the fit.
    """
    diag = {
        "active": False,
        "rho": DIXON_COLES_RHO_PRIOR,
        "raw_fitted_rho": DIXON_COLES_RHO_PRIOR,
        "sample_count": 0,
        "sample_weight": 0.0,
        "version": "adaptive_dixon_coles_rho_v1",
    }
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            history = json.load(f)
    except Exception:
        return DIXON_COLES_RHO_PRIOR, diag

    samples = []
    for gw_key, fixtures in history.items() if isinstance(history, dict) else []:
        try:
            gw = int(gw_key)
        except (TypeError, ValueError):
            continue
        if target_gw is not None and gw >= int(target_gw):
            continue
        if not isinstance(fixtures, dict):
            continue

        for fixture in fixtures.values():
            if not isinstance(fixture, dict):
                continue
            pred = fixture.get("prediction") or {}
            actual = fixture.get("actual") or {}
            if not isinstance(pred, dict) or not isinstance(actual, dict):
                continue
            if not actual.get("finished", actual.get("finished_provisional", False)):
                continue

            lam_h = safe_float(pred.get("predicted_home_xg"), 0.0)
            lam_a = safe_float(pred.get("predicted_away_xg"), 0.0)
            try:
                hg = int(actual.get("home_goals"))
                ag = int(actual.get("away_goals"))
            except (TypeError, ValueError):
                continue
            if lam_h <= 0.0 or lam_a <= 0.0 or hg < 0 or ag < 0:
                continue
            if hg > MAX_GOALS or ag > MAX_GOALS:
                continue
            samples.append((lam_h, lam_a, hg, ag))

    n = len(samples)
    diag["sample_count"] = n
    if n < DIXON_COLES_RHO_MIN_SAMPLES:
        return DIXON_COLES_RHO_PRIOR, diag

    step = max(0.0005, float(DIXON_COLES_RHO_GRID_STEP))
    grid = np.arange(
        DIXON_COLES_RHO_MIN,
        DIXON_COLES_RHO_MAX + step * 0.5,
        step,
    )
    best_rho = DIXON_COLES_RHO_PRIOR
    best_ll = -float("inf")

    for rho in grid:
        ll = 0.0
        valid = True
        for lam_h, lam_a, hg, ag in samples:
            matrix = score_probability_matrix(
                lam_h, lam_a, MAX_GOALS, float(rho), 0.0, 0.0
            )
            prob = max(1e-12, safe_float(matrix.get((hg, ag)), 0.0))
            if prob <= 0.0:
                valid = False
                break
            ll += math.log(prob)
        if valid and ll > best_ll:
            best_ll = ll
            best_rho = float(rho)

    # Strong early-season shrinkage. At 40 samples, history receives 1/3 of
    # the authority; at 80, 1/2; and it only gradually grows thereafter.
    w = n / (n + DIXON_COLES_RHO_PRIOR_MATCHES)
    learned = clamp(
        (1.0 - w) * DIXON_COLES_RHO_PRIOR + w * best_rho,
        DIXON_COLES_RHO_MIN,
        DIXON_COLES_RHO_MAX,
    )
    diag.update({
        "active": True,
        "rho": learned,
        "raw_fitted_rho": best_rho,
        "sample_weight": w,
    })
    return learned, diag


# ============================================================
# SCORE PROBABILITY MATRIX
# ============================================================

def _goal_count_pmf(k, mean, dispersion_alpha=0.0):
    """
    Goal-count probability with the requested mean preserved.

    dispersion_alpha = 0 uses Poisson. Positive values use a
    Gamma-Poisson / negative-binomial mixture with
        Var(G) = mean + alpha * mean^2.
    This increases both zero-goal and high-goal tail probability without
    changing the expected number of goals.
    """
    mean = max(float(mean), 1e-9)
    alpha = max(float(dispersion_alpha), 0.0)

    if alpha <= 1e-9:
        return float(poisson.pmf(k, mean))

    size = 1.0 / alpha
    p = size / (size + mean)
    return float(nbinom.pmf(k, size, p))


def score_probability_matrix(
    lam_h,
    lam_a,
    max_goals=MAX_GOALS,
    rho=-0.05,
    dispersion_h=0.0,
    dispersion_a=0.0,
):

    matrix = {}

    for hg in range(0, max_goals + 1):
        for ag in range(0, max_goals + 1):
            p_h = _goal_count_pmf(hg, lam_h, dispersion_h)
            p_a = _goal_count_pmf(ag, lam_a, dispersion_a)

            adjustment = 1.0

            if hg == 0 and ag == 0:
                adjustment = 1.0 - lam_h * lam_a * rho
            elif hg == 1 and ag == 0:
                adjustment = 1.0 + lam_a * rho
            elif hg == 0 and ag == 1:
                adjustment = 1.0 + lam_h * rho
            elif hg == 1 and ag == 1:
                adjustment = 1.0 - rho

            matrix[(hg, ag)] = p_h * p_a * max(0.0, adjustment)

    total = sum(matrix.values())
    if total > 0:
        matrix = {key: value / total for key, value in matrix.items()}

    return matrix


# ============================================================
# MATRIX SUMMARY
# ============================================================

def summarize_score_matrix(
    matrix,
):

    if not matrix:

        return {
            "most_likely_score": "1-1",
            "most_likely_prob": 0.0,
            "home_win_prob": 33.3,
            "draw_prob": 33.3,
            "away_win_prob": 33.3,
            "home_cs_prob": 0.0,
            "away_cs_prob": 0.0,
        }

    sorted_scores = sorted(
        matrix.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    best_score, best_prob = (
        sorted_scores[0]
    )

    home_win = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg > ag
    )

    draw = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg == ag
    )

    away_win = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg < ag
    )

    home_cs = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if ag == 0
    )

    away_cs = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg == 0
    )

    return {

        "most_likely_score":
            f"{best_score[0]}-{best_score[1]}",

        "most_likely_prob":
            round(
                best_prob * 100.0,
                1,
            ),

        "home_win_prob":
            round(
                home_win * 100.0,
                1,
            ),

        "draw_prob":
            round(
                draw * 100.0,
                1,
            ),

        "away_win_prob":
            round(
                away_win * 100.0,
                1,
            ),

        "home_cs_prob":
            round(
                home_cs * 100.0,
                1,
            ),

        "away_cs_prob":
            round(
                away_cs * 100.0,
                1,
            ),
    }


# ============================================================
# PLAYER XG / LINEUP AVAILABILITY
# ============================================================

def _player_availability_probability(player):
    """Return a conservative 0..1 availability probability from FPL API fields.

    `chance_of_playing_next_round` is preferred when supplied by FPL. Status is
    only a fallback. This is intentionally simple and generic; the market remains
    the primary team-news anchor elsewhere in the model.
    """
    chance = player.get("chance_of_playing_next_round")
    if chance is not None:
        try:
            return clamp(float(chance) / 100.0, 0.0, 1.0)
        except (TypeError, ValueError):
            pass

    status = str(player.get("status") or "").strip().lower()
    if status == "a":
        return 1.0
    if status == "d":
        return 0.75
    if status in {"i", "s", "u", "n"}:
        return 0.0
    return 0.90


def compute_lineup_availability_factors(players):
    """Build small team-level attack/defence lineup availability modifiers.

    High-role players matter more than fringe players. Attacking importance also
    considers sample-shrunk xGI/90; defensive importance focuses on GKP/DEF role.
    The resulting modifiers are intentionally capped at +/-5% because market odds
    already reflect most public injury and team-news information.
    """
    by_team = {}
    for player in players:
        key = canonical_team_key(player.get("team_name", ""))
        if key:
            by_team.setdefault(key, []).append(player)

    out = {}
    for team, rows in by_team.items():
        max_minutes = max([safe_float(r.get("minutes"), 0.0) for r in rows] + [1.0])
        max_starts = max([safe_float(r.get("starts"), 0.0) for r in rows] + [1.0])

        enriched = []
        max_threat = 0.0
        for row in rows:
            minutes = safe_float(row.get("minutes"), 0.0)
            starts = safe_float(row.get("starts"), 0.0)
            role = 0.50 * clamp(minutes / max_minutes, 0.0, 1.0) + 0.50 * clamp(starts / max_starts, 0.0, 1.0)
            xg = safe_float(row.get("expected_goals"), 0.0)
            xa = safe_float(row.get("expected_assists"), 0.0)
            sample_90s = max(minutes / 90.0, 5.0)
            threat = (xg + xa) / sample_90s
            max_threat = max(max_threat, threat)
            enriched.append((row, role, threat))

        attack_rows = []
        defence_rows = []
        for row, role, threat in enriched:
            pos = int(safe_float(row.get("element_type"), 0.0))
            avail = _player_availability_probability(row)
            threat_norm = threat / max(max_threat, 0.05)
            pos_attack_weight = {1: 0.05, 2: 0.30, 3: 1.00, 4: 1.00}.get(pos, 0.50)
            attack_weight = role * pos_attack_weight * (0.40 + 0.60 * clamp(threat_norm, 0.0, 1.0))
            if attack_weight > 0:
                attack_rows.append((attack_weight, avail))

            if pos in {1, 2}:
                defence_weight = role * (1.10 if pos == 1 else 1.00)
                if defence_weight > 0:
                    defence_rows.append((defence_weight, avail))

        # Focus on likely first-choice contributors instead of letting a large
        # fringe-player pool dilute the availability signal.
        attack_rows = sorted(attack_rows, reverse=True)[:7]
        defence_rows = sorted(defence_rows, reverse=True)[:6]

        def _weighted_missing(weighted_rows):
            denom = sum(w for w, _ in weighted_rows)
            if denom <= 0:
                return 0.0
            missing = sum(w * (1.0 - a) for w, a in weighted_rows) / denom
            return clamp(missing * LINEUP_ABSENCE_AMPLIFIER, 0.0, 1.0)

        attack_missing = _weighted_missing(attack_rows)
        defence_missing = _weighted_missing(defence_rows)
        attack_modifier = clamp(
            1.0 - LINEUP_ATTACK_MAX_PENALTY * attack_missing,
            1.0 - LINEUP_ATTACK_MAX_PENALTY,
            1.0,
        )
        # >1 means the defence is weakened, so the opponent's lambda rises.
        defence_conceding_modifier = clamp(
            1.0 + LINEUP_DEFENCE_MAX_PENALTY * defence_missing,
            1.0,
            1.0 + LINEUP_DEFENCE_MAX_PENALTY,
        )

        out[team] = {
            "attack_modifier": attack_modifier,
            "defence_conceding_modifier": defence_conceding_modifier,
            "attack_missing_share": attack_missing,
            "defence_missing_share": defence_missing,
        }
    return out


def learned_home_advantage_factor(live_xg_meta, league_home_avg, league_away_avg):
    """Learn a slowly moving residual home-advantage factor from current xG.

    Historical home/away league scoring averages already encode most venue
    advantage. We therefore compare the current-season home/away xG ratio with
    that historical ratio, shrink heavily toward HOME_ADVANTAGE, and bound the
    result.
    """
    current_home = safe_float((live_xg_meta or {}).get("league_home_xg_per_team_match"), 0.0)
    current_away = safe_float((live_xg_meta or {}).get("league_away_xg_per_team_match"), 0.0)
    team_matches = int(safe_float((live_xg_meta or {}).get("team_matches_used"), 0.0))
    matches = team_matches / 2.0

    hist_home = max(0.25, safe_float(league_home_avg, 1.45))
    hist_away = max(0.25, safe_float(league_away_avg, 1.20))
    if current_home <= 0 or current_away <= 0 or matches <= 0:
        return HOME_ADVANTAGE, {
            "observed_residual": 1.0,
            "sample_weight": 0.0,
            "matches": 0,
        }

    historical_ratio = hist_home / hist_away
    current_ratio = current_home / current_away
    # Because the factor is applied as *HA to home and /HA to away, its effect
    # on the home/away lambda ratio is squared.
    observed_residual = math.sqrt(max(0.25, current_ratio / max(historical_ratio, 1e-9)))
    sample_weight = matches / (matches + HOME_ADVANTAGE_PRIOR_MATCHES)
    learned = math.exp(
        (1.0 - sample_weight) * math.log(HOME_ADVANTAGE)
        + sample_weight * math.log(max(0.50, observed_residual))
    )
    learned = clamp(learned, HOME_ADVANTAGE_MIN, HOME_ADVANTAGE_MAX)
    return learned, {
        "observed_residual": observed_residual,
        "sample_weight": sample_weight,
        "matches": int(matches),
        "current_home_xg": current_home,
        "current_away_xg": current_away,
    }


def compute_team_player_xg_ratio(players):
    """
    Build league-normalised attack/defence signals plus an attacking-profile
    diagnostic from FPL player xG/xA data.

    The existing aggregate attack ratio remains the main player input. The new
    profile captures *shape*: top-end xGI/90, concentration and depth. Rates
    are sample-shrunk so two early-season matches cannot dominate the model.

    Returns:
        (attack_ratio, defence_ratio, attack_profiles)
    """
    by_team = {}

    for player in players:
        team_name = player.get("team_name", "")
        key = canonical_team_key(team_name)
        if not key:
            continue

        xg = safe_float(player.get("expected_goals", 0), 0.0)
        xa = safe_float(player.get("expected_assists", 0), 0.0)
        minutes = safe_float(player.get("minutes", 0), 0.0)
        starts = safe_float(player.get("starts", 0), 0.0)
        clean_sheets = safe_float(player.get("clean_sheets", 0), 0.0)

        if minutes > 0:
            participation = clamp(minutes / 1800.0, 0.10, 1.0)
        elif starts > 0:
            participation = clamp(starts / 20.0, 0.10, 1.0)
        else:
            participation = 0.10

        attack_score = (xg + 0.35 * xa) * (0.35 + 0.65 * participation)

        # Early-season xGI/90 is volatile. Treat every player as having at least
        # five 90s of exposure when constructing the *profile* signal. This is
        # only for distribution shape; the existing aggregate signal is unchanged.
        profile_90s = max(minutes / 90.0, 5.0)
        xg90_shrunk = xg / profile_90s
        xa90_shrunk = xa / profile_90s
        xgi90_shrunk = xg90_shrunk + xa90_shrunk
        role_weight = 0.50 + 0.50 * participation
        profile_threat = xgi90_shrunk * role_weight

        if minutes > 0:
            clean_sheet_rate = clean_sheets / max(minutes / 90.0, 1.0)
        else:
            clean_sheet_rate = 0.0

        by_team.setdefault(key, []).append({
            "attack": attack_score,
            "minutes": minutes,
            "starts": starts,
            "clean_sheet_rate": clean_sheet_rate,
            "profile_threat": profile_threat,
        })

    team_attack_raw = {}
    team_defence_raw = {}
    raw_profiles = {}

    for team, rows in by_team.items():
        attacking_rows = sorted(rows, key=lambda r: r["attack"], reverse=True)[:15]
        team_attack_raw[team] = sum(r["attack"] for r in attacking_rows)

        profile_rows = sorted(rows, key=lambda r: r["profile_threat"], reverse=True)[:11]
        threats = [max(0.0, r["profile_threat"]) for r in profile_rows]
        total_threat = sum(threats)
        top3_threat = sum(threats[:3])
        top5_threat = sum(threats[:5])
        concentration = top3_threat / max(total_threat, 1e-9) if total_threat > 0 else 0.0
        raw_profiles[team] = {
            "top3_xgi90_shrunk": top3_threat,
            "top5_xgi90_shrunk": top5_threat,
            "top3_concentration": concentration,
            "threat_depth": sum(1 for value in threats if value >= 0.05),
        }

        defensive_rows = sorted(rows, key=lambda r: (r["minutes"], r["starts"]), reverse=True)[:11]
        if defensive_rows:
            total_minutes = sum(max(r["minutes"], 1.0) for r in defensive_rows)
            team_defence_raw[team] = sum(
                r["clean_sheet_rate"] * max(r["minutes"], 1.0)
                for r in defensive_rows
            ) / max(total_minutes, 1.0)
        else:
            team_defence_raw[team] = 0.0

    attack_values = list(team_attack_raw.values())
    defence_values = list(team_defence_raw.values())
    attack_avg = np.mean(attack_values) if attack_values else 1.0
    positive_def = [v for v in defence_values if v > 0]
    defence_avg = np.mean(positive_def) if positive_def else 1.0

    attack_ratio = {
        team: clamp(value / max(attack_avg, 0.001), 0.65, 1.35)
        for team, value in team_attack_raw.items()
    }
    defence_ratio = {
        team: clamp(value / max(defence_avg, 0.001), 0.75, 1.25) if value > 0 else 1.0
        for team, value in team_defence_raw.items()
    }

    top3_values = [v["top3_xgi90_shrunk"] for v in raw_profiles.values() if v["top3_xgi90_shrunk"] > 0]
    top5_values = [v["top5_xgi90_shrunk"] for v in raw_profiles.values() if v["top5_xgi90_shrunk"] > 0]
    depth_values = [v["threat_depth"] for v in raw_profiles.values()]
    avg_top3 = np.mean(top3_values) if top3_values else 1.0
    avg_top5 = np.mean(top5_values) if top5_values else 1.0
    avg_depth = np.mean(depth_values) if depth_values else 1.0

    attack_profiles = {}
    for team, raw in raw_profiles.items():
        top3_ratio = raw["top3_xgi90_shrunk"] / max(avg_top3, 0.001)
        top5_ratio = raw["top5_xgi90_shrunk"] / max(avg_top5, 0.001)
        depth_ratio = raw["threat_depth"] / max(avg_depth, 0.001)
        concentration_component = clamp(raw["top3_concentration"] / 0.55, 0.70, 1.30)

        quality_index = clamp(
            0.45 * top3_ratio
            + 0.25 * top5_ratio
            + 0.15 * depth_ratio
            + 0.15 * concentration_component,
            0.70,
            1.35,
        )

        attack_profiles[team] = {
            **raw,
            "top3_ratio": round(top3_ratio, 4),
            "top5_ratio": round(top5_ratio, 4),
            "depth_ratio": round(depth_ratio, 4),
            "quality_index": round(quality_index, 4),
        }

    return attack_ratio, defence_ratio, attack_profiles


def goal_dispersion_alpha(
    profile,
    market_total_xg,
    lam,
    live_team=None,
    own_model_fdr=3.0,
    opponent_model_fdr=3.0,
):
    """
    Team- and matchup-aware goal overdispersion.

    Positive alpha keeps the useful Negative-Binomial upper-tail flexibility,
    but the amount of tail widening depends on evidence for THIS team's attack.

    Key behaviour:
      - strong attacking personnel can widen the upper tail;
      - genuinely hot live attack can widen it modestly;
      - a stronger team in a favourable matchup can retain some ceiling;
      - a weak / scoreless attack is pulled back toward Poisson rather than
        being handed artificial 2/3-goal upset probability;
      - expected-goal mean itself is unchanged here.
    """
    quality = safe_float((profile or {}).get("quality_index", 1.0), 1.0)
    total = safe_float(market_total_xg, 0.0)
    if total <= 0:
        total = max(lam, 0.1) * 2.0

    live = live_team or {}
    live_weight = clamp(safe_float(live.get("weight", 0.0), 0.0), 0.0, LIVE_TEAM_WEIGHT_MAX)
    live_attack = safe_float(live.get("attack_factor", 1.0), 1.0)
    live_gf_pg = safe_float(live.get("gf_per_match", 0.0), 0.0)
    live_matches = int(safe_float(live.get("matches", 0), 0.0))

    strength_edge = safe_float(own_model_fdr, 3.0) - safe_float(opponent_model_fdr, 3.0)

    alpha = GOAL_DISPERSION_BASE

    # Personnel quality: only above-average attacking quality adds extra ceiling.
    alpha += GOAL_DISPERSION_PROFILE_WEIGHT * max(0.0, quality - 1.0)

    # Goal environment contributes only lightly; it must not widen both sides
    # indiscriminately in a mismatch.
    alpha += GOAL_DISPERSION_HIGH_TOTAL_WEIGHT * max(0.0, total - 2.8)
    alpha += GOAL_DISPERSION_LOW_TOTAL_WEIGHT * max(0.0, 2.2 - total)

    # Current-season scoring form is sample-weighted. Hot attacks get some extra
    # upper-tail room; cold attacks lose dispersion rather than gaining random
    # upset probability from a generic high-total fixture.
    live_attack_deviation = live_attack - 1.0
    alpha += GOAL_DISPERSION_LIVE_ATTACK_WEIGHT * live_weight * live_attack_deviation

    # Dynamic-FDR matchup edge is deliberately small but asymmetric.
    alpha += (
        GOAL_DISPERSION_STRENGTH_EDGE_WEIGHT
        * clamp(strength_edge / 2.0, -1.0, 1.0)
    )

    # Team-specific current-season distribution shape. The existing live weight
    # keeps this very small early and progressively more useful later.
    live_variance = max(0.0, safe_float(live.get("gf_variance", 0.0), 0.0))
    variance_reference = max(live_gf_pg, 0.75)
    variance_ratio = clamp(live_variance / variance_reference, 0.0, 2.50)
    volatility_signal = clamp(variance_ratio - 1.0, -1.0, 1.5)

    alpha += (
        GOAL_DISPERSION_VOLATILITY_WEIGHT
        * live_weight
        * volatility_signal
    )

    zero_rate = clamp(safe_float(live.get("gf_zero_rate", 0.0), 0.0), 0.0, 1.0)
    high_rate = clamp(safe_float(live.get("gf_3plus_rate", 0.0), 0.0), 0.0, 1.0)

    alpha += (
        GOAL_DISPERSION_HIGH_SCORE_RATE_WEIGHT
        * live_weight
        * clamp((high_rate - 0.20) / 0.30, -0.5, 1.0)
    )
    alpha -= (
        GOAL_DISPERSION_ZERO_RATE_WEIGHT
        * live_weight
        * clamp((zero_rate - 0.25) / 0.50, 0.0, 1.0)
    )

    # Two or more completed matches with zero scoring is meaningful evidence,
    # but still sample-shrunk through live_weight.
    if live_matches >= 2 and live_gf_pg <= 0.05:
        alpha -= 0.035 * max(live_weight, 0.10)

    return clamp(alpha, GOAL_DISPERSION_MIN, GOAL_DISPERSION_MAX)



# ============================================================
# EVIDENCE-AWARE CLEAN-SHEET CALIBRATION
# ============================================================

def evidence_aware_clean_sheet_target(
    raw_cs_probability,
    *,
    market_opponent_lambda=0.0,
    independent_opponent_lambda=0.0,
    market_weight=0.55,
    defending_live=None,
    attacking_live=None,
):
    """
    Clean-sheet target from market/model opponent scoring expectations plus
    small, sample-gated live evidence.

    This is deliberately bounded around the raw score-grid CS probability so
    two early matches cannot manufacture extreme clean-sheet forecasts.
    """
    raw_cs = clamp(safe_float(raw_cs_probability, 0.25), 0.001, 0.999)
    mw = clamp(safe_float(market_weight, 0.55), 0.0, 1.0)
    iw = 1.0 - mw

    market_lambda = max(0.0, safe_float(market_opponent_lambda, 0.0))
    independent_lambda = max(
        0.0,
        safe_float(independent_opponent_lambda, 0.0),
    )

    pieces = []
    weights = []
    if market_lambda > 0:
        pieces.append(math.exp(-market_lambda))
        weights.append(mw)
    if independent_lambda > 0:
        pieces.append(math.exp(-independent_lambda))
        weights.append(iw)

    base_cs = (
        sum(v * w for v, w in zip(pieces, weights)) / sum(weights)
        if weights and sum(weights) > 0
        else raw_cs
    )

    defending_live = defending_live or {}
    attacking_live = attacking_live or {}

    defend_weight = clamp(
        safe_float(defending_live.get("weight", 0.0), 0.0),
        0.0,
        LIVE_TEAM_WEIGHT_MAX,
    )
    attack_weight = clamp(
        safe_float(attacking_live.get("weight", 0.0), 0.0),
        0.0,
        LIVE_TEAM_WEIGHT_MAX,
    )

    live_authority = clamp(
        CS_LIVE_MAX_AUTHORITY
        * (
            0.5 * (defend_weight + attack_weight)
            / max(LIVE_TEAM_WEIGHT_MAX, 1e-9)
        ),
        0.0,
        CS_LIVE_MAX_AUTHORITY,
    )

    defend_cs_rate = clamp(
        safe_float(defending_live.get("clean_sheet_rate", 0.0), 0.0),
        0.0,
        1.0,
    )
    opponent_blank_rate = clamp(
        safe_float(attacking_live.get("failed_to_score_rate", 0.0), 0.0),
        0.0,
        1.0,
    )

    has_live = (
        safe_float(defending_live.get("matches", 0), 0.0) > 0
        and safe_float(attacking_live.get("matches", 0), 0.0) > 0
    )

    if has_live:
        live_cs_signal = 0.55 * defend_cs_rate + 0.45 * opponent_blank_rate
        target = (
            (1.0 - live_authority) * base_cs
            + live_authority * live_cs_signal
        )
    else:
        live_cs_signal = None
        target = base_cs

    target = clamp(
        target,
        raw_cs - CS_MAX_ABSOLUTE_SHIFT,
        raw_cs + CS_MAX_ABSOLUTE_SHIFT,
    )
    target = clamp(target, CS_MIN_PROBABILITY, CS_MAX_PROBABILITY)

    return target, {
        "raw_grid_cs": raw_cs,
        "base_cs": base_cs,
        "live_cs_signal": live_cs_signal,
        "live_authority": live_authority,
        "target_cs": target,
    }


def calibrate_score_matrix_to_constraints(
    matrix,
    target_outcomes,
    target_home_cs,
    target_away_cs,
):
    """
    Iterative proportional fitting to H/D/A and both clean-sheet marginals.
    This retains the original score-grid shape as much as possible.
    """
    calibrated = {
        k: max(0.0, safe_float(v, 0.0))
        for k, v in matrix.items()
    }

    def normalize_matrix(m):
        total = sum(m.values())
        if total <= 0:
            return m
        return {k: v / total for k, v in m.items()}

    calibrated = normalize_matrix(calibrated)
    if not calibrated:
        return matrix.copy()

    target_home, target_draw, target_away = normalize_probs(target_outcomes)
    outcome_targets = [target_home, target_draw, target_away]
    target_home_cs = clamp(safe_float(target_home_cs, 0.25), 0.001, 0.999)
    target_away_cs = clamp(safe_float(target_away_cs, 0.25), 0.001, 0.999)

    def rake_binary(m, predicate, target):
        true_mass = sum(v for k, v in m.items() if predicate(k))
        false_mass = max(0.0, 1.0 - true_mass)

        true_scale = target / max(true_mass, 1e-12)
        false_scale = (1.0 - target) / max(false_mass, 1e-12)

        return normalize_matrix({
            k: v * (true_scale if predicate(k) else false_scale)
            for k, v in m.items()
        })

    for _ in range(CS_MATRIX_IPF_ITERATIONS):
        current_outcomes = [
            sum(v for (hg, ag), v in calibrated.items() if hg > ag),
            sum(v for (hg, ag), v in calibrated.items() if hg == ag),
            sum(v for (hg, ag), v in calibrated.items() if hg < ag),
        ]

        updated = {}
        for (hg, ag), prob in calibrated.items():
            idx = 0 if hg > ag else (1 if hg == ag else 2)
            updated[(hg, ag)] = (
                prob
                * outcome_targets[idx]
                / max(current_outcomes[idx], 1e-12)
            )
        calibrated = normalize_matrix(updated)

        calibrated = rake_binary(
            calibrated,
            lambda key: key[1] == 0,
            target_home_cs,
        )
        calibrated = rake_binary(
            calibrated,
            lambda key: key[0] == 0,
            target_away_cs,
        )

    return normalize_matrix(calibrated)


def summarize_conditioned_scores(matrix, outcome, prefix):
    """Return the top exact scores inside one selected H/D/A category."""
    def matches(hg, ag):
        if outcome == "home":
            return hg > ag
        if outcome == "away":
            return hg < ag
        return hg == ag

    candidates = [
        ((hg, ag), prob)
        for (hg, ag), prob in matrix.items()
        if matches(hg, ag)
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)

    while len(candidates) < 3:
        candidates.append(((0, 0), 0.0))

    outcome_mass = sum(prob for _, prob in candidates)

    result = {
        f"{prefix}_outcome": outcome,
        f"{prefix}_outcome_mass": round(outcome_mass * 100.0, 2),
    }

    for idx, (score, prob) in enumerate(candidates[:3], start=1):
        result[f"{prefix}_top{idx}_score"] = f"{score[0]}-{score[1]}"
        result[f"{prefix}_top{idx}_prob"] = round(prob * 100.0, 2)

    return result


def build_independent_mc_lambdas(
    lam_h_independent,
    lam_a_independent,
    *,
    league_home_avg,
    league_away_avg,
    model_fdr_home_team,
    model_fdr_away_team,
    live_h=None,
    live_a=None,
    player_profile_h=None,
    player_profile_a=None,
    h2h_info=None,
    home_advantage_factor=HOME_ADVANTAGE,
):
    """Build Monte Carlo-only scoring rates from football evidence.

    The stochastic model deliberately has no direct market input. Its scoring
    rates are a transparent weighted blend of Dynamic FDR, current-season form,
    the existing football-only attack model, player attacking quality, H2H and
    a small home-advantage component.
    """
    lg_h = max(0.25, safe_float(league_home_avg, 1.45))
    lg_a = max(0.25, safe_float(league_away_avg, 1.20))
    neutral = 0.5 * (lg_h + lg_a)

    home_strength = safe_float(model_fdr_home_team, 3.0)
    away_strength = safe_float(model_fdr_away_team, 3.0)
    strength_gap = home_strength - away_strength
    fdr_h = lg_h * clamp(math.exp(0.18 * strength_gap), 0.65, 1.45)
    fdr_a = lg_a * clamp(math.exp(-0.18 * strength_gap), 0.65, 1.45)

    live_h_weight = clamp(safe_float((live_h or {}).get("weight", 0.0), 0.0), 0.0, 1.0)
    live_a_weight = clamp(safe_float((live_a or {}).get("weight", 0.0), 0.0), 0.0, 1.0)
    live_authority = 0.5 * (live_h_weight + live_a_weight)

    raw_live_h = 0.5 * (
        safe_float((live_h or {}).get("gf_per_match", lg_h), lg_h)
        + safe_float((live_a or {}).get("ga_per_match", lg_h), lg_h)
    )
    raw_live_a = 0.5 * (
        safe_float((live_a or {}).get("gf_per_match", lg_a), lg_a)
        + safe_float((live_h or {}).get("ga_per_match", lg_a), lg_a)
    )
    live_lambda_h = (1.0 - live_authority) * lg_h + live_authority * raw_live_h
    live_lambda_a = (1.0 - live_authority) * lg_a + live_authority * raw_live_a

    attack_lambda_h = max(0.05, safe_float(lam_h_independent, lg_h))
    attack_lambda_a = max(0.05, safe_float(lam_a_independent, lg_a))

    profile_h = clamp(
        safe_float((player_profile_h or {}).get("quality_index", 1.0), 1.0),
        0.70,
        1.35,
    )
    profile_a = clamp(
        safe_float((player_profile_a or {}).get("quality_index", 1.0), 1.0),
        0.70,
        1.35,
    )
    player_lambda_h = lg_h * profile_h
    player_lambda_a = lg_a * profile_a

    h2h_lambda_h = lg_h
    h2h_lambda_a = lg_a
    h2h_authority = 0.0
    if isinstance(h2h_info, dict) and int(h2h_info.get("matches", 0) or 0) > 0:
        n_h2h = int(h2h_info.get("matches", 0) or 0)
        h2h_authority = clamp(n_h2h / 6.0, 0.0, 1.0)
        avg_h2h_h = max(0.05, safe_float(h2h_info.get("avg_home_goals"), lg_h))
        avg_h2h_a = max(0.05, safe_float(h2h_info.get("avg_away_goals"), lg_a))
        h2h_lambda_h = (1.0 - h2h_authority) * lg_h + h2h_authority * avg_h2h_h
        h2h_lambda_a = (1.0 - h2h_authority) * lg_a + h2h_authority * avg_h2h_a

    # Keep this component deliberately small. League home/away averages already
    # contain venue effects, so this is only a modest extra directional nudge.
    applied_home_advantage = clamp(
        safe_float(home_advantage_factor, HOME_ADVANTAGE),
        HOME_ADVANTAGE_MIN,
        HOME_ADVANTAGE_MAX,
    )
    home_adv_h = neutral * applied_home_advantage
    home_adv_a = neutral / applied_home_advantage

    mc_h = (
        MC_DYNAMIC_FDR_WEIGHT * fdr_h
        + MC_LIVE_FORM_WEIGHT * live_lambda_h
        + MC_INDEPENDENT_ATTACK_WEIGHT * attack_lambda_h
        + MC_PLAYER_PROFILE_WEIGHT * player_lambda_h
        + MC_H2H_WEIGHT * h2h_lambda_h
        + MC_HOME_ADVANTAGE_WEIGHT * home_adv_h
    )
    mc_a = (
        MC_DYNAMIC_FDR_WEIGHT * fdr_a
        + MC_LIVE_FORM_WEIGHT * live_lambda_a
        + MC_INDEPENDENT_ATTACK_WEIGHT * attack_lambda_a
        + MC_PLAYER_PROFILE_WEIGHT * player_lambda_a
        + MC_H2H_WEIGHT * h2h_lambda_a
        + MC_HOME_ADVANTAGE_WEIGHT * home_adv_a
    )

    diagnostics = {
        "sim_dynamic_fdr_home_lambda": round(fdr_h, 3),
        "sim_dynamic_fdr_away_lambda": round(fdr_a, 3),
        "sim_live_form_home_lambda": round(live_lambda_h, 3),
        "sim_live_form_away_lambda": round(live_lambda_a, 3),
        "sim_attack_home_lambda": round(attack_lambda_h, 3),
        "sim_attack_away_lambda": round(attack_lambda_a, 3),
        "sim_player_home_lambda": round(player_lambda_h, 3),
        "sim_player_away_lambda": round(player_lambda_a, 3),
        "sim_h2h_home_lambda": round(h2h_lambda_h, 3),
        "sim_h2h_away_lambda": round(h2h_lambda_a, 3),
        "sim_h2h_authority": round(h2h_authority, 4),
        "sim_live_authority": round(live_authority, 4),
    }
    return max(0.05, mc_h), max(0.05, mc_a), diagnostics


def simulate_independent_match(
    lam_h_independent,
    lam_a_independent,
    *,
    live_h=None,
    live_a=None,
    n_sims=N_SIMS,
):
    """
    Independent Monte Carlo football model.

    Unlike the analytical engine, this does NOT sample from the final calibrated
    score matrix and does not use market 1X2, market lambdas, Dixon-Coles,
    clean-sheet raking or the final analytical score probabilities.

    It starts from the football-only independent scoring rates and simulates
    match-to-match scoring intensity with a Gamma-Poisson mixture. The Gamma
    layer creates realistic over-dispersion before goals are drawn independently
    for the two teams.
    """
    base_h = max(0.05, safe_float(lam_h_independent, 0.05))
    base_a = max(0.05, safe_float(lam_a_independent, 0.05))

    home_var = safe_float((live_h or {}).get("goal_variance", 0.0), 0.0)
    away_var = safe_float((live_a or {}).get("goal_variance", 0.0), 0.0)

    alpha_h = clamp(0.10 + 0.025 * max(0.0, home_var), 0.10, 0.35)
    alpha_a = clamp(0.10 + 0.025 * max(0.0, away_var), 0.10, 0.35)

    rng = np.random.default_rng(RANDOM_SEED)
    n = max(int(n_sims), 1)

    shape_h = 1.0 / max(alpha_h, 1e-9)
    shape_a = 1.0 / max(alpha_a, 1e-9)

    latent_h = rng.gamma(shape_h, base_h * alpha_h, size=n)
    latent_a = rng.gamma(shape_a, base_a * alpha_a, size=n)

    home_goals = rng.poisson(latent_h)
    away_goals = rng.poisson(latent_a)

    tally = {}
    home_wins = draws = away_wins = 0
    home_cs = away_cs = 0

    for hg, ag in zip(home_goals, away_goals):
        hg = int(hg)
        ag = int(ag)
        tally[(hg, ag)] = tally.get((hg, ag), 0) + 1

        if hg > ag:
            home_wins += 1
        elif hg < ag:
            away_wins += 1
        else:
            draws += 1

        if ag == 0:
            home_cs += 1
        if hg == 0:
            away_cs += 1

    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    while len(ranked) < 3:
        ranked.append(((0, 0), 0))

    top1, top2, top3 = ranked[:3]
    p1 = top1[1] / n * 100.0
    p2 = top2[1] / n * 100.0
    p3 = top3[1] / n * 100.0

    sim_matrix = {key: count / n for key, count in tally.items()}

    return {
        "sim_model_version": "independent_gamma_poisson_v2",
        "sim_n": n,
        "sim_input_home_lambda": round(base_h, 3),
        "sim_input_away_lambda": round(base_a, 3),
        "sim_home_dispersion_alpha": round(alpha_h, 4),
        "sim_away_dispersion_alpha": round(alpha_a, 4),
        "sim_top1_score": f"{top1[0][0]}-{top1[0][1]}",
        "sim_top1_prob": round(p1, 1),
        "sim_top2_score": f"{top2[0][0]}-{top2[0][1]}",
        "sim_top2_prob": round(p2, 1),
        "sim_top3_score": f"{top3[0][0]}-{top3[0][1]}",
        "sim_top3_prob": round(p3, 1),
        "sim_other_prob": round(max(0.0, 100.0 - p1 - p2 - p3), 1),
        "sim_home_win_prob": round(home_wins / n * 100.0, 1),
        "sim_draw_prob": round(draws / n * 100.0, 1),
        "sim_away_win_prob": round(away_wins / n * 100.0, 1),
        "sim_home_cs_prob": round(home_cs / n * 100.0, 1),
        "sim_away_cs_prob": round(away_cs / n * 100.0, 1),
    }, sim_matrix


# ============================================================
# H2H
# ============================================================

def get_h2h_goal_averages(
    h2h_records,
    norm_h,
    norm_a,
):

    pair_key = tuple(
        sorted(
            [
                norm_h,
                norm_a,
            ]
        )
    )

    records = h2h_records.get(
        pair_key,
        [],
    )

    if not records:
        return None

    home_goals = []
    away_goals = []

    for record in records:

        if (
            record["home"]
            == norm_h
            and
            record["away"]
            == norm_a
        ):

            home_goals.append(
                record["h_goals"]
            )

            away_goals.append(
                record["a_goals"]
            )

        elif (
            record["home"]
            == norm_a
            and
            record["away"]
            == norm_h
        ):

            home_goals.append(
                record["a_goals"]
            )

            away_goals.append(
                record["h_goals"]
            )

    if not home_goals:
        return None

    return {
        "matches":
            len(home_goals),

        "avg_home_goals":
            sum(home_goals)
            / len(home_goals),

        "avg_away_goals":
            sum(away_goals)
            / len(away_goals),
    }


# ============================================================
# MARKET-AWARE EXACT SCORE SELECTION
# ============================================================

def choose_market_aware_exact_score(
    matrix,
    market,
    lam_h,
    lam_a,
):
    """
    Select the final representative exact score.

    This is the critical correction.

    The old implementation effectively did:

        final_score = argmax(Poisson score)

    That means a 1-1 cell could win even if the market clearly
    favored one team.

    This implementation instead uses:

        Poisson score probability
        +
        market outcome probability
        +
        goal expectation
        +
        market total
        +
        market handicap

    The selector remains universal and contains no fixture-specific
    rules.
    """

    if not matrix:

        return {
            "score": "1-1",
            "probability": 0.0,
            "reason":
                "Empty probability matrix.",
        }

    market_probs = (
        market_1x2_probability_dict(
            market
        )
    )

    mh = market_probs["home"]
    md = market_probs["draw"]
    ma = market_probs["away"]

    # --------------------------------------------------------
    # Model outcome probabilities
    # --------------------------------------------------------

    model_home = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg > ag
    )

    model_draw = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg == ag
    )

    model_away = sum(
        p
        for (hg, ag), p
        in matrix.items()
        if hg < ag
    )

    model_outcomes = {
        "home": max(
            model_home,
            1e-9,
        ),
        "draw": max(
            model_draw,
            1e-9,
        ),
        "away": max(
            model_away,
            1e-9,
        ),
    }

    market_outcomes = {
        "home": mh,
        "draw": md,
        "away": ma,
    }

    # --------------------------------------------------------
    # Identify market favorite
    # --------------------------------------------------------

    ordered = sorted(
        market_outcomes.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    favorite = ordered[0][0]

    favorite_prob = ordered[0][1]

    second_prob = ordered[1][1]

    favorite_gap = (
        favorite_prob
        - second_prob
    )

    draw_gap = (
        favorite_prob
        - md
    )

    # --------------------------------------------------------
    # Market total
    # --------------------------------------------------------

    market_total = safe_float(
        market.get(
            "market_total_xg",
            0,
        ),
        0.0,
    )

    if market_total <= 0:
        market_total = (
            lam_h
            + lam_a
        )

    totals_signal = get_totals_signal(
        market
    )

    total_point = totals_signal.get(
        "point"
    )

    # --------------------------------------------------------
    # Asian handicap
    # --------------------------------------------------------

    spread_target = market_spread_point(
        market
    )

    # --------------------------------------------------------
    # Scoreline scoring
    # --------------------------------------------------------

    scored = []

    for (
        (hg, ag),
        poisson_prob,
    ) in matrix.items():

        if poisson_prob <= 0:
            continue

        # Determine outcome category.
        if hg > ag:
            outcome = "home"

        elif hg == ag:
            outcome = "draw"

        else:
            outcome = "away"

        market_prob = market_outcomes[
            outcome
        ]

        model_prob = model_outcomes[
            outcome
        ]

        # ----------------------------------------------------
        # Market-vs-model outcome correction
        # ----------------------------------------------------
        #
        # If market says home is more likely than the model,
        # home-winning scores receive a boost.
        #
        # If market says draw is more likely, draws receive
        # a boost.
        #
        outcome_ratio = (
            market_prob
            / model_prob
        )

        outcome_factor = (
            outcome_ratio
            ** EXACT_SCORE_MARKET_WEIGHT
        )

        # ----------------------------------------------------
        # Exact-score probability remains important.
        # ----------------------------------------------------

        poisson_factor = (
            poisson_prob
            ** EXACT_SCORE_POISSON_WEIGHT
        )

        # ----------------------------------------------------
        # Total-goal alignment
        # ----------------------------------------------------

        score_total = (
            hg + ag
        )

        total_factor = 1.0

        if total_point is not None:

            distance = abs(
                score_total
                - total_point
            )

            # The further a score is from the market total,
            # the less representative it is.
            total_factor = math.exp(
                -0.5
                * (
                    distance
                    / 1.15
                ) ** 2
            )

        else:

            distance = abs(
                score_total
                - market_total
            )

            total_factor = math.exp(
                -0.5
                * (
                    distance
                    / 1.50
                ) ** 2
            )

        # ----------------------------------------------------
        # Over/Under direction
        # ----------------------------------------------------

        over_prob = totals_signal.get(
            "over_prob",
            0.5,
        )

        under_prob = totals_signal.get(
            "under_prob",
            0.5,
        )

        if score_total > 2.5:

            totals_direction_factor = (
                1.0
                + (
                    over_prob
                    - 0.5
                )
                * 0.30
            )

        elif score_total < 2.5:

            totals_direction_factor = (
                1.0
                + (
                    under_prob
                    - 0.5
                )
                * 0.30
            )

        else:

            totals_direction_factor = 1.0

        # ----------------------------------------------------
        # Spread / goal-margin alignment
        # ----------------------------------------------------

        spread_factor = 1.0

        if spread_target is not None:

            actual_margin = (
                hg - ag
            )

            margin_distance = abs(
                actual_margin
                - spread_target
            )

            spread_factor = math.exp(
                -0.5
                * (
                    margin_distance
                    / 1.25
                ) ** 2
            )

        # ----------------------------------------------------
        # Goal-expectation alignment
        # ----------------------------------------------------

        # Avoid absurd scorelines that technically belong to the
        # correct outcome but are far beyond the xG profile.

        expected_margin = (
            lam_h
            - lam_a
        )

        actual_margin = (
            hg - ag
        )

        margin_model_factor = math.exp(
            -0.5
            * (
                (
                    actual_margin
                    - expected_margin
                )
                / 1.75
            ) ** 2
        )

        # ----------------------------------------------------
        # Combined evidence score
        # ----------------------------------------------------

        evidence = (
            poisson_factor
            * outcome_factor
            * (
                0.72
                + 0.28
                * total_factor
            )
            * (
                0.88
                + 0.12
                * totals_direction_factor
            )
            * (
                0.88
                + 0.12
                * spread_factor
            )
            * (
                0.90
                + 0.10
                * margin_model_factor
            )
        )

        scored.append(
            {
                "score": (
                    hg,
                    ag,
                ),
                "evidence": evidence,
                "raw_probability":
                    poisson_prob,
                "outcome":
                    outcome,
            }
        )

    if not scored:

        return {
            "score": "1-1",
            "probability": 0.0,
            "reason":
                "No valid score candidates.",
        }

    # --------------------------------------------------------
    # UNIVERSAL DIRECTIONAL RULE
    # --------------------------------------------------------
    #
    # This is the part that prevents the old problem.
    #
    # If the market has a meaningful favorite, the exact score
    # should normally represent that favorite rather than a
    # generic draw cell.
    #
    # We still use the actual probability matrix to choose
    # between 1-0 / 2-1 / 2-0 / etc.
    # --------------------------------------------------------

    directional = (
        favorite_gap
        >= CLEAR_FAVORITE_GAP
    )

    strong_directional = (
        favorite_gap
        >= STRONG_FAVORITE_GAP
    )

    # xG edge
    xg_edge = (
        lam_h
        - lam_a
    )

    # Candidate scores sorted by evidence.
    scored_sorted = sorted(
        scored,
        key=lambda item:
            item["evidence"],
        reverse=True,
    )

    if directional:

        favorite_candidates = [
            item
            for item in scored_sorted
            if item["outcome"]
            == favorite
        ]

        if favorite_candidates:

            # ------------------------------------------------
            # For a strong market favorite, choose the best
            # representative score among that outcome.
            # ------------------------------------------------

            if strong_directional:

                selected = (
                    favorite_candidates[0]
                )

            else:

                # For moderate favorites, require the market
                # direction to also make football sense.
                #
                # If the favorite is home, xG should normally
                # not be materially lower.
                #
                # If it is away, same principle applies.
                #
                # If the market and xG disagree strongly, allow
                # the general evidence score to win.
                if favorite == "home":

                    if xg_edge >= (
                        -MIN_XG_EDGE_FOR_DIRECTION
                    ):

                        selected = (
                            favorite_candidates[0]
                        )

                    else:

                        selected = (
                            scored_sorted[0]
                        )

                elif favorite == "away":

                    if xg_edge <= (
                        MIN_XG_EDGE_FOR_DIRECTION
                    ):

                        selected = (
                            favorite_candidates[0]
                        )

                    else:

                        selected = (
                            scored_sorted[0]
                        )

                else:

                    selected = (
                        scored_sorted[0]
                    )

        else:

            selected = (
                scored_sorted[0]
            )

    else:

        selected = (
            scored_sorted[0]
        )

    hg, ag = selected["score"]

    # --------------------------------------------------------
    # Human-readable reason
    # --------------------------------------------------------

    if favorite == "home":

        reason = (
            "Market favors the home team; "
            "exact-score selection is constrained "
            "toward home-win scorelines."
        )

    elif favorite == "away":

        reason = (
            "Market favors the away team; "
            "exact-score selection is constrained "
            "toward away-win scorelines."
        )

    else:

        reason = (
            "Market is balanced; exact score is selected "
            "from the combined probability distribution."
        )

    return {
        "score":
            f"{hg}-{ag}",

        "probability":
            round(
                selected["raw_probability"]
                * 100.0,
                1,
            ),

        "reason":
            reason,
    }


# ============================================================
# SIMULATION
# ============================================================

def simulate_fixture_scorelines(
    lam_h,
    lam_a,
    n_sims=N_SIMS,
    dispersion_h=0.0,
    dispersion_a=0.0,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    def draw_goals(mean, alpha):
        alpha = max(float(alpha), 0.0)
        if alpha <= 1e-9:
            return rng.poisson(mean, size=n_sims)
        size = 1.0 / alpha
        p = size / (size + mean)
        return rng.negative_binomial(size, p, size=n_sims)

    home_goals = draw_goals(lam_h, dispersion_h)
    away_goals = draw_goals(lam_a, dispersion_a)

    tally = {}

    home_wins = 0
    draws = 0
    away_wins = 0

    home_cs = 0
    away_cs = 0

    for hg, ag in zip(
        home_goals,
        away_goals,
    ):

        hg = int(hg)
        ag = int(ag)

        key = (
            hg,
            ag,
        )

        tally[key] = (
            tally.get(
                key,
                0,
            )
            + 1
        )

        if hg > ag:
            home_wins += 1

        elif hg < ag:
            away_wins += 1

        else:
            draws += 1

        if ag == 0:
            home_cs += 1

        if hg == 0:
            away_cs += 1

    sim_matrix = {
        key:
            count / n_sims
        for key, count
        in tally.items()
    }

    ranked = sorted(
        tally.items(),
        key=lambda kv:
            kv[1],
        reverse=True,
    )

    # Ensure at least three entries.
    while len(ranked) < 3:
        ranked.append(
            (
                (
                    0,
                    0,
                ),
                0,
            )
        )

    top1 = ranked[0]
    top2 = ranked[1]
    top3 = ranked[2]

    top1_prob = (
        top1[1]
        / n_sims
        * 100.0
    )

    top2_prob = (
        top2[1]
        / n_sims
        * 100.0
    )

    top3_prob = (
        top3[1]
        / n_sims
        * 100.0
    )

    return {

        "sim_n":
            n_sims,

        "sim_top1_score":
            f"{top1[0][0]}-{top1[0][1]}",

        "sim_top1_prob":
            round(
                top1_prob,
                1,
            ),

        "sim_top2_score":
            f"{top2[0][0]}-{top2[0][1]}",

        "sim_top2_prob":
            round(
                top2_prob,
                1,
            ),

        "sim_top3_score":
            f"{top3[0][0]}-{top3[0][1]}",

        "sim_top3_prob":
            round(
                top3_prob,
                1,
            ),

        "sim_other_prob":
            round(
                max(
                    0.0,
                    100.0
                    - top1_prob
                    - top2_prob
                    - top3_prob,
                ),
                1,
            ),

        "sim_home_win_prob":
            round(
                home_wins
                / n_sims
                * 100.0,
                1,
            ),

        "sim_draw_prob":
            round(
                draws
                / n_sims
                * 100.0,
                1,
            ),

        "sim_away_win_prob":
            round(
                away_wins
                / n_sims
                * 100.0,
                1,
            ),

        "sim_home_cs_prob":
            round(
                home_cs
                / n_sims
                * 100.0,
                1,
            ),

        "sim_away_cs_prob":
            round(
                away_cs
                / n_sims
                * 100.0,
                1,
            ),
    }, sim_matrix


# ============================================================
# GAMEWEEK OVERRIDES
# ============================================================

def load_gameweek_overrides(
    file_path=OVERRIDES_FILE,
):

    if not os.path.exists(
        file_path
    ):
        return {}

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    except Exception:
        return {}


def apply_qualitative_calibration(
    norm_h,
    norm_a,
    h_raw,
    a_raw,
    lam_h,
    lam_a,
    consensus_outcome,
    external_overrides,
    matrix,
):

    fixture_key = (
        f"{norm_h}_vs_{norm_a}"
    )

    reverse_fixture_key = (
        f"{norm_a}_vs_{norm_h}"
    )

    override_data = (
        external_overrides.get(
            fixture_key
        )
        or external_overrides.get(
            reverse_fixture_key
        )
    )

    if override_data:

        hg = override_data.get(
            "home_goals"
        )

        ag = override_data.get(
            "away_goals"
        )

        key_factor = (
            override_data.get(
                "justification",
                "Custom gameweek override applied.",
            )
        )

        if (
            hg is not None
            and ag is not None
        ):

            consensus_outcome[
                "most_likely_score"
            ] = (
                f"{hg}-{ag}"
            )

            consensus_outcome[
                "most_likely_prob"
            ] = round(
                matrix.get(
                    (
                        hg,
                        ag,
                    ),
                    0.0,
                )
                * 100.0,
                1,
            )

        return (
            consensus_outcome,
            key_factor,
        )

    key_factor = (
        f"Market-aware model estimates "
        f"{h_raw} ({lam_h:.2f} xG) vs "
        f"{a_raw} ({lam_a:.2f} xG)."
    )

    return (
        consensus_outcome,
        key_factor,
    )


# ============================================================
# MAIN PREDICTION FUNCTION
# ============================================================


def _history_team_key(name):
    """Stable fixture-history key without changing the model's team aliases."""
    return " ".join(
        str(name or "")
        .lower()
        .replace("&", "and")
        .replace(".", "")
        .replace("-", " ")
        .split()
    )


def archive_fixture_predictions(df_output, history_file=FIXTURE_HISTORY_FILE):
    """
    Persist the model's first prediction for every fixture.

    The live fpl_fixture_predictions.json is intentionally overwritten each run;
    this history file is not. Later re-runs are stored for audit but do not
    replace the canonical pre-deadline prediction.
    """
    if df_output is None or df_output.empty:
        return 0

    history = {}
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                history = loaded
        except Exception:
            history = {}

    saved = 0

    for record in df_output.to_dict(orient="records"):
        gw = record.get("event")
        home = record.get("home_team")
        away = record.get("away_team")

        if gw is None or not home or not away:
            continue

        gw_key = str(int(gw))
        fixture_key = f"{_history_team_key(home)}__{_history_team_key(away)}"

        prediction_snapshot = {
            "saved_at_utc": pd.Timestamp.now('UTC').isoformat(),
            "event": int(gw),
            "home_team": home,
            "away_team": away,
            "predicted_home_xg": record.get("predicted_home_xg"),
            "predicted_away_xg": record.get("predicted_away_xg"),
            "raw_predicted_home_xg": record.get("raw_predicted_home_xg"),
            "raw_predicted_away_xg": record.get("raw_predicted_away_xg"),
            "fixture_calibration_home_factor": record.get("fixture_calibration_home_factor"),
            "fixture_calibration_away_factor": record.get("fixture_calibration_away_factor"),
            "fixture_calibration_version": record.get("fixture_calibration_version"),
            "fixture_calibration_sample_count": record.get("fixture_calibration_sample_count"),
            "adaptive_market_weight": record.get("adaptive_market_weight"),
            "adaptive_model_weight": record.get("adaptive_model_weight"),
            "outcome_market_weight": record.get("outcome_market_weight"),
            "outcome_model_weight": record.get("outcome_model_weight"),
            "market_model_disagreement": record.get("market_model_disagreement"),
            "internal_signal_consistency": record.get("internal_signal_consistency"),
            "internal_direction": record.get("internal_direction"),
            "market_direction": record.get("market_direction"),
            "independent_direction": record.get("independent_direction"),
            "live_direction": record.get("live_direction"),
            "dynamic_momentum_direction": record.get("dynamic_momentum_direction"),
            "market_model_share_gap": record.get("market_model_share_gap"),
            "adaptive_weight_reason": record.get("adaptive_weight_reason"),
            "home_goal_dispersion_alpha": record.get("home_goal_dispersion_alpha"),
            "away_goal_dispersion_alpha": record.get("away_goal_dispersion_alpha"),
            "home_live_goal_variance": record.get("home_live_goal_variance"),
            "away_live_goal_variance": record.get("away_live_goal_variance"),
            "home_cs_raw_grid": record.get("home_cs_raw_grid"),
            "away_cs_raw_grid": record.get("away_cs_raw_grid"),
            "home_cs_target": record.get("home_cs_target"),
            "away_cs_target": record.get("away_cs_target"),
            "home_cs_live_authority": record.get("home_cs_live_authority"),
            "away_cs_live_authority": record.get("away_cs_live_authority"),
            "final_predicted_score": record.get("final_predicted_score"),
            "final_confidence": record.get("final_confidence"),
            "confidence_label": record.get("confidence_label"),
            "home_win_prob": record.get("home_win_prob"),
            "draw_prob": record.get("draw_prob"),
            "away_win_prob": record.get("away_win_prob"),
            "home_cs_prob": record.get("home_cs_prob"),
            "away_cs_prob": record.get("away_cs_prob"),
            "market_home_win_prob": record.get("market_home_win_prob"),
            "market_draw_prob": record.get("market_draw_prob"),
            "market_away_win_prob": record.get("market_away_win_prob"),
            "market_lam_h": record.get("market_lam_h"),
            "market_lam_a": record.get("market_lam_a"),
            "market_total_xg": record.get("market_total_xg"),
            "independent_lam_h": record.get("independent_lam_h"),
            "independent_lam_a": record.get("independent_lam_a"),
            "source_lam_h": record.get("source_lam_h"),
            "source_lam_a": record.get("source_lam_a"),
            "live_team_form_matches_used": record.get("live_team_form_matches_used"),
            "live_home_matches": record.get("live_home_matches"),
            "live_away_matches": record.get("live_away_matches"),
            "live_home_weight": record.get("live_home_weight"),
            "live_away_weight": record.get("live_away_weight"),
            "live_home_attack_factor": record.get("live_home_attack_factor"),
            "live_away_attack_factor": record.get("live_away_attack_factor"),
            "live_home_defence_factor": record.get("live_home_defence_factor"),
            "live_away_defence_factor": record.get("live_away_defence_factor"),
            "live_xg_process_team_matches_used": record.get("live_xg_process_team_matches_used"),
            "live_xg_process_share": record.get("live_xg_process_share"),
            "live_home_goal_attack_factor": record.get("live_home_goal_attack_factor"),
            "live_away_goal_attack_factor": record.get("live_away_goal_attack_factor"),
            "live_home_xg_attack_factor": record.get("live_home_xg_attack_factor"),
            "live_away_xg_attack_factor": record.get("live_away_xg_attack_factor"),
            "live_home_goal_defence_factor": record.get("live_home_goal_defence_factor"),
            "live_away_goal_defence_factor": record.get("live_away_goal_defence_factor"),
            "live_home_xg_defence_factor": record.get("live_home_xg_defence_factor"),
            "live_away_xg_defence_factor": record.get("live_away_xg_defence_factor"),
            "live_home_xg_for_per_match": record.get("live_home_xg_for_per_match"),
            "live_home_xg_against_per_match": record.get("live_home_xg_against_per_match"),
            "live_away_xg_for_per_match": record.get("live_away_xg_for_per_match"),
            "live_away_xg_against_per_match": record.get("live_away_xg_against_per_match"),
            "h2h_matches": record.get("h2h_matches"),
            "key_factor": record.get("key_factor"),
        }

        fixture_store = history.setdefault(gw_key, {}).setdefault(
            fixture_key,
            {
                "home_team": home,
                "away_team": away,
            },
        )

        if "prediction" not in fixture_store:
            fixture_store["prediction"] = prediction_snapshot
            saved += 1
        else:
            # Preserve changed re-runs without touching canonical.
            canonical = fixture_store.get("prediction", {})
            signature_old = (
                canonical.get("final_predicted_score"),
                canonical.get("predicted_home_xg"),
                canonical.get("predicted_away_xg"),
            )
            signature_new = (
                prediction_snapshot.get("final_predicted_score"),
                prediction_snapshot.get("predicted_home_xg"),
                prediction_snapshot.get("predicted_away_xg"),
            )
            if signature_new != signature_old:
                fixture_store.setdefault("prediction_reruns", []).append(
                    prediction_snapshot
                )

    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"⚠️ Could not save fixture prediction history: {exc}")
        return 0

    return saved




# ==============================================================================
# [KEYWORD: LIVE_26_27_TEAM_FORM]
# ==============================================================================
def live_team_weight(matches_played):
    """
    Piecewise-linear authority for current-season team evidence.

    This is universal: no club-specific or fixture-specific exceptions.
    """
    n = max(0.0, safe_float(matches_played, 0.0))

    if n <= 0:
        return 0.0
    if n <= 1:
        return LIVE_TEAM_WEIGHT_MATCH_1 * n
    if n <= 5:
        return LIVE_TEAM_WEIGHT_MATCH_1 + (
            (n - 1.0) / 4.0
        ) * (LIVE_TEAM_WEIGHT_MATCH_5 - LIVE_TEAM_WEIGHT_MATCH_1)
    if n <= 10:
        return LIVE_TEAM_WEIGHT_MATCH_5 + (
            (n - 5.0) / 5.0
        ) * (LIVE_TEAM_WEIGHT_MATCH_10 - LIVE_TEAM_WEIGHT_MATCH_5)
    if n <= 20:
        return LIVE_TEAM_WEIGHT_MATCH_10 + (
            (n - 10.0) / 10.0
        ) * (LIVE_TEAM_WEIGHT_MATCH_20 - LIVE_TEAM_WEIGHT_MATCH_10)

    return min(
        LIVE_TEAM_WEIGHT_MAX,
        LIVE_TEAM_WEIGHT_MATCH_20 + 0.003 * (n - 20.0),
    )


def build_live_team_form_from_fpl_fixtures(fixtures, team_id_to_name, target_gw):
    """
    Build current-season GF/GA strength ratios using ONLY completed fixtures
    strictly before the Gameweek being predicted.

    Anti-leakage rule:
        fixture.finished must be True
        fixture.event must be < target_gw

    Returned attack factor:
        >1 means scoring above league average
        <1 means scoring below league average

    Returned defence factor is a CONCEDING factor:
        >1 means conceding more than league average (weaker defence)
        <1 means conceding less than league average (stronger defence)

    Raw goals are noisy, especially in GW1, so factors are bounded and then
    blended using live_team_weight().
    """
    team_rows = {}
    completed_matches = []

    for fixture in fixtures if isinstance(fixtures, list) else []:
        if not isinstance(fixture, dict):
            continue
        # FPL can expose a final score before the top-level `finished` flag flips.
        # Accept an official result when any of these completion signals is true:
        #   1) finished == True
        #   2) finished_provisional == True
        #   3) match has started and official API minutes reached 90+
        # Scores must still be present, and event < target_gw below prevents leakage.
        finished = bool(fixture.get('finished', False))
        finished_provisional = bool(fixture.get('finished_provisional', False))
        started = bool(fixture.get('started', False))
        api_minutes = safe_float(fixture.get('minutes'), 0.0)

        event = fixture.get('event')
        try:
            event = int(event)
        except (TypeError, ValueError):
            continue

        if event >= int(target_gw):
            continue

        hg = fixture.get('team_h_score')
        ag = fixture.get('team_a_score')
        if hg is None or ag is None:
            continue

        completion_signal = (
            finished
            or finished_provisional
            or (started and api_minutes >= 90.0)
        )
        if not completion_signal:
            continue

        try:
            hg = float(hg)
            ag = float(ag)
        except (TypeError, ValueError):
            continue

        home_name = team_id_to_name.get(fixture.get('team_h'), '')
        away_name = team_id_to_name.get(fixture.get('team_a'), '')
        home = canonical_team_key(home_name)
        away = canonical_team_key(away_name)
        if not home or not away:
            continue

        completed_matches.append((home, away, hg, ag))

        for team in (home, away):
            team_rows.setdefault(team, {
                'matches': 0,
                'gf': 0.0,
                'ga': 0.0,
                'wins': 0,
                'draws': 0,
                'losses': 0,
                'clean_sheets': 0,
                'failed_to_score': 0,
                'gf_series': [],
                'ga_series': [],
            })

        team_rows[home]['matches'] += 1
        team_rows[away]['matches'] += 1
        team_rows[home]['gf'] += hg
        team_rows[home]['ga'] += ag
        team_rows[away]['gf'] += ag
        team_rows[away]['ga'] += hg

        team_rows[home]['gf_series'].append(hg)
        team_rows[home]['ga_series'].append(ag)
        team_rows[away]['gf_series'].append(ag)
        team_rows[away]['ga_series'].append(hg)

        if hg == 0:
            team_rows[home]['failed_to_score'] += 1
        if ag == 0:
            team_rows[away]['failed_to_score'] += 1

        if ag == 0:
            team_rows[home]['clean_sheets'] += 1
        if hg == 0:
            team_rows[away]['clean_sheets'] += 1

        if hg > ag:
            team_rows[home]['wins'] += 1
            team_rows[away]['losses'] += 1
        elif hg < ag:
            team_rows[away]['wins'] += 1
            team_rows[home]['losses'] += 1
        else:
            team_rows[home]['draws'] += 1
            team_rows[away]['draws'] += 1

    if not completed_matches:
        return {}, {
            'completed_matches_used': 0,
            'league_goals_per_team_match': None,
            'completion_policy': 'finished_or_provisional_or_90min',
        }

    total_goals = sum(hg + ag for _, _, hg, ag in completed_matches)
    league_goals_per_team_match = total_goals / max(2.0 * len(completed_matches), 1.0)
    league_goals_per_team_match = max(0.25, league_goals_per_team_match)

    output = {}
    for team, row in team_rows.items():
        n = max(1, int(row['matches']))
        gf_pg = row['gf'] / n
        ga_pg = row['ga'] / n

        attack_factor = clamp(
            gf_pg / league_goals_per_team_match,
            LIVE_TEAM_FACTOR_MIN,
            LIVE_TEAM_FACTOR_MAX,
        )
        defence_factor = clamp(
            ga_pg / league_goals_per_team_match,
            LIVE_TEAM_FACTOR_MIN,
            LIVE_TEAM_FACTOR_MAX,
        )

        gf_series = [safe_float(v, 0.0) for v in row.get('gf_series', [])]
        ga_series = [safe_float(v, 0.0) for v in row.get('ga_series', [])]

        gf_variance = float(np.var(gf_series, ddof=0)) if gf_series else 0.0
        ga_variance = float(np.var(ga_series, ddof=0)) if ga_series else 0.0

        gf_zero_rate = (
            sum(1 for v in gf_series if v <= 0.0) / n
            if gf_series else 0.0
        )
        ga_zero_rate = (
            sum(1 for v in ga_series if v <= 0.0) / n
            if ga_series else 0.0
        )
        gf_3plus_rate = (
            sum(1 for v in gf_series if v >= 3.0) / n
            if gf_series else 0.0
        )
        ga_3plus_rate = (
            sum(1 for v in ga_series if v >= 3.0) / n
            if ga_series else 0.0
        )

        output[team] = {
            'matches': n,
            'gf': row['gf'],
            'ga': row['ga'],
            'gf_per_match': gf_pg,
            'ga_per_match': ga_pg,
            'wins': row['wins'],
            'draws': row['draws'],
            'losses': row['losses'],
            'points_per_game': (3.0 * row['wins'] + row['draws']) / n,
            'goal_difference_per_game': (row['gf'] - row['ga']) / n,
            'clean_sheets': row['clean_sheets'],
            'clean_sheet_rate': row['clean_sheets'] / n,
            'failed_to_score': row['failed_to_score'],
            'failed_to_score_rate': row['failed_to_score'] / n,
            'gf_variance': gf_variance,
            'ga_variance': ga_variance,
            'gf_zero_rate': gf_zero_rate,
            'ga_zero_rate': ga_zero_rate,
            'gf_3plus_rate': gf_3plus_rate,
            'ga_3plus_rate': ga_3plus_rate,
            'attack_factor': attack_factor,
            'defence_factor': defence_factor,
            'weight': live_team_weight(n),
        }

    return output, {
        'completed_matches_used': len(completed_matches),
        'league_goals_per_team_match': league_goals_per_team_match,
        'completion_policy': 'finished_or_provisional_or_90min',
    }


def build_live_xg_process_from_actual_history(
    history_file,
    fixtures,
    team_id_to_name,
    target_gw,
):
    """Build prediction-safe current-season xG attack/defence team ratings.

    Source: the project's archived FPL player actuals, which contain Opta/FPL
    expected_goals for completed Gameweeks. Player xG is summed to team xG.

    Two xG views are calculated:
      1. raw xG-for / xG-against relative to league average;
      2. opponent-adjusted latent attack / defence ratings, estimated
         iteratively with recency weighting and shrinkage toward neutral.

    The final xG-process factor blends those two views. This replaces part of
    the existing xG-process signal; it does NOT increase live-form authority.

    Anti-leakage:
      - only gw < target_gw is used;
      - only completed official fixtures are eligible;
      - team/GW rows are skipped when the official fixture list shows a
        double-Gameweek, because FPL event player stats are event-aggregated and
        cannot be cleanly allocated to individual opponents from this archive.
    """
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            history = json.load(f)
    except Exception:
        return {}, {
            "team_matches_used": 0,
            "league_xg_per_team_match": None,
            "source": "fpl_actual_history_unavailable",
        }

    fixture_counts = {}
    fixture_opponent = {}
    fixture_venue = {}
    completed_team_games = set()
    for fixture in fixtures if isinstance(fixtures, list) else []:
        if not isinstance(fixture, dict):
            continue
        try:
            gw = int(fixture.get("event"))
        except (TypeError, ValueError):
            continue
        if gw >= int(target_gw):
            continue

        finished = bool(fixture.get("finished", False))
        finished_provisional = bool(fixture.get("finished_provisional", False))
        started = bool(fixture.get("started", False))
        api_minutes = safe_float(fixture.get("minutes"), 0.0)
        if not (finished or finished_provisional or (started and api_minutes >= 90.0)):
            continue

        home_id = fixture.get("team_h")
        away_id = fixture.get("team_a")
        if home_id is None or away_id is None:
            continue
        home_id = int(home_id)
        away_id = int(away_id)
        for team_id, opponent_id, venue in (
            (home_id, away_id, "H"),
            (away_id, home_id, "A"),
        ):
            key = (gw, team_id)
            fixture_counts[key] = fixture_counts.get(key, 0) + 1
            fixture_opponent[key] = opponent_id
            fixture_venue[key] = venue
            completed_team_games.add(key)

    team_event = {}
    for gw_key, players in history.items() if isinstance(history, dict) else []:
        try:
            gw = int(gw_key)
        except (TypeError, ValueError):
            continue
        if gw >= int(target_gw) or not isinstance(players, dict):
            continue

        for row in players.values():
            if not isinstance(row, dict):
                continue
            try:
                team_id = int(row.get("team_id"))
                opponent_id = int(row.get("opponent_team"))
            except (TypeError, ValueError):
                continue
            key = (gw, team_id)
            if key not in completed_team_games or fixture_counts.get(key, 0) != 1:
                continue
            if opponent_id != fixture_opponent.get(key):
                continue

            entry = team_event.setdefault(key, {
                "xg_for": 0.0,
                "opponents": set(),
                "team_name": row.get("team_name") or team_id_to_name.get(team_id, ""),
            })
            entry["xg_for"] += max(0.0, safe_float(row.get("expected_goals"), 0.0))
            entry["opponents"].add(opponent_id)

    observations = []
    all_team_match_xg = []
    home_team_match_xg = []
    away_team_match_xg = []
    rows_by_team = {}

    for (gw, team_id), entry in team_event.items():
        if len(entry["opponents"]) != 1:
            continue
        opponent_id = next(iter(entry["opponents"]))
        opp_entry = team_event.get((gw, opponent_id))
        if not isinstance(opp_entry, dict) or len(opp_entry.get("opponents", set())) != 1:
            continue

        team_name = canonical_team_key(entry.get("team_name") or team_id_to_name.get(team_id, ""))
        opp_name = canonical_team_key(opp_entry.get("team_name") or team_id_to_name.get(opponent_id, ""))
        if not team_name or not opp_name:
            continue

        xgf = max(0.0, safe_float(entry.get("xg_for"), 0.0))
        xga = max(0.0, safe_float(opp_entry.get("xg_for"), 0.0))
        venue = fixture_venue.get((gw, team_id), "H")
        obs = {
            "gw": int(gw),
            "team": team_name,
            "opponent": opp_name,
            "venue": venue,
            "xgf": xgf,
            "xga": xga,
        }
        observations.append(obs)
        rows_by_team.setdefault(team_name, []).append(obs)
        all_team_match_xg.append(xgf)
        if venue == "H":
            home_team_match_xg.append(xgf)
        else:
            away_team_match_xg.append(xgf)

    if not all_team_match_xg:
        return {}, {
            "team_matches_used": 0,
            "league_xg_per_team_match": None,
            "source": "fpl_actual_history_xg",
        }

    league_xg = max(0.25, float(np.mean(all_team_match_xg)))
    home_xg_base = max(0.25, float(np.mean(home_team_match_xg))) if home_team_match_xg else league_xg
    away_xg_base = max(0.25, float(np.mean(away_team_match_xg))) if away_team_match_xg else league_xg

    # --------------------------------------------------------
    # Opponent-adjusted latent attack / defence ratings.
    # --------------------------------------------------------
    teams = sorted(rows_by_team)
    attack = {team: 1.0 for team in teams}
    defence = {team: 1.0 for team in teams}  # conceding factor: lower = stronger
    latest_gw = max((obs["gw"] for obs in observations), default=max(1, int(target_gw) - 1))

    def _weighted_log_rating(values, weights):
        if not values or not weights:
            return 1.0
        total_w = sum(weights)
        if total_w <= 0:
            return 1.0
        # Neutral pseudo-matches shrink small samples toward 1.0 in log space.
        log_sum = sum(w * math.log(max(0.20, v)) for v, w in zip(values, weights))
        denom = total_w + LIVE_XG_LATENT_PRIOR_MATCHES
        return math.exp(log_sum / max(denom, 1e-9))

    for _ in range(LIVE_XG_LATENT_ITERATIONS):
        new_attack = {}
        new_defence = {}
        for team in teams:
            att_values, att_weights = [], []
            def_values, def_weights = [], []
            for obs in rows_by_team.get(team, []):
                age = max(0, latest_gw - int(obs["gw"]))
                w = LIVE_XG_LATENT_RECENCY_DECAY ** age
                opp = obs["opponent"]
                own_base = home_xg_base if obs["venue"] == "H" else away_xg_base
                opp_base = away_xg_base if obs["venue"] == "H" else home_xg_base

                att_expected_without_own = own_base * max(0.40, defence.get(opp, 1.0))
                def_expected_without_own = opp_base * max(0.40, attack.get(opp, 1.0))

                att_values.append(max(0.20, obs["xgf"] / max(att_expected_without_own, 0.10)))
                def_values.append(max(0.20, obs["xga"] / max(def_expected_without_own, 0.10)))
                att_weights.append(w)
                def_weights.append(w)

            new_attack[team] = clamp(
                _weighted_log_rating(att_values, att_weights),
                LIVE_XG_LATENT_FACTOR_MIN,
                LIVE_XG_LATENT_FACTOR_MAX,
            )
            new_defence[team] = clamp(
                _weighted_log_rating(def_values, def_weights),
                LIVE_XG_LATENT_FACTOR_MIN,
                LIVE_XG_LATENT_FACTOR_MAX,
            )

        # Remove multiplicative scale drift so league-average attack/defence
        # remain centred at 1.0. This makes ratings identifiable and stable.
        if new_attack:
            att_geo = math.exp(sum(math.log(max(0.20, v)) for v in new_attack.values()) / len(new_attack))
            def_geo = math.exp(sum(math.log(max(0.20, v)) for v in new_defence.values()) / len(new_defence))
            attack = {
                t: clamp(v / max(att_geo, 1e-9), LIVE_XG_LATENT_FACTOR_MIN, LIVE_XG_LATENT_FACTOR_MAX)
                for t, v in new_attack.items()
            }
            defence = {
                t: clamp(v / max(def_geo, 1e-9), LIVE_XG_LATENT_FACTOR_MIN, LIVE_XG_LATENT_FACTOR_MAX)
                for t, v in new_defence.items()
            }

    output = {}
    for team, rows in rows_by_team.items():
        n = len(rows)
        xgf_pg = sum(v["xgf"] for v in rows) / max(n, 1)
        xga_pg = sum(v["xga"] for v in rows) / max(n, 1)
        raw_attack = clamp(
            xgf_pg / league_xg,
            LIVE_XG_PROCESS_FACTOR_MIN,
            LIVE_XG_PROCESS_FACTOR_MAX,
        )
        raw_defence = clamp(
            xga_pg / league_xg,
            LIVE_XG_PROCESS_FACTOR_MIN,
            LIVE_XG_PROCESS_FACTOR_MAX,
        )
        latent_attack = safe_float(attack.get(team), 1.0)
        latent_defence = safe_float(defence.get(team), 1.0)
        share = LIVE_XG_LATENT_SHARE

        output[team] = {
            "matches": n,
            "xg_for_per_match": xgf_pg,
            "xg_against_per_match": xga_pg,
            "raw_attack_factor": raw_attack,
            "raw_defence_factor": raw_defence,
            "latent_attack_factor": latent_attack,
            "latent_defence_factor": latent_defence,
            "attack_factor": clamp(
                (1.0 - share) * raw_attack + share * latent_attack,
                LIVE_XG_PROCESS_FACTOR_MIN,
                LIVE_XG_PROCESS_FACTOR_MAX,
            ),
            "defence_factor": clamp(
                (1.0 - share) * raw_defence + share * latent_defence,
                LIVE_XG_PROCESS_FACTOR_MIN,
                LIVE_XG_PROCESS_FACTOR_MAX,
            ),
            "latent_share": share,
        }

    return output, {
        "team_matches_used": len(all_team_match_xg),
        "league_xg_per_team_match": league_xg,
        "league_home_xg_per_team_match": home_xg_base,
        "league_away_xg_per_team_match": away_xg_base,
        "latent_share": LIVE_XG_LATENT_SHARE,
        "latent_prior_matches": LIVE_XG_LATENT_PRIOR_MATCHES,
        "latent_recency_decay": LIVE_XG_LATENT_RECENCY_DECAY,
        "source": "fpl_actual_history_xg_opponent_adjusted",
    }

def merge_live_result_and_xg_process(live_result, live_xg):
    """Replace part of noisy goals-form with xG process, without adding weight."""
    if not isinstance(live_result, dict):
        return None

    merged = dict(live_result)
    goal_attack = safe_float(live_result.get("attack_factor"), 1.0)
    goal_defence = safe_float(live_result.get("defence_factor"), 1.0)

    if isinstance(live_xg, dict) and int(live_xg.get("matches", 0) or 0) > 0:
        xg_attack = safe_float(live_xg.get("attack_factor"), 1.0)
        xg_defence = safe_float(live_xg.get("defence_factor"), 1.0)
        share = LIVE_XG_PROCESS_SHARE
        merged["goal_attack_factor"] = goal_attack
        merged["goal_defence_factor"] = goal_defence
        merged["xg_attack_factor"] = xg_attack
        merged["xg_defence_factor"] = xg_defence
        merged["xg_for_per_match"] = safe_float(live_xg.get("xg_for_per_match"), 0.0)
        merged["xg_against_per_match"] = safe_float(live_xg.get("xg_against_per_match"), 0.0)
        merged["xg_raw_attack_factor"] = safe_float(live_xg.get("raw_attack_factor"), xg_attack)
        merged["xg_raw_defence_factor"] = safe_float(live_xg.get("raw_defence_factor"), xg_defence)
        merged["xg_latent_attack_factor"] = safe_float(live_xg.get("latent_attack_factor"), xg_attack)
        merged["xg_latent_defence_factor"] = safe_float(live_xg.get("latent_defence_factor"), xg_defence)
        merged["xg_latent_share"] = safe_float(live_xg.get("latent_share"), 0.0)
        merged["attack_factor"] = (1.0 - share) * goal_attack + share * xg_attack
        merged["defence_factor"] = (1.0 - share) * goal_defence + share * xg_defence
        merged["xg_process_share"] = share
    else:
        merged["goal_attack_factor"] = goal_attack
        merged["goal_defence_factor"] = goal_defence
        merged["xg_attack_factor"] = None
        merged["xg_defence_factor"] = None
        merged["xg_for_per_match"] = None
        merged["xg_against_per_match"] = None
        merged["xg_raw_attack_factor"] = None
        merged["xg_raw_defence_factor"] = None
        merged["xg_latent_attack_factor"] = None
        merged["xg_latent_defence_factor"] = None
        merged["xg_latent_share"] = 0.0
        merged["xg_process_share"] = 0.0

    return merged


def blend_live_team_factor(prior_factor, live_factor, weight):
    """Bounded Bayesian-style interpolation between prior and live evidence."""
    prior = max(0.05, safe_float(prior_factor, 1.0))
    live = max(0.05, safe_float(live_factor, 1.0))
    w = clamp(safe_float(weight, 0.0), 0.0, LIVE_TEAM_WEIGHT_MAX)
    return (1.0 - w) * prior + w * live


def current_result_form_direction(live_h, live_a):
    """Return a bounded, sample-gated current-results direction in [-1, 1].

    Positive values favour the home side; negative values favour the away side.
    This deliberately uses actual current-season results (PPG), goal difference,
    scoring rate and failure-to-score rate rather than reusing market-derived
    information. Three matches are enough to matter, but not enough to dominate.
    """
    if not isinstance(live_h, dict) or not isinstance(live_a, dict):
        return 0.0, 0.0

    n_h = max(0, int(live_h.get("matches", 0) or 0))
    n_a = max(0, int(live_a.get("matches", 0) or 0))
    if n_h <= 0 or n_a <= 0:
        return 0.0, 0.0

    ppg_h = (3.0 * safe_float(live_h.get("wins"), 0.0) + safe_float(live_h.get("draws"), 0.0)) / n_h
    ppg_a = (3.0 * safe_float(live_a.get("wins"), 0.0) + safe_float(live_a.get("draws"), 0.0)) / n_a

    gd_h = safe_float(live_h.get("gf_per_match"), 0.0) - safe_float(live_h.get("ga_per_match"), 0.0)
    gd_a = safe_float(live_a.get("gf_per_match"), 0.0) - safe_float(live_a.get("ga_per_match"), 0.0)

    gf_h = safe_float(live_h.get("gf_per_match"), 0.0)
    gf_a = safe_float(live_a.get("gf_per_match"), 0.0)
    fts_h = safe_float(live_h.get("failed_to_score_rate"), 0.0)
    fts_a = safe_float(live_a.get("failed_to_score_rate"), 0.0)

    ppg_edge = clamp((ppg_h - ppg_a) / 3.0, -1.0, 1.0)
    gd_edge = math.tanh((gd_h - gd_a) / 2.0)
    scoring_edge = math.tanh((gf_h - gf_a) / 1.5)
    scoring_reliability_edge = clamp(fts_a - fts_h, -1.0, 1.0)

    raw = (
        0.45 * ppg_edge
        + 0.30 * gd_edge
        + 0.15 * scoring_edge
        + 0.10 * scoring_reliability_edge
    )

    # Faster than the xG-factor blend because W/D/L form is a separate
    # directional signal, but still capped so early-season noise cannot rule.
    authority = clamp(min(n_h, n_a) / 5.0, 0.0, 1.0)
    direction = math.tanh(1.35 * raw) * authority
    return clamp(direction, -1.0, 1.0), authority


def scoreline_outcome(score):
    """Map an 'H-A' score string to home/draw/away; return None if invalid."""
    try:
        hg, ag = [int(x) for x in str(score).split("-", 1)]
    except (TypeError, ValueError):
        return None
    if hg > ag:
        return "home"
    if hg < ag:
        return "away"
    return "draw"



def load_progressive_fixture_calibration(file_path=FIXTURE_CALIBRATION_FILE):
    neutral = {
        'home_factor': 1.0,
        'away_factor': 1.0,
        'sample_count': 0,
        'version': 'neutral',
        'enabled': False,
        'outcome_active': False,
        'outcome_version': 'neutral',
        'outcome_sample_count': 0,
        'outcome_factors': {'H': 1.0, 'D': 1.0, 'A': 1.0},
        'source_weight_active': False,
        'source_weight_version': 'neutral',
        'source_weight_sample_count': 0,
        'analytic_weight': FOOTBALL_ANALYTIC_WEIGHT,
        'monte_carlo_weight': FOOTBALL_MONTE_CARLO_WEIGHT,
        'market_gate_active': False,
        'market_gate_version': 'neutral',
        'market_gate_sample_count': 0,
        'market_gate_weights': {
            'aligned_full_market': SCORE_MARKET_WEIGHT,
            'form_neutral_reduced_market': min(SCORE_MARKET_WEIGHT, 0.20),
            'conflict_market_removed': 0.0,
        },
        'totals_dispersion_active': False,
        'totals_dispersion_version': 'neutral',
        'totals_dispersion_sample_count': 0,
        'totals_dispersion_multiplier': 1.0,
        'clean_sheet_active': False,
        'clean_sheet_version': 'neutral',
        'clean_sheet_home_factor': 1.0,
        'clean_sheet_away_factor': 1.0,
        'clean_sheet_home_samples': 0,
        'clean_sheet_away_samples': 0,
        'confidence_active': False,
        'confidence_version': 'neutral',
        'confidence_scale': 1.0,
        'confidence_sample_count': 0,
    }

    if not os.path.exists(file_path):
        return neutral

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as exc:
        print(f"[Fixture Calibration] Could not read {file_path}: {exc}")
        return neutral

    block = data.get('progressive_calibration', {}) if isinstance(data, dict) else {}
    if not isinstance(block, dict) or not block.get('enabled', False):
        return neutral

    home = block.get('home_lambda', {}) or {}
    away = block.get('away_lambda', {}) or {}

    outcome_block = data.get('outcome_probability_calibration', {}) if isinstance(data, dict) else {}
    outcome_factors = outcome_block.get('applied_factors', {}) if isinstance(outcome_block, dict) else {}
    source_block = data.get('source_weight_calibration', {}) if isinstance(data, dict) else {}
    market_gate_block = data.get('market_gate_calibration', {}) if isinstance(data, dict) else {}
    totals_dispersion_block = data.get('totals_dispersion_calibration', {}) if isinstance(data, dict) else {}
    clean_sheet_block = data.get('clean_sheet_calibration', {}) if isinstance(data, dict) else {}
    confidence_block = data.get('confidence_calibration', {}) if isinstance(data, dict) else {}

    source_active = bool(source_block.get('active', False))
    analytic_weight = safe_float(
        source_block.get('applied_analytic_weight'),
        FOOTBALL_ANALYTIC_WEIGHT,
    ) if source_active else FOOTBALL_ANALYTIC_WEIGHT
    analytic_weight = clamp(analytic_weight, 0.40, 0.70)
    monte_carlo_weight = 1.0 - analytic_weight

    return {
        'home_factor': clamp(safe_float(home.get('factor'), 1.0), 0.90, 1.10),
        'away_factor': clamp(safe_float(away.get('factor'), 1.0), 0.90, 1.10),
        'sample_count': int(block.get('xg_fixture_sample_count', 0) or 0),
        'version': block.get('version', 'fixture_progressive_lambda_v1'),
        'enabled': True,
        'outcome_active': bool(outcome_block.get('active', False)),
        'outcome_version': outcome_block.get('version', 'neutral'),
        'outcome_sample_count': int(outcome_block.get('probability_sample_count', 0) or 0),
        'outcome_factors': {
            'H': clamp(safe_float(outcome_factors.get('H'), 1.0), 0.80, 1.20),
            'D': clamp(safe_float(outcome_factors.get('D'), 1.0), 0.80, 1.20),
            'A': clamp(safe_float(outcome_factors.get('A'), 1.0), 0.80, 1.20),
        },
        'source_weight_active': source_active,
        'source_weight_version': source_block.get('version', 'neutral'),
        'source_weight_sample_count': int(source_block.get('sample_count', 0) or 0),
        'analytic_weight': analytic_weight,
        'monte_carlo_weight': monte_carlo_weight,
        'market_gate_active': bool(market_gate_block.get('active', False)),
        'market_gate_version': market_gate_block.get('version', 'neutral'),
        'market_gate_sample_count': int(
            market_gate_block.get('eligible_sample_count', 0) or 0
        ),
        'market_gate_weights': {
            'aligned_full_market': clamp(
                safe_float(
                    (market_gate_block.get('applied_weights', {}) or {}).get(
                        'aligned_full_market'
                    ),
                    SCORE_MARKET_WEIGHT,
                ),
                0.20, 0.55,
            ),
            'form_neutral_reduced_market': clamp(
                safe_float(
                    (market_gate_block.get('applied_weights', {}) or {}).get(
                        'form_neutral_reduced_market'
                    ),
                    min(SCORE_MARKET_WEIGHT, 0.20),
                ),
                0.05, 0.35,
            ),
            'conflict_market_removed': clamp(
                safe_float(
                    (market_gate_block.get('applied_weights', {}) or {}).get(
                        'conflict_market_removed'
                    ),
                    0.0,
                ),
                0.0, 0.15,
            ),
        },
        'totals_dispersion_active': bool(
            totals_dispersion_block.get('active', False)
        ),
        'totals_dispersion_version': totals_dispersion_block.get(
            'version', 'neutral'
        ),
        'totals_dispersion_sample_count': int(
            totals_dispersion_block.get('sample_count', 0) or 0
        ),
        'totals_dispersion_multiplier': clamp(
            safe_float(totals_dispersion_block.get('applied_multiplier'), 1.0),
            0.70, 1.30,
        ),
        'clean_sheet_active': bool(clean_sheet_block.get('active', False)),
        'clean_sheet_version': clean_sheet_block.get('version', 'neutral'),
        'clean_sheet_home_factor': clamp(
            safe_float(clean_sheet_block.get('home_factor'), 1.0),
            0.85, 1.15,
        ),
        'clean_sheet_away_factor': clamp(
            safe_float(clean_sheet_block.get('away_factor'), 1.0),
            0.85, 1.15,
        ),
        'clean_sheet_home_samples': int(
            (clean_sheet_block.get('home', {}) or {}).get('sample_count', 0) or 0
        ),
        'clean_sheet_away_samples': int(
            (clean_sheet_block.get('away', {}) or {}).get('sample_count', 0) or 0
        ),
        'confidence_active': bool(confidence_block.get('active', False)),
        'confidence_version': confidence_block.get('version', 'neutral'),
        'confidence_scale': clamp(
            safe_float(confidence_block.get('applied_scale'), 1.0),
            0.70, 1.20,
        ),
        'confidence_sample_count': int(
            confidence_block.get('sample_count', 0) or 0
        ),
    }



def apply_fixture_outcome_calibration(probs, fixture_calibration):
    """Apply guarded population-level H/D/A calibration and renormalise."""
    base = normalize_probs(probs)
    if not fixture_calibration.get('outcome_active', False):
        return base

    factors = fixture_calibration.get('outcome_factors', {}) or {}
    adjusted = [
        base[0] * clamp(safe_float(factors.get('H'), 1.0), 0.80, 1.20),
        base[1] * clamp(safe_float(factors.get('D'), 1.0), 0.80, 1.20),
        base[2] * clamp(safe_float(factors.get('A'), 1.0), 0.80, 1.20),
    ]
    return normalize_probs(adjusted)




def predict_team_match_outcomes():

    data_dir = DATA_DIR

    fixture_calibration = load_progressive_fixture_calibration()
    print(
        "[Fixture Calibration] "
        f"{fixture_calibration['version']} | "
        f"Home λ ×{fixture_calibration['home_factor']:.4f} | "
        f"Away λ ×{fixture_calibration['away_factor']:.4f} | "
        f"samples={fixture_calibration['sample_count']}"
    )
    outcome_factors = fixture_calibration.get('outcome_factors', {})
    print(
        "[Outcome Calibration] "
        f"{fixture_calibration.get('outcome_version', 'neutral')} | "
        f"active={fixture_calibration.get('outcome_active', False)} | "
        f"H ×{safe_float(outcome_factors.get('H'), 1.0):.4f} | "
        f"D ×{safe_float(outcome_factors.get('D'), 1.0):.4f} | "
        f"A ×{safe_float(outcome_factors.get('A'), 1.0):.4f} | "
        f"samples={fixture_calibration.get('outcome_sample_count', 0)}"
    )
    print(
        "[Source Weight Calibration] "
        f"{fixture_calibration.get('source_weight_version', 'neutral')} | "
        f"active={fixture_calibration.get('source_weight_active', False)} | "
        f"analytic={fixture_calibration.get('analytic_weight', FOOTBALL_ANALYTIC_WEIGHT):.4f} | "
        f"MC={fixture_calibration.get('monte_carlo_weight', FOOTBALL_MONTE_CARLO_WEIGHT):.4f} | "
        f"samples={fixture_calibration.get('source_weight_sample_count', 0)}"
    )

    market_gate_weights = fixture_calibration.get('market_gate_weights', {}) or {}
    print(
        "[Market Gate Calibration] "
        f"{fixture_calibration.get('market_gate_version', 'neutral')} | "
        f"active={fixture_calibration.get('market_gate_active', False)} | "
        f"aligned={safe_float(market_gate_weights.get('aligned_full_market'), SCORE_MARKET_WEIGHT):.4f} | "
        f"neutral={safe_float(market_gate_weights.get('form_neutral_reduced_market'), min(SCORE_MARKET_WEIGHT, 0.20)):.4f} | "
        f"conflict={safe_float(market_gate_weights.get('conflict_market_removed'), 0.0):.4f} | "
        f"samples={fixture_calibration.get('market_gate_sample_count', 0)}"
    )
    print(
        "[Totals/Dispersion Calibration] "
        f"{fixture_calibration.get('totals_dispersion_version', 'neutral')} | "
        f"active={fixture_calibration.get('totals_dispersion_active', False)} | "
        f"alpha ×{fixture_calibration.get('totals_dispersion_multiplier', 1.0):.4f} | "
        f"samples={fixture_calibration.get('totals_dispersion_sample_count', 0)}"
    )

    print(
        "[Clean Sheet Calibration] "
        f"{fixture_calibration.get('clean_sheet_version', 'neutral')} | "
        f"active={fixture_calibration.get('clean_sheet_active', False)} | "
        f"home ×{fixture_calibration.get('clean_sheet_home_factor', 1.0):.4f} | "
        f"away ×{fixture_calibration.get('clean_sheet_away_factor', 1.0):.4f} | "
        f"samples={fixture_calibration.get('clean_sheet_home_samples', 0)}/"
        f"{fixture_calibration.get('clean_sheet_away_samples', 0)}"
    )
    print(
        "[Confidence Calibration] "
        f"{fixture_calibration.get('confidence_version', 'neutral')} | "
        f"active={fixture_calibration.get('confidence_active', False)} | "
        f"scale ×{fixture_calibration.get('confidence_scale', 1.0):.4f} | "
        f"samples={fixture_calibration.get('confidence_sample_count', 0)}"
    )

    matches_path = os.path.join(
        data_dir,
        "matches.json",
    )

    external_overrides = (
        load_gameweek_overrides(
            OVERRIDES_FILE
        )
    )

    # --------------------------------------------------------
    # LOAD HISTORICAL MATCHES
    # --------------------------------------------------------

    matches_list = []
    h2h_records = {}

    if os.path.exists(
        matches_path
    ):

        try:

            with open(
                matches_path,
                "r",
                encoding="utf-8",
            ) as f:
                matches_list = json.load(
                    f
                ).get(
                    "matches",
                    [],
                )

        except Exception as e:

            print(
                "[Warning] Could not load "
                f"{matches_path}: {e}"
            )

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

    (
        team_form,
        league_home_avg,
        league_away_avg,
    ) = build_team_form(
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

    promoted_form = (
        load_promoted_team_form(
            base_dir=data_dir,
            global_h2h_records=h2h_records,
        )
    )

    for key, stats in (
        promoted_form.items()
    ):

        if key not in team_form:

            team_form[key] = stats

    # --------------------------------------------------------
    # MARKET DATA
    # --------------------------------------------------------

    (
        market_attack_form,
        market_defense_form,
    ) = load_market_form_factors(
        MARKET_FILE,
        league_home_avg,
        league_away_avg,
    )

    market_fixture_lookup = (
        load_market_fixture_lambdas(
            MARKET_FILE
        )
    )

    # --------------------------------------------------------
    # OPTIONAL MARKET FORM
    # --------------------------------------------------------
    # Disabled by default because it is derived from the same market
    # dataset as fixture-level market xG. Using both heavily would
    # double-count the market signal.

    for team in team_form:

        if team in market_attack_form:

            team_form[team][
                "home_attack"
            ] = (

                (
                    1.0
                    - MARKET_FORM_BLEND_WEIGHT
                )
                * team_form[team][
                    "home_attack"
                ]

                +

                MARKET_FORM_BLEND_WEIGHT
                * market_attack_form[
                    team
                ]
            )

            team_form[team][
                "away_attack"
            ] = (

                (
                    1.0
                    - MARKET_FORM_BLEND_WEIGHT
                )
                * team_form[team][
                    "away_attack"
                ]

                +

                MARKET_FORM_BLEND_WEIGHT
                * market_attack_form[
                    team
                ]
            )

        if team in market_defense_form:

            team_form[team][
                "home_defense"
            ] = (

                (
                    1.0
                    - MARKET_FORM_BLEND_WEIGHT
                )
                * team_form[team][
                    "home_defense"
                ]

                +

                MARKET_FORM_BLEND_WEIGHT
                * market_defense_form[
                    team
                ]
            )

            team_form[team][
                "away_defense"
            ] = (

                (
                    1.0
                    - MARKET_FORM_BLEND_WEIGHT
                )
                * team_form[team][
                    "away_defense"
                ]

                +

                MARKET_FORM_BLEND_WEIGHT
                * market_defense_form[
                    team
                ]
            )

    # --------------------------------------------------------
    # FPL API
    # --------------------------------------------------------

    bootstrap_url = (
        "https://fantasy.premierleague.com/api/"
        "bootstrap-static/"
    )

    fixtures_url = (
        "https://fantasy.premierleague.com/api/"
        "fixtures/"
    )

    try:

        boot_response = requests.get(
            bootstrap_url,
            timeout=15,
        )

        boot_response.raise_for_status()

        boot_resp = (
            boot_response.json()
        )

        # ----------------------------------------------------
        # GAMEWEEK
        # ----------------------------------------------------

        if TARGET_GW is not None:

            target_gw = int(
                TARGET_GW
            )

        else:

            target_gw = next(
                (
                    event["id"]
                    for event
                    in boot_resp.get(
                        "events",
                        [],
                    )
                    if event.get(
                        "is_next"
                    )
                ),
                1,
            )

        fpl_teams_map = {
            team["id"]:
                team["name"]

            for team
            in boot_resp.get(
                "teams",
                [],
            )
        }

        # ----------------------------------------------------
        # PLAYER DATA
        # ----------------------------------------------------

        raw_players = [

            {
                "team_name":
                    fpl_teams_map.get(
                        element.get(
                            "team"
                        ),
                        "",
                    ),

                "expected_goals":
                    element.get(
                        "expected_goals",
                        0,
                    ),

                "expected_assists":
                    element.get(
                        "expected_assists",
                        0,
                    ),

                "minutes":
                    element.get(
                        "minutes",
                        0,
                    ),

                "starts":
                    element.get(
                        "starts",
                        0,
                    ),

                "clean_sheets":
                    element.get(
                        "clean_sheets",
                        0,
                    ),

                "element_type":
                    element.get(
                        "element_type",
                        0,
                    ),

                "status":
                    element.get(
                        "status",
                        "a",
                    ),

                "chance_of_playing_next_round":
                    element.get(
                        "chance_of_playing_next_round"
                    ),
            }

            for element
            in boot_resp.get(
                "elements",
                [],
            )
        ]

        (
            player_xg_ratio,
            player_defense_ratio,
            player_attack_profiles,
        ) = compute_team_player_xg_ratio(raw_players)
        lineup_availability = compute_lineup_availability_factors(raw_players)

        # ----------------------------------------------------
        # FIXTURES
        # ----------------------------------------------------

        fixture_response = requests.get(
            fixtures_url,
            timeout=15,
        )

        fixture_response.raise_for_status()

        fix_resp = fixture_response.json()

        # ----------------------------------------------------
        # LIVE 26/27 TEAM PERFORMANCE
        # ----------------------------------------------------
        # Only completed fixtures BEFORE target_gw are included.
        # This guarantees that the match being predicted can never leak into its
        # own inputs.
        live_team_form, live_team_meta = build_live_team_form_from_fpl_fixtures(
            fix_resp,
            fpl_teams_map,
            target_gw,
        )

        live_xg_process, live_xg_meta = build_live_xg_process_from_actual_history(
            FPL_ACTUAL_HISTORY_FILE,
            fix_resp,
            fpl_teams_map,
            target_gw,
        )

        print(
            f"[Live Team Form] {live_team_meta.get('completed_matches_used', 0)} "
            f"completed prior-GW matches available for GW{target_gw}."
        )
        print(
            f"[Live xG Process] {live_xg_meta.get('team_matches_used', 0)} "
            f"team-match xG observations available before GW{target_gw}."
        )
        print(
            f"[Opponent-Adjusted xG Ratings] active="
            f"{bool(live_xg_meta.get('team_matches_used', 0))} | "
            f"latent_share={LIVE_XG_LATENT_SHARE:.2f} | "
            f"prior_matches={LIVE_XG_LATENT_PRIOR_MATCHES:.1f} | "
            f"recency_decay={LIVE_XG_LATENT_RECENCY_DECAY:.2f}"
        )

        adaptive_rho_base, adaptive_rho_diag = learn_adaptive_dixon_coles_rho(
            FIXTURE_HISTORY_FILE,
            target_gw,
        )
        print(
            f"[Adaptive Dixon-Coles] active={adaptive_rho_diag.get('active', False)} | "
            f"rho={adaptive_rho_base:.4f} | "
            f"raw_fit={adaptive_rho_diag.get('raw_fitted_rho', DIXON_COLES_RHO_PRIOR):.4f} | "
            f"sample_weight={adaptive_rho_diag.get('sample_weight', 0.0):.3f} | "
            f"samples={adaptive_rho_diag.get('sample_count', 0)}"
        )

        effective_home_advantage, home_adv_diag = learned_home_advantage_factor(
            live_xg_meta,
            league_home_avg,
            league_away_avg,
        )
        print(
            f"[Learned Home Advantage] factor={effective_home_advantage:.4f} | "
            f"baseline={HOME_ADVANTAGE:.4f} | "
            f"sample_weight={home_adv_diag.get('sample_weight', 0.0):.3f} | "
            f"matches={home_adv_diag.get('matches', 0)}"
        )

        lineup_reductions = sum(
            1 for v in lineup_availability.values()
            if safe_float(v.get('attack_modifier'), 1.0) < 0.999
            or safe_float(v.get('defence_conceding_modifier'), 1.0) > 1.001
        )
        print(
            f"[Lineup Availability] active=True | affected_teams={lineup_reductions} | "
            f"max_attack_penalty={LINEUP_ATTACK_MAX_PENALTY:.2%} | "
            f"max_defence_penalty={LINEUP_DEFENCE_MAX_PENALTY:.2%}"
        )

        gw_fixtures = [

            fixture

            for fixture
            in fix_resp

            if fixture.get(
                "event"
            ) == target_gw

            and not fixture.get(
                "finished",
                False,
            )
        ]

        # Fallback if selected GW has no fixtures.
        if not gw_fixtures:

            upcoming = [

                fixture

                for fixture
                in fix_resp

                if not fixture.get(
                    "finished",
                    False,
                )

                and fixture.get(
                    "event"
                ) is not None
            ]

            if upcoming:

                target_gw = upcoming[0].get(
                    "event"
                )

                gw_fixtures = [

                    fixture

                    for fixture
                    in fix_resp

                    if fixture.get(
                        "event"
                    ) == target_gw

                    and not fixture.get(
                        "finished",
                        False,
                    )
                ]

        # ----------------------------------------------------
        # DYNAMIC TEAM FDR / STRENGTH
        # ----------------------------------------------------
        # Uses only archived PRE-MATCH market expectation + completed prior-GW
        # results. It changes the FDR component only; locked fixture-market weights
        # and the existing live GF/GA form stream remain unchanged.
        dynamic_fdr_payload = load_dynamic_team_ratings()
        dynamic_target_gw = dynamic_fdr_payload.get("target_gameweek")
        if dynamic_target_gw is not None and int(dynamic_target_gw) != int(target_gw):
            print(
                f"[Dynamic FDR Warning] rating file targets GW{dynamic_target_gw}, "
                f"fixture model targets GW{target_gw}. Falling back conservatively "
                "to official FPL FDR where team evidence is unavailable."
            )

        predictions = []

        # ====================================================
        # FIXTURE LOOP
        # ====================================================

        for fix in gw_fixtures:

            h_raw = fpl_teams_map.get(
                fix.get(
                    "team_h"
                ),
                "",
            )

            a_raw = fpl_teams_map.get(
                fix.get(
                    "team_a"
                ),
                "",
            )

            norm_h = canonical_team_key(
                h_raw
            )

            norm_a = canonical_team_key(
                a_raw
            )

            # ------------------------------------------------
            # FDR
            # ------------------------------------------------

            fdr_home = safe_float(
                fix.get(
                    "team_h_difficulty",
                    3,
                ),
                3.0,
            )

            fdr_away = safe_float(
                fix.get(
                    "team_a_difficulty",
                    3,
                ),
                3.0,
            )

            # Official FPL fields are fixture difficulties:
            #   home side difficulty is created by AWAY-team strength;
            #   away side difficulty is created by HOME-team strength.
            # Blend those official values with our prediction-safe dynamic rating.
            official_fdr_home = float(fdr_home)
            official_fdr_away = float(fdr_away)

            (
                fdr_home,
                model_fdr_away_team,
                dynamic_matches_away_team,
                dynamic_weight_away_team,
            ) = effective_fdr(
                official_fdr_home,
                a_raw,
                dynamic_fdr_payload,
                use_live=False,
            )

            (
                fdr_away,
                model_fdr_home_team,
                dynamic_matches_home_team,
                dynamic_weight_home_team,
            ) = effective_fdr(
                official_fdr_away,
                h_raw,
                dynamic_fdr_payload,
                use_live=False,
            )

            # ------------------------------------------------
            # TEAM STATS
            # ------------------------------------------------

            default_stats = {

                "home_attack": 0.85,
                "home_defense": 1.15,

                "away_attack": 0.85,
                "away_defense": 1.15,
            }

            h_stats = (
                team_form.get(
                    norm_h
                )
                or default_stats
            )

            a_stats = (
                team_form.get(
                    norm_a
                )
                or default_stats
            )

            # ------------------------------------------------
            # FDR MODIFIERS
            # ------------------------------------------------

            fdr_home_mod = (
                1.0
                + (
                    3.0
                    - fdr_home
                )
                * FDR_STRENGTH
            )

            fdr_away_mod = (
                1.0
                + (
                    3.0
                    - fdr_away
                )
                * FDR_STRENGTH
            )

            fdr_home_mod = clamp(
                fdr_home_mod,
                0.70,
                1.30,
            )

            fdr_away_mod = clamp(
                fdr_away_mod,
                0.70,
                1.30,
            )

            # ------------------------------------------------
            # PLAYER RATIOS
            # ------------------------------------------------

            player_ratio_h = (
                player_xg_ratio.get(
                    norm_h,
                    1.0,
                )
            )

            player_ratio_a = (
                player_xg_ratio.get(
                    norm_a,
                    1.0,
                )
            )

            player_defense_h = player_defense_ratio.get(norm_h, 1.0)
            player_defense_a = player_defense_ratio.get(norm_a, 1.0)
            player_profile_h = player_attack_profiles.get(norm_h, {})
            player_profile_a = player_attack_profiles.get(norm_a, {})

            # Combine goals-conceded data with FPL clean-sheet data.
            # Values above 1.0 represent stronger-than-average defence.
            home_defense_strength = (
                (1.0 - CLEAN_SHEET_BLEND_WEIGHT)
                * (1.0 / max(h_stats["home_defense"], 0.20))
                + CLEAN_SHEET_BLEND_WEIGHT * player_defense_h
            )
            away_defense_strength = (
                (1.0 - CLEAN_SHEET_BLEND_WEIGHT)
                * (1.0 / max(a_stats["away_defense"], 0.20))
                + CLEAN_SHEET_BLEND_WEIGHT * player_defense_a
            )

            home_defense_strength = clamp(home_defense_strength, 0.65, 1.45)
            away_defense_strength = clamp(away_defense_strength, 0.65, 1.45)

            # ------------------------------------------------
            # INDEPENDENT ATTACK MODEL
            # ------------------------------------------------

            blended_attack_h = (
                PLAYER_XG_BLEND_WEIGHT
                * player_ratio_h

                +

                (
                    1.0
                    - PLAYER_XG_BLEND_WEIGHT
                )
                * h_stats[
                    "home_attack"
                ]
            )

            blended_attack_a = (
                PLAYER_XG_BLEND_WEIGHT
                * player_ratio_a

                +

                (
                    1.0
                    - PLAYER_XG_BLEND_WEIGHT
                )
                * a_stats[
                    "away_attack"
                ]
            )

            # A small second-order personnel modifier distinguishes teams whose
            # attacking threat is concentrated in genuinely high-xGI players.
            # It is deliberately bounded because aggregate player xG already has
            # substantial authority above.
            profile_quality_h = safe_float(player_profile_h.get("quality_index", 1.0), 1.0)
            profile_quality_a = safe_float(player_profile_a.get("quality_index", 1.0), 1.0)
            profile_mod_h = clamp(
                1.0 + PLAYER_ATTACK_PROFILE_WEIGHT * (profile_quality_h - 1.0),
                PLAYER_ATTACK_PROFILE_MOD_MIN,
                PLAYER_ATTACK_PROFILE_MOD_MAX,
            )
            profile_mod_a = clamp(
                1.0 + PLAYER_ATTACK_PROFILE_WEIGHT * (profile_quality_a - 1.0),
                PLAYER_ATTACK_PROFILE_MOD_MIN,
                PLAYER_ATTACK_PROFILE_MOD_MAX,
            )
            blended_attack_h *= profile_mod_h
            blended_attack_a *= profile_mod_a

            # ------------------------------------------------
            # LIVE 26/27 TEAM FORM BLEND
            # ------------------------------------------------
            live_h_raw = live_team_form.get(norm_h)
            live_a_raw = live_team_form.get(norm_a)
            live_xg_h = live_xg_process.get(norm_h)
            live_xg_a = live_xg_process.get(norm_a)

            live_h = merge_live_result_and_xg_process(live_h_raw, live_xg_h)
            live_a = merge_live_result_and_xg_process(live_a_raw, live_xg_a)

            live_h_weight = safe_float(
                live_h.get('weight', 0.0) if live_h else 0.0,
                0.0,
            )
            live_a_weight = safe_float(
                live_a.get('weight', 0.0) if live_a else 0.0,
                0.0,
            )

            if live_h:
                blended_attack_h = blend_live_team_factor(
                    blended_attack_h,
                    live_h.get('attack_factor', 1.0),
                    live_h_weight,
                )

            if live_a:
                blended_attack_a = blend_live_team_factor(
                    blended_attack_a,
                    live_a.get('attack_factor', 1.0),
                    live_a_weight,
                )

            # Base historical defence is a GOALS-CONCEDED ratio:
            #   < 1.0 = stronger defence / concedes less than average
            #   > 1.0 = weaker defence / concedes more than average
            #
            # Blend it with current-season conceding evidence using the same
            # bounded team-specific live authority.
            effective_home_defense = h_stats.get('home_defense', 1.0)
            effective_away_defense = a_stats.get('away_defense', 1.0)

            if live_h:
                effective_home_defense = blend_live_team_factor(
                    effective_home_defense,
                    live_h.get('defence_factor', 1.0),
                    live_h_weight,
                )

            if live_a:
                effective_away_defense = blend_live_team_factor(
                    effective_away_defense,
                    live_a.get('defence_factor', 1.0),
                    live_a_weight,
                )

            # Do not allow a tiny early-season sample (or an extreme historical
            # ratio) to explode/collapse the independent attack model.
            effective_home_defense = clamp(
                effective_home_defense,
                0.65,
                1.45,
            )
            effective_away_defense = clamp(
                effective_away_defense,
                0.65,
                1.45,
            )

            # ------------------------------------------------
            # LINEUP AVAILABILITY (SMALL RESIDUAL ADJUSTMENT)
            # ------------------------------------------------
            lineup_h = lineup_availability.get(norm_h, {})
            lineup_a = lineup_availability.get(norm_a, {})
            lineup_attack_h = safe_float(lineup_h.get("attack_modifier"), 1.0)
            lineup_attack_a = safe_float(lineup_a.get("attack_modifier"), 1.0)
            lineup_defence_h = safe_float(lineup_h.get("defence_conceding_modifier"), 1.0)
            lineup_defence_a = safe_float(lineup_a.get("defence_conceding_modifier"), 1.0)

            # ------------------------------------------------
            # INDEPENDENT EXPECTED GOALS
            # ------------------------------------------------
            #
            # IMPORTANT:
            # Because these are CONCEDING ratios, they must multiply the
            # opponent's attacking rate directly:
            #   strong defence (<1) -> suppress opponent xG
            #   weak defence (>1)   -> raise opponent xG
            #
            # The previous implementation inverted these ratios, which meant
            # a strong defence could *increase* the opponent's attack lambda.
            # That is what produced cases such as Man Utd's attack component
            # becoming abnormally large against Man City's strong defence.

            lam_h_independent = max(
                0.10,

                league_home_avg
                * blended_attack_h
                * fdr_home_mod
                * effective_away_defense
                * lineup_attack_h
                * lineup_defence_a
                * effective_home_advantage,
            )

            lam_a_independent = max(
                0.10,

                league_away_avg
                * blended_attack_a
                * fdr_away_mod
                * effective_home_defense
                * lineup_attack_a
                * lineup_defence_h
                / effective_home_advantage,
            )

            # ------------------------------------------------
            # H2H
            # ------------------------------------------------

            h2h_info = (
                get_h2h_goal_averages(
                    h2h_records,
                    norm_h,
                    norm_a,
                )
            )

            if h2h_info is not None:

                # H2H influence scales with sample size. A couple of
                # historical matches are useful context, but they are
                # not strong enough to override current team/market data.
                h2h_n = h2h_info["matches"]
                if h2h_n <= 2:
                    h2h_weight = 0.03
                elif h2h_n <= 5:
                    h2h_weight = 0.06
                else:
                    h2h_weight = H2H_WEIGHT

                lam_h_independent = (
                    (1.0 - h2h_weight) * lam_h_independent
                    + h2h_weight * h2h_info["avg_home_goals"]
                )

                lam_a_independent = (
                    (1.0 - h2h_weight) * lam_a_independent
                    + h2h_weight * h2h_info["avg_away_goals"]
                )

            # ------------------------------------------------
            # MARKET FIXTURE
            # ------------------------------------------------

            market = (
                market_fixture_lookup.get(
                    (
                        norm_h,
                        norm_a,
                    )
                )
            )

            # ------------------------------------------------
            # FINAL XG ENSEMBLE
            # ------------------------------------------------
            # The independent football model and fixture market are
            # separate information sources. Market xG is important, but
            # it does not erase player/FDR/defence/H2H information.

            dynamic_home_momentum = _dynamic_momentum(
                h_raw,
                dynamic_fdr_payload,
            )
            dynamic_away_momentum = _dynamic_momentum(
                a_raw,
                dynamic_fdr_payload,
            )

            lam_h, lam_a, market_blend_diag = blend_xg_evidence(
                lam_h_independent,
                lam_a_independent,
                market,
                live_h=live_h,
                live_a=live_a,
                live_h_weight=live_h_weight,
                live_a_weight=live_a_weight,
                dynamic_home_momentum=dynamic_home_momentum,
                dynamic_away_momentum=dynamic_away_momentum,
            )

            # Totals and Asian spread are secondary market constraints.
            lam_h, lam_a = calibrate_market_xg(
                lam_h,
                lam_a,
                market if market is not None else {},
            )

            # ------------------------------------------------
            # PROGRESSIVE FIXTURE CALIBRATION
            # ------------------------------------------------
            raw_lam_h = lam_h
            raw_lam_a = lam_a

            fixture_calibration_home_factor = fixture_calibration['home_factor']
            fixture_calibration_away_factor = fixture_calibration['away_factor']

            lam_h *= fixture_calibration_home_factor
            lam_a *= fixture_calibration_away_factor

            # ------------------------------------------------
            # FINAL SAFETY
            # ------------------------------------------------

            lam_h = clamp(
                lam_h,
                0.05,
                5.50,
            )

            lam_a = clamp(
                lam_a,
                0.05,
                5.50,
            )

            # ------------------------------------------------
            # DIXON-COLES SCORE DISTRIBUTION
            # ------------------------------------------------

            dynamic_rho = get_dynamic_rho(
                h_stats["home_defense"],
                a_stats["away_defense"],
                adaptive_rho_base,
            )

            market_total_for_dispersion = safe_float(
                market.get("market_total_xg", 0.0) if market else 0.0,
                0.0,
            )
            raw_dispersion_h = goal_dispersion_alpha(
                player_profile_h,
                market_total_for_dispersion,
                lam_h,
                live_team=live_h,
                own_model_fdr=model_fdr_home_team,
                opponent_model_fdr=model_fdr_away_team,
            )
            raw_dispersion_a = goal_dispersion_alpha(
                player_profile_a,
                market_total_for_dispersion,
                lam_a,
                live_team=live_a,
                own_model_fdr=model_fdr_away_team,
                opponent_model_fdr=model_fdr_home_team,
            )

            totals_dispersion_factor = fixture_calibration.get(
                "totals_dispersion_multiplier",
                1.0,
            )
            dispersion_h = max(
                0.0,
                raw_dispersion_h * totals_dispersion_factor,
            )
            dispersion_a = max(
                0.0,
                raw_dispersion_a * totals_dispersion_factor,
            )

            analytic_matrix = score_probability_matrix(
                lam_h,
                lam_a,
                MAX_GOALS,
                dynamic_rho,
                dispersion_h,
                dispersion_a,
            )

            analytic_outcome = summarize_score_matrix(analytic_matrix)

            # ------------------------------------------------
            # TWO-MODEL FOOTBALL ENSEMBLE + MARKET 1X2 CALIBRATION
            # ------------------------------------------------
            analytic_model_probs = normalize_probs([
                sum(p for (hg, ag), p in analytic_matrix.items() if hg > ag),
                sum(p for (hg, ag), p in analytic_matrix.items() if hg == ag),
                sum(p for (hg, ag), p in analytic_matrix.items() if hg < ag),
            ])

            # Independent Monte Carlo: construct its OWN football-only scoring
            # rates. Dynamic FDR is the largest single input; current form, the
            # independent attack model, player quality, H2H and home advantage
            # provide the remaining evidence. No market input is used.
            mc_lam_h, mc_lam_a, mc_lambda_diag = build_independent_mc_lambdas(
                lam_h_independent,
                lam_a_independent,
                league_home_avg=league_home_avg,
                league_away_avg=league_away_avg,
                model_fdr_home_team=model_fdr_home_team,
                model_fdr_away_team=model_fdr_away_team,
                live_h=live_h,
                live_a=live_a,
                player_profile_h=player_profile_h,
                player_profile_a=player_profile_a,
                h2h_info=h2h_info,
                home_advantage_factor=effective_home_advantage,
            )
            sim_outcome, sim_matrix = simulate_independent_match(
                mc_lam_h,
                mc_lam_a,
                live_h=live_h,
                live_a=live_a,
                n_sims=N_SIMS,
            )
            sim_outcome.update(mc_lambda_diag)

            monte_carlo_probs = normalize_probs([
                safe_float(sim_outcome.get("sim_home_win_prob"), 0.0),
                safe_float(sim_outcome.get("sim_draw_prob"), 0.0),
                safe_float(sim_outcome.get("sim_away_win_prob"), 0.0),
            ])

            applied_analytic_weight = fixture_calibration.get(
                'analytic_weight',
                FOOTBALL_ANALYTIC_WEIGHT,
            )
            applied_monte_carlo_weight = fixture_calibration.get(
                'monte_carlo_weight',
                FOOTBALL_MONTE_CARLO_WEIGHT,
            )

            model_probs = normalize_probs([
                applied_analytic_weight * analytic_model_probs[0]
                + applied_monte_carlo_weight * monte_carlo_probs[0],
                applied_analytic_weight * analytic_model_probs[1]
                + applied_monte_carlo_weight * monte_carlo_probs[1],
                applied_analytic_weight * analytic_model_probs[2]
                + applied_monte_carlo_weight * monte_carlo_probs[2],
            ])

            # Current-results form is available from the same completed-match
            # stream used elsewhere in the fixture model. Use it to decide
            # whether bookmaker 1X2 should be allowed to pull the final result
            # distribution in its direction.
            result_form_direction, result_form_authority = current_result_form_direction(
                live_h,
                live_a,
            )

            market_form_alignment = "no_market"
            market_direction = 0.0

            if market is not None:
                market_probs = market_1x2_probability_dict(market)
                market_direction = (
                    safe_float(market_probs.get("home"), 0.0)
                    - safe_float(market_probs.get("away"), 0.0)
                )

                # Full market influence is allowed only when meaningful current
                # W/D/L form points the same way as the market. If the two
                # directly conflict, outcome probabilities become football-only.
                # If form is still weak/neutral, keep a reduced market anchor.
                informative_form = (
                    result_form_authority >= 0.40
                    and abs(result_form_direction) >= 0.08
                )
                directional_market = abs(market_direction) >= 0.03

                if informative_form and directional_market:
                    aligned = result_form_direction * market_direction > 0.0
                    if aligned:
                        market_form_alignment = "aligned_full_market"
                    else:
                        market_form_alignment = "conflict_market_removed"
                else:
                    market_form_alignment = "form_neutral_reduced_market"

                learned_market_gate_weights = (
                    fixture_calibration.get('market_gate_weights', {}) or {}
                )
                if market_form_alignment == "aligned_full_market":
                    outcome_market_weight = safe_float(
                        learned_market_gate_weights.get('aligned_full_market'),
                        SCORE_MARKET_WEIGHT,
                    )
                elif market_form_alignment == "conflict_market_removed":
                    outcome_market_weight = safe_float(
                        learned_market_gate_weights.get('conflict_market_removed'),
                        0.0,
                    )
                else:
                    outcome_market_weight = safe_float(
                        learned_market_gate_weights.get(
                            'form_neutral_reduced_market'
                        ),
                        min(SCORE_MARKET_WEIGHT, 0.20),
                    )

                outcome_model_weight = 1.0 - outcome_market_weight

                final_probs = normalize_probs([
                    outcome_market_weight * market_probs["home"]
                    + outcome_model_weight * model_probs[0],
                    outcome_market_weight * market_probs["draw"]
                    + outcome_model_weight * model_probs[1],
                    outcome_market_weight * market_probs["away"]
                    + outcome_model_weight * model_probs[2],
                ])
            else:
                outcome_market_weight = 0.0
                outcome_model_weight = 1.0
                final_probs = model_probs

            # ------------------------------------------------
            # GUARDED POPULATION-LEVEL 1X2 SELF-CALIBRATION
            # ------------------------------------------------
            # Preserve the pre-calibration distribution for audit. The learned
            # correction is generic, sample-shrunk and bounded; it does not
            # change analytical/MC/market architecture or fixture-specific rules.
            pre_outcome_calibration_probs = list(final_probs)
            final_probs = apply_fixture_outcome_calibration(
                final_probs,
                fixture_calibration,
            )

            # ------------------------------------------------
            # CALIBRATE SCORE MATRIX TO FINAL 1X2 + CLEAN SHEETS
            # ------------------------------------------------
            raw_home_cs = sum(
                p for (hg, ag), p in analytic_matrix.items()
                if ag == 0
            )
            raw_away_cs = sum(
                p for (hg, ag), p in analytic_matrix.items()
                if hg == 0
            )

            home_cs_target, home_cs_diag = evidence_aware_clean_sheet_target(
                raw_home_cs,
                market_opponent_lambda=safe_float(
                    market.get("market_lam_a", 0.0) if market else 0.0,
                    0.0,
                ),
                independent_opponent_lambda=lam_a_independent,
                market_weight=outcome_market_weight,
                defending_live=live_h,
                attacking_live=live_a,
            )

            away_cs_target, away_cs_diag = evidence_aware_clean_sheet_target(
                raw_away_cs,
                market_opponent_lambda=safe_float(
                    market.get("market_lam_h", 0.0) if market else 0.0,
                    0.0,
                ),
                independent_opponent_lambda=lam_h_independent,
                market_weight=outcome_market_weight,
                defending_live=live_a,
                attacking_live=live_h,
            )

            # ------------------------------------------------
            # GUARDED CLEAN-SHEET SELF-CALIBRATION
            # ------------------------------------------------
            # This is intentionally conservative because final CS probabilities
            # feed DEF/GKP player xP. It adjusts the existing evidence-aware
            # targets only after completed-fixture Brier validation.
            pre_self_cal_home_cs_target = home_cs_target
            pre_self_cal_away_cs_target = away_cs_target
            home_cs_target = clamp(
                home_cs_target
                * fixture_calibration.get('clean_sheet_home_factor', 1.0),
                0.01,
                0.95,
            )
            away_cs_target = clamp(
                away_cs_target
                * fixture_calibration.get('clean_sheet_away_factor', 1.0),
                0.01,
                0.95,
            )

            calibrated_matrix = calibrate_score_matrix_to_constraints(
                analytic_matrix,
                final_probs,
                home_cs_target,
                away_cs_target,
            )

            # Independent Monte Carlo was already generated above from its own
            # football-only stochastic model. It is intentionally NOT re-sampled
            # from this calibrated analytical matrix.

            # ------------------------------------------------
            # FORM-AWARE REPRESENTATIVE OUTCOME + SCORE
            # ------------------------------------------------
            # Market total/spread have already shaped xG and the final calibrated
            # distribution upstream. Do NOT re-apply them as a second centralising
            # penalty here.
            #
            # First decide whether the football evidence genuinely leans home,
            # draw or away. Dynamic FDR is the largest directional component,
            # supported by the independent model, final xG margin, live form and
            # sample-weighted H2H. Market remains upstream in xG and final 1X2
            # calibration, but does not get another dominant vote here.

            final_home, final_draw, final_away = final_probs
            model_home, model_draw, model_away = model_probs

            final_direction = final_home - final_away
            model_direction = model_home - model_away
            xg_direction = math.tanh((lam_h - lam_a) / 1.50)

            dynamic_strength_direction = math.tanh(
                (
                    safe_float(model_fdr_home_team, 3.0)
                    - safe_float(model_fdr_away_team, 3.0)
                )
                / 1.50
            )

            live_h_attack = safe_float(live_h.get("attack_factor", 1.0) if live_h else 1.0, 1.0)
            live_a_attack = safe_float(live_a.get("attack_factor", 1.0) if live_a else 1.0, 1.0)
            live_h_def = safe_float(live_h.get("defence_factor", 1.0) if live_h else 1.0, 1.0)
            live_a_def = safe_float(live_a.get("defence_factor", 1.0) if live_a else 1.0, 1.0)
            live_authority = 0.5 * (live_h_weight + live_a_weight)

            # defence_factor >1 means weaker defence, hence away-defence minus
            # home-defence is positive evidence for the home side.
            live_raw_direction = (
                (live_h_attack - live_a_attack)
                + (live_a_def - live_h_def)
            )
            live_direction = math.tanh(live_raw_direction) * live_authority

            # H2H contributes only when it exists and is sample-weighted.
            h2h_direction = 0.0
            h2h_direction_authority = 0.0
            if h2h_info is not None:
                h2h_matches_for_direction = int(h2h_info.get("matches", 0) or 0)
                h2h_goal_edge = (
                    safe_float(h2h_info.get("avg_home_goals"), 0.0)
                    - safe_float(h2h_info.get("avg_away_goals"), 0.0)
                )
                h2h_direction_authority = clamp(
                    h2h_matches_for_direction / 6.0,
                    0.0,
                    1.0,
                )
                h2h_direction = (
                    math.tanh(h2h_goal_edge / 1.50)
                    * h2h_direction_authority
                )

            # Current W/D/L form is a separate football signal from the
            # attack/defence-rate blend above. This matters when a team is
            # clearly struggling or outperforming its prior, while remaining
            # sample-gated so three early matches cannot dominate everything.
            # Representative outcome direction. Market is already present
            # upstream in xG/final 1X2, so this layer is football-led and gives
            # explicit current-results form enough authority to resolve cases
            # where priors/market and what has actually happened diverge.
            directional_conviction = (
                0.30 * dynamic_strength_direction
                + 0.22 * model_direction
                + 0.18 * xg_direction
                + 0.20 * result_form_direction
                + 0.05 * live_direction
                + 0.05 * h2h_direction
            )

            strongest_side_prob = max(final_home, final_away)
            side_leader = "home" if final_home >= final_away else "away"
            side_leader_prob = max(final_home, final_away)

            # A draw is "genuine" only when it is the leading outcome, or when
            # it is essentially level with the best side AND the independent
            # football signals carry little directional conviction.
            side_gap = abs(final_home - final_away)
            xg_gap = abs(lam_h - lam_a)

            razor_close_match = (
                side_gap <= REPRESENTATIVE_RAZOR_CLOSE_SIDE_GAP
                and xg_gap <= REPRESENTATIVE_RAZOR_CLOSE_XG_GAP
            )

            raw_analytic_outcome = scoreline_outcome(
                analytic_outcome.get("most_likely_score")
            )
            raw_mc_outcome = scoreline_outcome(
                sim_outcome.get("sim_top1_score")
            )
            raw_draw_support = (
                raw_analytic_outcome == "draw"
                or raw_mc_outcome == "draw"
            )

            form_conflicts_with_side_leader = (
                (side_leader == "home" and result_form_direction <= -0.25)
                or (side_leader == "away" and result_form_direction >= 0.25)
            )

            # A strong current-form disagreement can turn a weak market/prior
            # side lean into a draw when at least one independent score engine
            # also has a draw as its raw mode. This prevents the display layer
            # from manufacturing a confident-looking win against the live form.
            form_conflict_draw_guard = (
                form_conflicts_with_side_leader
                and raw_draw_support
                and abs(directional_conviction) < 0.05
                and side_leader_prob - final_draw <= 0.22
            )

            draw_is_genuine = (
                final_draw >= strongest_side_prob
                or (
                    side_leader_prob - final_draw <= REPRESENTATIVE_DRAW_COMPETITIVE_GAP
                    and abs(directional_conviction) < REPRESENTATIVE_CONVICTION_MIN
                )
                or (
                    razor_close_match
                    and abs(directional_conviction) < REPRESENTATIVE_CONVICTION_MIN
                )
                or form_conflict_draw_guard
            )

            # -----------------------------------------------------------------
            # SINGLE OUTCOME ARCHITECTURE
            # -----------------------------------------------------------------
            # The displayed score must normally represent the SAME outcome as
            # the final H/D/A distribution shown to the user. This removes the
            # previous situation where the secondary directional layer could
            # choose Away while final_probs still ranked Home first.
            #
            # The only allowed exception is an explicitly-labelled draw /
            # double-chance case where the fixture is genuinely balanced or
            # where strong current form conflicts with a weak side lean and the
            # raw score engines also support a draw.
            #
            # Exact-score selection still happens conditionally *after* this
            # outcome is fixed.
            if draw_is_genuine:
                representative_outcome = "draw"
                if form_conflict_draw_guard:
                    representative_reason = "current_form_conflict_double_chance"
                elif final_draw >= strongest_side_prob:
                    representative_reason = "draw_is_highest_final_probability"
                elif razor_close_match:
                    representative_reason = "razor_close_double_chance"
                else:
                    representative_reason = "competitive_draw_double_chance"
            else:
                # No second independent result picker: use the winning category
                # from the final calibrated H/D/A distribution.
                if final_home >= final_draw and final_home >= final_away:
                    representative_outcome = "home"
                elif final_away >= final_draw and final_away >= final_home:
                    representative_outcome = "away"
                else:
                    representative_outcome = "draw"
                representative_reason = "highest_final_hda_probability"

            outcome_candidates = [
                ((hg, ag), prob)
                for (hg, ag), prob in calibrated_matrix.items()
                if (
                    (representative_outcome == "home" and hg > ag)
                    or (representative_outcome == "draw" and hg == ag)
                    or (representative_outcome == "away" and hg < ag)
                )
            ]

            if not outcome_candidates:
                outcome_candidates = list(calibrated_matrix.items())

            outcome_mass = sum(prob for _, prob in outcome_candidates)
            outcome_mass = max(outcome_mass, 1e-12)

            conditional_home_goals = sum(
                score[0] * prob for score, prob in outcome_candidates
            ) / outcome_mass
            conditional_away_goals = sum(
                score[1] * prob for score, prob in outcome_candidates
            ) / outcome_mass

            # Score Distribution v3.4 representative score.
            #
            # The selected H/D/A outcome is already fixed above.
            #
            # Exact-score rule:
            #   1) If analytical + Monte Carlo agree on the top conditioned
            #      scoreline, use it directly.
            #   2) If they disagree, choose ONLY between those two top scores.
            #   3) Use closeness to the final calibrated xG pair as the tie-break
            #      context, with each engine's own score probability as support.
            #
            # This avoids BOTH prior failure modes:
            #   - no third/fourth headline score from a separate centrality layer;
            #   - no full-distribution averaging that systematically drifts toward
            #     conservative 1-0 / 0-1 scorelines.

            conditioned_analytic = summarize_conditioned_scores(
                calibrated_matrix,
                representative_outcome,
                "conditional_analytic",
            )
            conditioned_sim = summarize_conditioned_scores(
                sim_matrix,
                representative_outcome,
                "conditional_sim",
            )

            # Score Distribution v4.1 representative score.
            #
            # Exact-score probabilities remain the primary signal, but a single
            # headline score should also reflect the scoring environment teams
            # have actually produced. The performance profile is rebuilt every
            # run from completed prior-GW data only, so no team/GW is hardcoded.
            #
            # Inputs to the representative profile:
            #   - final model xG (lam_h / lam_a)
            #   - current-season GF/GA rates
            #   - current-season xG-for/xG-against process when available
            #
            # This does NOT change H/D/A, xG, CS or player xP. It only resolves
            # near-equal exact-score cells so high-event teams do not repeatedly
            # collapse to generic 1-1 / 0-1 displays.
            score_analytic_weight = clamp(
                safe_float(
                    fixture_calibration.get('analytic_weight'),
                    FOOTBALL_ANALYTIC_WEIGHT,
                ),
                0.0,
                1.0,
            )
            score_mc_weight = 1.0 - score_analytic_weight

            live_h_matches = int((live_h or {}).get('matches', 0) or 0)
            live_a_matches = int((live_a or {}).get('matches', 0) or 0)
            live_profile_available = (
                live_h_matches >= SCORE_PROFILE_MIN_MATCHES
                and live_a_matches >= SCORE_PROFILE_MIN_MATCHES
            )

            live_h_authority = clamp(
                safe_float((live_h or {}).get('weight', 0.0), 0.0), 0.0, 1.0
            )
            live_a_authority = clamp(
                safe_float((live_a or {}).get('weight', 0.0), 0.0), 0.0, 1.0
            )
            score_profile_authority = (
                0.5 * (live_h_authority + live_a_authority)
                if live_profile_available
                else 0.0
            )
            score_profile_share = (
                SCORE_PROFILE_MIN_SHARE
                + (SCORE_PROFILE_MAX_SHARE - SCORE_PROFILE_MIN_SHARE)
                * score_profile_authority
                if live_profile_available
                else 0.0
            )

            recent_goal_h = 0.5 * (
                safe_float((live_h or {}).get('gf_per_match', lam_h), lam_h)
                + safe_float((live_a or {}).get('ga_per_match', lam_h), lam_h)
            )
            recent_goal_a = 0.5 * (
                safe_float((live_a or {}).get('gf_per_match', lam_a), lam_a)
                + safe_float((live_h or {}).get('ga_per_match', lam_a), lam_a)
            )

            home_xg_for = (live_h or {}).get('xg_for_per_match')
            away_xg_against = (live_a or {}).get('xg_against_per_match')
            away_xg_for = (live_a or {}).get('xg_for_per_match')
            home_xg_against = (live_h or {}).get('xg_against_per_match')

            xg_profile_h = 0.5 * (
                safe_float(home_xg_for, recent_goal_h)
                + safe_float(away_xg_against, recent_goal_h)
            )
            xg_profile_a = 0.5 * (
                safe_float(away_xg_for, recent_goal_a)
                + safe_float(home_xg_against, recent_goal_a)
            )

            # xG process is less noisy than raw goals, while actual GF/GA keeps
            # the representative score grounded in realised team performance.
            performance_goal_h = 0.40 * recent_goal_h + 0.60 * xg_profile_h
            performance_goal_a = 0.40 * recent_goal_a + 0.60 * xg_profile_a

            representative_target_h = clamp(
                (1.0 - score_profile_share) * lam_h
                + score_profile_share * performance_goal_h,
                0.05,
                MAX_GOALS,
            )
            representative_target_a = clamp(
                (1.0 - score_profile_share) * lam_a
                + score_profile_share * performance_goal_a,
                0.05,
                MAX_GOALS,
            )
            representative_target_total = representative_target_h + representative_target_a
            representative_target_diff = representative_target_h - representative_target_a

            all_score_keys = set(calibrated_matrix.keys()) | set(sim_matrix.keys())
            scored_scorelines = []
            for score_tuple in all_score_keys:
                hg, ag = score_tuple
                analytic_prob = safe_float(calibrated_matrix.get(score_tuple), 0.0)
                sim_prob = safe_float(sim_matrix.get(score_tuple), 0.0)
                probability_support = (
                    score_analytic_weight * analytic_prob
                    + score_mc_weight * sim_prob
                )

                score_outcome = (
                    'home' if hg > ag else 'away' if hg < ag else 'draw'
                )

                # Score Distribution v4.2: outcome-first representative score.
                # The calibrated H/D/A layer chooses the outcome family first.
                # A draw can become the representative family only through the
                # explicit competitive-draw logic above. Once that family is
                # chosen, do not let a central 1-1 cell overrule a materially
                # stronger Home/Away forecast simply because its individual
                # exact-score probability is a little larger.
                if score_outcome != representative_outcome:
                    continue

                # Resolve close probability cells *within* the chosen outcome
                # family using the automatically updated team scoring profile.
                # This lets a strong/high-event side move from 0-1 to 1-2/0-2,
                # or from 1-0 to 2-0/2-1, as GF/GA and xG/xGA evidence evolves.
                team_goal_distance = (
                    abs(hg - representative_target_h)
                    + abs(ag - representative_target_a)
                )
                total_goal_distance = abs(
                    (hg + ag) - representative_target_total
                )
                goal_diff_distance = abs(
                    (hg - ag) - representative_target_diff
                )
                performance_distance = (
                    0.50 * team_goal_distance
                    + 0.35 * total_goal_distance
                    + 0.15 * goal_diff_distance
                )
                profile_multiplier = math.exp(
                    -SCORE_PROFILE_DISTANCE_WEIGHT * performance_distance
                )

                selection_support = probability_support * profile_multiplier
                scored_scorelines.append(
                    (
                        selection_support,
                        probability_support,
                        profile_multiplier,
                        -performance_distance,
                        score_tuple,
                        score_outcome,
                    )
                )

            scoreline_top_candidates = []
            if scored_scorelines:
                scored_scorelines.sort(reverse=True)
                (
                    selected_score_support,
                    selected_raw_score_support,
                    selected_profile_multiplier,
                    _neg_performance_distance,
                    selected_tuple,
                    selected_score_outcome,
                ) = scored_scorelines[0]
                selected_score_method = 'outcome_first_adaptive_team_performance_v42'
                for candidate in scored_scorelines[:SCORE_PROFILE_TOP_N_DIAGNOSTIC]:
                    (
                        candidate_support,
                        candidate_raw_prob,
                        candidate_profile_mult,
                        candidate_neg_distance,
                        candidate_tuple,
                        candidate_outcome,
                    ) = candidate
                    scoreline_top_candidates.append({
                        'score': f"{candidate_tuple[0]}-{candidate_tuple[1]}",
                        'selection_support': round(candidate_support, 6),
                        'raw_probability_support': round(candidate_raw_prob, 6),
                        'profile_multiplier': round(candidate_profile_mult, 4),
                        'performance_distance': round(-candidate_neg_distance, 4),
                        'outcome': candidate_outcome,
                    })
            else:
                # Defensive fallback only.
                selected_tuple = max(
                    calibrated_matrix.items(),
                    key=lambda item: item[1],
                )[0]
                selected_raw_score_support = safe_float(
                    calibrated_matrix.get(selected_tuple), 0.0
                )
                selected_score_support = selected_raw_score_support
                selected_profile_multiplier = 1.0
                selected_score_outcome = (
                    'home' if selected_tuple[0] > selected_tuple[1]
                    else 'away' if selected_tuple[0] < selected_tuple[1]
                    else 'draw'
                )
                selected_score_method = 'full_matrix_fallback'
                scoreline_top_candidates = [{
                    'score': f"{selected_tuple[0]}-{selected_tuple[1]}",
                    'selection_support': round(selected_score_support, 6),
                    'raw_probability_support': round(selected_raw_score_support, 6),
                    'profile_multiplier': 1.0,
                    'performance_distance': None,
                    'outcome': selected_score_outcome,
                }]

            selected_calibrated_probability = calibrated_matrix.get(
                selected_tuple,
                0.0,
            )

            # Causal scoreline-selector learning. The alternative can take over
            # only after beating archived pre-match predictions on later GWs.
            # It never changes xG, H/D/A probabilities, or FPL player points.
            try:
                with open('scoreline_selection_validation.json', 'r', encoding='utf-8') as _file:
                    _scoreline_gate = json.load(_file)
            except (OSError, ValueError):
                _scoreline_gate = {}
            if _scoreline_gate.get('active') and _scoreline_gate.get('mode') == 'conditional_poisson':
                _alternative = poisson_conditional(lam_h, lam_a, selected_score_outcome)
                if _alternative:
                    _alternative_tuple = tuple(int(v) for v in _alternative.split('-'))
                    if _alternative_tuple in calibrated_matrix:
                        selected_tuple = _alternative_tuple
                        selected_calibrated_probability = calibrated_matrix[selected_tuple]
                        selected_score_method = 'causally_validated_conditional_poisson'

            selected_score = f"{selected_tuple[0]}-{selected_tuple[1]}"

            # Diagnostic only: whether the two football engines independently
            # leaned toward the same H/D/A outcome before final calibration.
            # The new full-distribution score selector does not require this
            # consensus; it is retained only for backwards-compatible JSON
            # diagnostics consumed elsewhere in the dashboard.
            engine_score_consensus = bool(
                raw_analytic_outcome == raw_mc_outcome
            )

            # ------------------------------------------------
            # FINAL OUTCOME PROBABILITIES
            # ------------------------------------------------
            final_home_prob = final_probs[0] * 100.0
            final_draw_prob = final_probs[1] * 100.0
            final_away_prob = final_probs[2] * 100.0

            # Exact-score probability remains a separate diagnostic.
            # Do NOT use it to label overall fixture confidence: an exact score
            # can be only ~8-12% likely even when the match outcome itself is
            # strongly favoured.
            final_confidence = selected_calibrated_probability * 100.0

            consensus_outcome = {
                "most_likely_score": selected_score,
                "most_likely_prob": round(final_confidence, 2),
                "home_win_prob": round(final_home_prob, 2),
                "draw_prob": round(final_draw_prob, 2),
                "away_win_prob": round(final_away_prob, 2),
                "home_cs_prob": round(sum(p for (hg, ag), p in calibrated_matrix.items() if ag == 0) * 100.0, 2),
                "away_cs_prob": round(sum(p for (hg, ag), p in calibrated_matrix.items() if hg == 0) * 100.0, 2),
            }

            # ------------------------------------------------
            # FPL GOALS-CONCEDED EXPECTATION FROM FINAL SCORE DISTRIBUTION
            # ------------------------------------------------
            # For DEF/GKP scoring, FPL deducts 1 point for every 2 goals
            # conceded. Export the exact expected deduction from the SAME final
            # calibrated score matrix used for CS/H-D-A/score selection. This
            # lets generate_predictions.py consume the fixture distribution
            # directly rather than approximating 2+ concession risk from a
            # separate Poisson model.
            home_expected_gc_penalty = sum(
                prob * (ag // 2)
                for (hg, ag), prob in calibrated_matrix.items()
            )
            away_expected_gc_penalty = sum(
                prob * (hg // 2)
                for (hg, ag), prob in calibrated_matrix.items()
            )

            # ------------------------------------------------
            # RESULT CONFIDENCE LABEL
            # ------------------------------------------------
            # Confidence is now based on the selected H/D/A outcome probability
            # plus separation from the second-most-likely outcome.
            #
            # This fixes misleading cases such as an 11% exact-score probability
            # being labelled "High".
            if representative_outcome == "home":
                selected_outcome_prob = final_home_prob
            elif representative_outcome == "away":
                selected_outcome_prob = final_away_prob
            else:
                selected_outcome_prob = final_draw_prob

            ordered_outcome_probs = sorted(
                [final_home_prob, final_draw_prob, final_away_prob],
                reverse=True,
            )
            outcome_margin = (
                ordered_outcome_probs[0] - ordered_outcome_probs[1]
                if len(ordered_outcome_probs) >= 2
                else 0.0
            )

            # Explicit double-chance exceptions are, by definition, uncertain
            # single-outcome calls and should not be labelled High.
            if (
                representative_outcome == "draw"
                and not (
                    final_draw >= final_home
                    and final_draw >= final_away
                )
            ):
                confidence_label = "Low"
            elif selected_outcome_prob >= 70.0 and outcome_margin >= 30.0:
                confidence_label = "Very High"
            elif selected_outcome_prob >= 55.0 and outcome_margin >= 15.0:
                confidence_label = "High"
            elif selected_outcome_prob >= 40.0 and outcome_margin >= 8.0:
                confidence_label = "Medium"
            else:
                confidence_label = "Low"

            raw_outcome_confidence = selected_outcome_prob
            confidence_scale = fixture_calibration.get('confidence_scale', 1.0)
            calibrated_confidence_prob = clamp(
                (100.0 / 3.0)
                + confidence_scale
                * (selected_outcome_prob - (100.0 / 3.0)),
                0.0,
                100.0,
            )
            outcome_confidence = calibrated_confidence_prob

            # Re-label using calibrated confidence while preserving the original
            # outcome-margin requirement and explicit double-chance guard.
            if (
                representative_outcome == "draw"
                and not (
                    final_draw >= final_home
                    and final_draw >= final_away
                )
            ):
                confidence_label = "Low"
            elif outcome_confidence >= 70.0 and outcome_margin >= 30.0:
                confidence_label = "Very High"
            elif outcome_confidence >= 55.0 and outcome_margin >= 15.0:
                confidence_label = "High"
            elif outcome_confidence >= 40.0 and outcome_margin >= 8.0:
                confidence_label = "Medium"
            else:
                confidence_label = "Low"

            # ------------------------------------------------
            # FINAL OUTCOME
            # ------------------------------------------------

            consensus_outcome = {

                "most_likely_score":
                    selected_score,

                "most_likely_prob":
                    round(
                        final_confidence,
                        2,
                    ),

                "home_win_prob":
                    round(
                        final_home_prob,
                        2,
                    ),

                "draw_prob":
                    round(
                        final_draw_prob,
                        2,
                    ),

                "away_win_prob":
                    round(
                        final_away_prob,
                        2,
                    ),

                "home_cs_prob":
                    round(
                        sum(
                            p
                            for (hg, ag), p
                            in calibrated_matrix.items()
                            if ag == 0
                        )
                        * 100.0,
                        2,
                    ),

                "away_cs_prob":
                    round(
                        sum(
                            p
                            for (hg, ag), p
                            in calibrated_matrix.items()
                            if hg == 0
                        )
                        * 100.0,
                        2,
                    ),
            }

            # ------------------------------------------------
            # QUALITATIVE CALIBRATION
            # ------------------------------------------------

            # No fixture-specific score override is used in the universal model.
            # gameweek_overrides.json is loaded for backwards compatibility, but
            # the statistical ensemble remains responsible for the final score.
            key_factor = (
                f"Ensemble: {h_raw} {lam_h:.2f} xG vs {a_raw} {lam_a:.2f} xG; "
                f"market/model 1X2 calibration applied."
            )

            # ------------------------------------------------
            # MARKET METADATA FOR JSON
            # ------------------------------------------------

            market_probs_for_json = (
                market_1x2_probability_dict(
                    market
                    if market is not None
                    else {}
                )
            )

            # ------------------------------------------------
            # H2H JSON
            # ------------------------------------------------

            h2h_matches = (
                h2h_info[
                    "matches"
                ]
                if h2h_info is not None
                else 0
            )

            # ------------------------------------------------
            # FINAL RECORD
            # ------------------------------------------------

            predictions.append(

                {
                    "event":
                        target_gw,

                    "home_team":
                        h_raw,

                    "home_short":
                        h_raw[:3].upper(),

                    "away_team":
                        a_raw,

                    "away_short":
                        a_raw[:3].upper(),

                    # -------------------------------
                    # FINAL XG
                    # -------------------------------

                    "predicted_home_xg":
                        round(
                            lam_h,
                            3,
                        ),

                    "predicted_away_xg":
                        round(
                            lam_a,
                            3,
                        ),

                    "raw_predicted_home_xg":
                        round(
                            raw_lam_h,
                            3,
                        ),

                    "raw_predicted_away_xg":
                        round(
                            raw_lam_a,
                            3,
                        ),

                    "fixture_calibration_home_factor":
                        round(
                            fixture_calibration_home_factor,
                            4,
                        ),

                    "fixture_calibration_away_factor":
                        round(
                            fixture_calibration_away_factor,
                            4,
                        ),

                    "fixture_calibration_version":
                        fixture_calibration.get('version', 'neutral'),

                    "fixture_calibration_sample_count":
                        fixture_calibration.get('sample_count', 0),

                    "dixon_coles_rho": round(dynamic_rho, 4),
                    "dixon_coles_base_rho": round(adaptive_rho_base, 4),
                    "dixon_coles_raw_fitted_rho": round(
                        adaptive_rho_diag.get('raw_fitted_rho', DIXON_COLES_RHO_PRIOR), 4
                    ),
                    "dixon_coles_sample_count": int(
                        adaptive_rho_diag.get('sample_count', 0)
                    ),
                    "dixon_coles_sample_weight": round(
                        adaptive_rho_diag.get('sample_weight', 0.0), 4
                    ),
                    "dixon_coles_version": adaptive_rho_diag.get(
                        'version', 'adaptive_dixon_coles_rho_v1'
                    ),

                    # -------------------------------
                    # FINAL SCORE
                    # -------------------------------

                    "final_predicted_score":
                        selected_score,

                    "final_confidence":
                        round(
                            final_confidence,
                            2,
                        ),

                    "confidence_label":
                        confidence_label,

                    "raw_outcome_confidence":
                        round(raw_outcome_confidence, 2),

                    "confidence_calibration_scale":
                        round(confidence_scale, 4),

                    "outcome_confidence":
                        round(outcome_confidence, 2),

                    "outcome_confidence_margin":
                        round(outcome_margin, 2),

                    "confidence_basis":
                        "selected_hda_probability_plus_runner_up_margin",

                    # -------------------------------
                    # FINAL OUTCOME PROBS
                    # -------------------------------

                    "home_win_prob":
                        round(
                            final_home_prob,
                            2,
                        ),

                    "draw_prob":
                        round(
                            final_draw_prob,
                            2,
                        ),

                    "away_win_prob":
                        round(
                            final_away_prob,
                            2,
                        ),

                    # Pre-self-calibration 1X2 distribution, retained so future
                    # calibration can measure whether the learned layer helped.
                    "pre_outcome_calibration_home_win_prob": round(
                        pre_outcome_calibration_probs[0] * 100.0, 2
                    ),
                    "pre_outcome_calibration_draw_prob": round(
                        pre_outcome_calibration_probs[1] * 100.0, 2
                    ),
                    "pre_outcome_calibration_away_win_prob": round(
                        pre_outcome_calibration_probs[2] * 100.0, 2
                    ),
                    "outcome_calibration_active": bool(
                        fixture_calibration.get('outcome_active', False)
                    ),
                    "outcome_calibration_version": fixture_calibration.get(
                        'outcome_version', 'neutral'
                    ),
                    "outcome_calibration_sample_count": fixture_calibration.get(
                        'outcome_sample_count', 0
                    ),
                    "outcome_calibration_home_factor": round(
                        safe_float(
                            fixture_calibration.get('outcome_factors', {}).get('H'),
                            1.0,
                        ),
                        4,
                    ),
                    "outcome_calibration_draw_factor": round(
                        safe_float(
                            fixture_calibration.get('outcome_factors', {}).get('D'),
                            1.0,
                        ),
                        4,
                    ),
                    "outcome_calibration_away_factor": round(
                        safe_float(
                            fixture_calibration.get('outcome_factors', {}).get('A'),
                            1.0,
                        ),
                        4,
                    ),

                    # Source 1X2 probabilities are archived for future automatic
                    # ensemble-weight calibration. They are diagnostics only for
                    # now; the current 55/45 architecture is not changed here.
                    "analytic_home_win_prob": round(analytic_model_probs[0] * 100.0, 2),
                    "analytic_draw_prob": round(analytic_model_probs[1] * 100.0, 2),
                    "analytic_away_win_prob": round(analytic_model_probs[2] * 100.0, 2),
                    "monte_carlo_home_win_prob": round(monte_carlo_probs[0] * 100.0, 2),
                    "monte_carlo_draw_prob": round(monte_carlo_probs[1] * 100.0, 2),
                    "monte_carlo_away_win_prob": round(monte_carlo_probs[2] * 100.0, 2),
                    "football_model_home_win_prob": round(model_probs[0] * 100.0, 2),
                    "football_model_draw_prob": round(model_probs[1] * 100.0, 2),
                    "football_model_away_win_prob": round(model_probs[2] * 100.0, 2),
                    "football_analytic_weight_applied": round(applied_analytic_weight, 4),
                    "football_monte_carlo_weight_applied": round(applied_monte_carlo_weight, 4),
                    "source_weight_calibration_active": bool(
                        fixture_calibration.get('source_weight_active', False)
                    ),
                    "source_weight_calibration_version": fixture_calibration.get(
                        'source_weight_version', 'neutral'
                    ),
                    "source_weight_calibration_sample_count": fixture_calibration.get(
                        'source_weight_sample_count', 0
                    ),

                    "home_cs_prob":
                        round(
                            consensus_outcome["home_cs_prob"],
                            2,
                        ),

                    "away_cs_prob":
                        round(
                            consensus_outcome["away_cs_prob"],
                            2,
                        ),

                    # Expected FPL goals-conceded deductions for a defender/GK
                    # on each side, taken from the final calibrated score grid.
                    "home_expected_gc_penalty":
                        round(home_expected_gc_penalty, 4),

                    "away_expected_gc_penalty":
                        round(away_expected_gc_penalty, 4),

                    # -------------------------------
                    # SCORE METADATA
                    # -------------------------------

                    "most_likely_score":
                        selected_score,

                    "most_likely_prob":
                        round(
                            final_confidence,
                            2,
                        ),

                    "score_selection_reason":
                        (
                            "The calibrated H/D/A layer chooses the representative outcome family first. "
                            "A draw can override only when the fixture is genuinely competitive under the "
                            "bounded draw rule. The exact score is then selected inside that outcome family "
                            "using analytical + Monte Carlo probability support and an automatically refreshed "
                            "team-performance profile built from prior-GW GF/GA and xG process."
                        ),

                    # -------------------------------
                    # SOURCE XG
                    # -------------------------------

                    "source_lam_h":
                        round(
                            lam_h,
                            3,
                        ),

                    "source_lam_a":
                        round(
                            lam_a,
                            3,
                        ),

                    "independent_lam_h":
                        round(
                            lam_h_independent,
                            3,
                        ),

                    "independent_lam_a":
                        round(
                            lam_a_independent,
                            3,
                        ),

                    # -------------------------------
                    # EVIDENCE-AWARE MARKET / MODEL BLEND
                    # -------------------------------
                    "adaptive_market_weight":
                        round(
                            safe_float(
                                market_blend_diag.get("market_weight"),
                                0.0,
                            ),
                            4,
                        ),

                    "adaptive_model_weight":
                        round(
                            safe_float(
                                market_blend_diag.get("model_weight"),
                                1.0,
                            ),
                            4,
                        ),

                    "outcome_market_weight":
                        round(
                            outcome_market_weight,
                            4,
                        ),

                    "outcome_model_weight":
                        round(
                            outcome_model_weight,
                            4,
                        ),

                    "market_model_disagreement":
                        bool(
                            market_blend_diag.get(
                                "market_model_disagreement",
                                False,
                            )
                        ),

                    "internal_signal_consistency":
                        round(
                            safe_float(
                                market_blend_diag.get(
                                    "internal_signal_consistency"
                                ),
                                0.0,
                            ),
                            4,
                        ),

                    "internal_direction":
                        round(
                            safe_float(
                                market_blend_diag.get("internal_direction"),
                                0.0,
                            ),
                            4,
                        ),

                    "market_direction":
                        round(
                            safe_float(
                                market_blend_diag.get("market_direction"),
                                0.0,
                            ),
                            4,
                        ),

                    "independent_direction":
                        round(
                            safe_float(
                                market_blend_diag.get("independent_direction"),
                                0.0,
                            ),
                            4,
                        ),

                    "live_direction":
                        round(
                            safe_float(
                                market_blend_diag.get("live_direction"),
                                0.0,
                            ),
                            4,
                        ),

                    "dynamic_momentum_direction":
                        round(
                            safe_float(
                                market_blend_diag.get(
                                    "dynamic_momentum_direction"
                                ),
                                0.0,
                            ),
                            4,
                        ),

                    "market_model_share_gap":
                        round(
                            safe_float(
                                market_blend_diag.get("share_gap"),
                                0.0,
                            ),
                            4,
                        ),

                    "adaptive_weight_reason":
                        market_blend_diag.get(
                            "weight_reason",
                            "unknown",
                        ),

                    # -------------------------------
                    # FDR / DYNAMIC TEAM STRENGTH
                    # -------------------------------
                    # These are fixture difficulties for the named side.
                    # home_* difficulty is created by the away team's strength;
                    # away_* difficulty is created by the home team's strength.
                    "home_official_fdr": round(official_fdr_home, 3),
                    "away_official_fdr": round(official_fdr_away, 3),
                    # Backward-compatible legacy keys:
                    "home_model_fdr": round(model_fdr_away_team, 3),
                    "away_model_fdr": round(model_fdr_home_team, 3),
                    "home_effective_fdr": round(fdr_home, 3),
                    "away_effective_fdr": round(fdr_away, 3),

                    # Clear audit aliases: these values are the fixture
                    # difficulty FACED by the named side (driven by opponent
                    # strength), not that side's own team-strength rating.
                    "home_fixture_difficulty_model": round(model_fdr_away_team, 3),
                    "away_fixture_difficulty_model": round(model_fdr_home_team, 3),
                    "home_fixture_difficulty_effective": round(fdr_home, 3),
                    "away_fixture_difficulty_effective": round(fdr_away, 3),
                    "home_dynamic_fdr_weight": round(dynamic_weight_away_team, 4),
                    "away_dynamic_fdr_weight": round(dynamic_weight_home_team, 4),
                    "home_dynamic_fdr_matches": int(dynamic_matches_away_team),
                    "away_dynamic_fdr_matches": int(dynamic_matches_home_team),

                    # -------------------------------
                    # LIVE 26/27 TEAM FORM DIAGNOSTICS
                    # -------------------------------
                    "live_team_form_matches_used":
                        live_team_meta.get('completed_matches_used', 0),

                    "live_home_matches":
                        int(live_h.get('matches', 0)) if live_h else 0,

                    "live_away_matches":
                        int(live_a.get('matches', 0)) if live_a else 0,

                    "live_home_weight":
                        round(live_h_weight, 4),

                    "live_away_weight":
                        round(live_a_weight, 4),

                    "live_home_attack_factor":
                        round(safe_float(live_h.get('attack_factor', 1.0) if live_h else 1.0), 4),

                    "live_away_attack_factor":
                        round(safe_float(live_a.get('attack_factor', 1.0) if live_a else 1.0), 4),

                    "live_home_defence_factor":
                        round(safe_float(live_h.get('defence_factor', 1.0) if live_h else 1.0), 4),

                    "live_away_defence_factor":
                        round(safe_float(live_a.get('defence_factor', 1.0) if live_a else 1.0), 4),

                    "live_xg_process_team_matches_used":
                        live_xg_meta.get('team_matches_used', 0),

                    "live_xg_process_share":
                        LIVE_XG_PROCESS_SHARE,

                    "live_xg_latent_share":
                        LIVE_XG_LATENT_SHARE,
                    "learned_home_advantage_factor":
                        round(effective_home_advantage, 4),
                    "learned_home_advantage_sample_weight":
                        round(safe_float(home_adv_diag.get("sample_weight"), 0.0), 4),
                    "home_lineup_attack_modifier":
                        round(lineup_attack_h, 4),
                    "away_lineup_attack_modifier":
                        round(lineup_attack_a, 4),
                    "home_lineup_defence_conceding_modifier":
                        round(lineup_defence_h, 4),
                    "away_lineup_defence_conceding_modifier":
                        round(lineup_defence_a, 4),

                    "live_home_xg_raw_attack_factor":
                        round(safe_float(live_h.get('xg_raw_attack_factor', 1.0) if live_h and live_h.get('xg_raw_attack_factor') is not None else 1.0), 4),

                    "live_away_xg_raw_attack_factor":
                        round(safe_float(live_a.get('xg_raw_attack_factor', 1.0) if live_a and live_a.get('xg_raw_attack_factor') is not None else 1.0), 4),

                    "live_home_xg_latent_attack_factor":
                        round(safe_float(live_h.get('xg_latent_attack_factor', 1.0) if live_h and live_h.get('xg_latent_attack_factor') is not None else 1.0), 4),

                    "live_away_xg_latent_attack_factor":
                        round(safe_float(live_a.get('xg_latent_attack_factor', 1.0) if live_a and live_a.get('xg_latent_attack_factor') is not None else 1.0), 4),

                    "live_home_xg_raw_defence_factor":
                        round(safe_float(live_h.get('xg_raw_defence_factor', 1.0) if live_h and live_h.get('xg_raw_defence_factor') is not None else 1.0), 4),

                    "live_away_xg_raw_defence_factor":
                        round(safe_float(live_a.get('xg_raw_defence_factor', 1.0) if live_a and live_a.get('xg_raw_defence_factor') is not None else 1.0), 4),

                    "live_home_xg_latent_defence_factor":
                        round(safe_float(live_h.get('xg_latent_defence_factor', 1.0) if live_h and live_h.get('xg_latent_defence_factor') is not None else 1.0), 4),

                    "live_away_xg_latent_defence_factor":
                        round(safe_float(live_a.get('xg_latent_defence_factor', 1.0) if live_a and live_a.get('xg_latent_defence_factor') is not None else 1.0), 4),

                    "live_home_goal_attack_factor":
                        round(safe_float(live_h.get('goal_attack_factor', 1.0) if live_h else 1.0), 4),

                    "live_away_goal_attack_factor":
                        round(safe_float(live_a.get('goal_attack_factor', 1.0) if live_a else 1.0), 4),

                    "live_home_xg_attack_factor":
                        round(safe_float(live_h.get('xg_attack_factor', 1.0) if live_h and live_h.get('xg_attack_factor') is not None else 1.0), 4),

                    "live_away_xg_attack_factor":
                        round(safe_float(live_a.get('xg_attack_factor', 1.0) if live_a and live_a.get('xg_attack_factor') is not None else 1.0), 4),

                    "live_home_goal_defence_factor":
                        round(safe_float(live_h.get('goal_defence_factor', 1.0) if live_h else 1.0), 4),

                    "live_away_goal_defence_factor":
                        round(safe_float(live_a.get('goal_defence_factor', 1.0) if live_a else 1.0), 4),

                    "live_home_xg_defence_factor":
                        round(safe_float(live_h.get('xg_defence_factor', 1.0) if live_h and live_h.get('xg_defence_factor') is not None else 1.0), 4),

                    "live_away_xg_defence_factor":
                        round(safe_float(live_a.get('xg_defence_factor', 1.0) if live_a and live_a.get('xg_defence_factor') is not None else 1.0), 4),

                    "live_home_xg_for_per_match":
                        round(safe_float(live_h.get('xg_for_per_match', 0.0) if live_h and live_h.get('xg_for_per_match') is not None else 0.0), 3),

                    "live_home_xg_against_per_match":
                        round(safe_float(live_h.get('xg_against_per_match', 0.0) if live_h and live_h.get('xg_against_per_match') is not None else 0.0), 3),

                    "live_away_xg_for_per_match":
                        round(safe_float(live_a.get('xg_for_per_match', 0.0) if live_a and live_a.get('xg_for_per_match') is not None else 0.0), 3),

                    "live_away_xg_against_per_match":
                        round(safe_float(live_a.get('xg_against_per_match', 0.0) if live_a and live_a.get('xg_against_per_match') is not None else 0.0), 3),

                    "effective_home_conceding_factor":
                        round(effective_home_defense, 4),

                    "effective_away_conceding_factor":
                        round(effective_away_defense, 4),

                    "live_home_gf_per_match":
                        round(safe_float(live_h.get('gf_per_match', 0.0) if live_h else 0.0), 3),

                    "live_home_ga_per_match":
                        round(safe_float(live_h.get('ga_per_match', 0.0) if live_h else 0.0), 3),

                    "live_away_gf_per_match":
                        round(safe_float(live_a.get('gf_per_match', 0.0) if live_a else 0.0), 3),

                    "live_away_ga_per_match":
                        round(safe_float(live_a.get('ga_per_match', 0.0) if live_a else 0.0), 3),

                    "live_home_clean_sheet_rate":
                        round(safe_float(live_h.get('clean_sheet_rate', 0.0) if live_h else 0.0), 4),

                    "live_away_clean_sheet_rate":
                        round(safe_float(live_a.get('clean_sheet_rate', 0.0) if live_a else 0.0), 4),

                    "live_home_failed_to_score_rate":
                        round(safe_float(live_h.get('failed_to_score_rate', 0.0) if live_h else 0.0), 4),

                    "live_away_failed_to_score_rate":
                        round(safe_float(live_a.get('failed_to_score_rate', 0.0) if live_a else 0.0), 4),

                    "live_home_points_per_game":
                        round(safe_float(live_h.get('points_per_game', 0.0) if live_h else 0.0), 3),

                    "live_away_points_per_game":
                        round(safe_float(live_a.get('points_per_game', 0.0) if live_a else 0.0), 3),

                    "current_result_form_direction":
                        round(result_form_direction, 4),

                    "current_result_form_authority":
                        round(result_form_authority, 4),

                    "market_result_direction":
                        round(market_direction, 4),

                    "market_form_alignment":
                        market_form_alignment,

                    "effective_market_weight":
                        round(outcome_market_weight, 4),

                    "effective_model_weight":
                        round(outcome_model_weight, 4),

                    "form_conflict_draw_guard":
                        bool(form_conflict_draw_guard),

                    "raw_analytic_outcome": raw_analytic_outcome,
                    "raw_mc_outcome": raw_mc_outcome,
                    # Conditioned score consensus refers specifically to
                    # whether the two engines have the same top exact score
                    # inside the already-selected representative H/D/A family.
                    # Keep raw H/D/A engine agreement as a separate diagnostic.
                    "conditioned_engine_score_consensus": bool(
                        conditioned_analytic.get("conditional_analytic_top1_score")
                        == conditioned_sim.get("conditional_sim_top1_score")
                    ),
                    "raw_engine_outcome_consensus": bool(
                        raw_analytic_outcome == raw_mc_outcome
                    ),
                    "conditioned_score_selection_method":
                        selected_score_method,
                    "selected_score_engine_support":
                        round(selected_score_support, 6),
                    "conditioned_score_clear_support_gap_threshold": 0.10,

                    # -------------------------------
                    # PLAYER ATTACK / SCORE-DISTRIBUTION DIAGNOSTICS
                    # -------------------------------
                    "home_player_attack_profile": round(profile_quality_h, 4),
                    "away_player_attack_profile": round(profile_quality_a, 4),
                    "home_player_attack_modifier": round(profile_mod_h, 4),
                    "away_player_attack_modifier": round(profile_mod_a, 4),
                    "raw_home_goal_dispersion_alpha": round(raw_dispersion_h, 4),
                    "raw_away_goal_dispersion_alpha": round(raw_dispersion_a, 4),
                    "totals_dispersion_calibration_factor":
                        round(totals_dispersion_factor, 4),
                    "home_goal_dispersion_alpha": round(dispersion_h, 4),
                    "away_goal_dispersion_alpha": round(dispersion_a, 4),
                    "pre_self_cal_home_cs_target":
                        round(pre_self_cal_home_cs_target * 100.0, 2),
                    "pre_self_cal_away_cs_target":
                        round(pre_self_cal_away_cs_target * 100.0, 2),
                    "clean_sheet_home_calibration_factor":
                        round(fixture_calibration.get('clean_sheet_home_factor', 1.0), 4),
                    "clean_sheet_away_calibration_factor":
                        round(fixture_calibration.get('clean_sheet_away_factor', 1.0), 4),
                    "over_2_5_prob": round(
                        sum(
                            prob for (mh, ma), prob in calibrated_matrix.items()
                            if (mh + ma) >= 3
                        ) * 100.0,
                        2,
                    ),
                    "over_3_5_prob": round(
                        sum(
                            prob for (mh, ma), prob in calibrated_matrix.items()
                            if (mh + ma) >= 4
                        ) * 100.0,
                        2,
                    ),
                    "home_live_goal_variance": round(
                        safe_float(
                            live_h.get("gf_variance", 0.0)
                            if live_h else 0.0,
                            0.0,
                        ),
                        4,
                    ),
                    "away_live_goal_variance": round(
                        safe_float(
                            live_a.get("gf_variance", 0.0)
                            if live_a else 0.0,
                            0.0,
                        ),
                        4,
                    ),
                    "home_cs_raw_grid": round(raw_home_cs * 100.0, 2),
                    "away_cs_raw_grid": round(raw_away_cs * 100.0, 2),
                    "home_cs_target": round(home_cs_target * 100.0, 2),
                    "away_cs_target": round(away_cs_target * 100.0, 2),
                    "home_cs_live_authority": round(
                        safe_float(home_cs_diag.get("live_authority"), 0.0),
                        4,
                    ),
                    "away_cs_live_authority": round(
                        safe_float(away_cs_diag.get("live_authority"), 0.0),
                        4,
                    ),
                    "score_distribution_family":
                        "team_volatility_negative_binomial_dixon_coles_cs_calibrated_v32",
                    "representative_outcome": representative_outcome,
                    "representative_reason": representative_reason,
                    "representative_matches_final_hda_leader": bool(
                        representative_outcome
                        == (
                            "home"
                            if final_home >= final_draw and final_home >= final_away
                            else "away"
                            if final_away >= final_draw and final_away >= final_home
                            else "draw"
                        )
                    ),
                    "representative_is_explicit_double_chance_exception": bool(
                        representative_outcome == "draw"
                        and not (
                            final_draw >= final_home
                            and final_draw >= final_away
                        )
                    ),
                    "directional_conviction": round(directional_conviction, 4),
                    "direction_dynamic_fdr": round(dynamic_strength_direction, 4),
                    "direction_independent_model": round(model_direction, 4),
                    "direction_final_xg": round(xg_direction, 4),
                    "direction_live_form": round(live_direction, 4),
                    "direction_h2h": round(h2h_direction, 4),
                    "direction_h2h_authority": round(h2h_direction_authority, 4),
                    "representative_side_gap": round(side_gap, 4),
                    "representative_xg_gap": round(xg_gap, 4),
                    "representative_razor_close": bool(razor_close_match),
                    "conditional_home_goals": round(conditional_home_goals, 3),
                    "conditional_away_goals": round(conditional_away_goals, 3),
                    "representative_target_home_goals": round(representative_target_h, 3),
                    "representative_target_away_goals": round(representative_target_a, 3),
                    "representative_target_total_goals": round(representative_target_total, 3),
                    "representative_profile_share": round(score_profile_share, 4),
                    "representative_profile_authority": round(score_profile_authority, 4),
                    "representative_selected_profile_multiplier": round(selected_profile_multiplier, 4),
                    "representative_score_method": selected_score_method,
                    "representative_score_top_candidates": scoreline_top_candidates,

                    # -------------------------------
                    # MARKET DATA
                    # -------------------------------

                    "market_lam_h":
                        round(
                            safe_float(
                                market.get(
                                    "market_lam_h"
                                )
                                if market
                                else 0,
                                0.0,
                            ),
                            3,
                        ),

                    "market_lam_a":
                        round(
                            safe_float(
                                market.get(
                                    "market_lam_a"
                                )
                                if market
                                else 0,
                                0.0,
                            ),
                            3,
                        ),

                    "market_total_xg":
                        round(
                            safe_float(
                                market.get(
                                    "market_total_xg"
                                )
                                if market
                                else 0,
                                0.0,
                            ),
                            3,
                        ),

                    "market_total_line":
                        (
                            market.get("market_total_line")
                            if market
                            else None
                        ),

                    "market_total_method":
                        (
                            market.get("market_total_method", "")
                            if market
                            else ""
                        ),

                    "market_lambda_method":
                        (
                            market.get("market_lambda_method", "")
                            if market
                            else ""
                        ),

                    "market_home_win_prob":
                        round(
                            market_probs_for_json[
                                "home"
                            ]
                            * 100.0,
                            2,
                        ),

                    "market_draw_prob":
                        round(
                            market_probs_for_json[
                                "draw"
                            ]
                            * 100.0,
                            2,
                        ),

                    "market_away_win_prob":
                        round(
                            market_probs_for_json[
                                "away"
                            ]
                            * 100.0,
                            2,
                        ),

                    # -------------------------------
                    # MARKET DETAILS
                    # -------------------------------

                    "market_bookmaker":
                        (
                            market.get(
                                "bookmaker_used",
                                "",
                            )
                            if market
                            else ""
                        ),

                    "market_last_update":
                        (
                            market.get(
                                "last_update",
                                "",
                            )
                            if market
                            else ""
                        ),

                    "market_totals":
                        (
                            market.get(
                                "totals_lines",
                                [],
                            )
                            if market
                            else []
                        ),

                    "market_spreads":
                        (
                            market.get(
                                "spreads_lines",
                                [],
                            )
                            if market
                            else []
                        ),

                    "market_raw_h2h_odds":
                        (
                            market.get(
                                "raw_h2h_odds",
                                {},
                            )
                            if market
                            else {}
                        ),

                    # -------------------------------
                    # H2H
                    # -------------------------------

                    "h2h_matches":
                        h2h_matches,

                    # -------------------------------
                    # MODEL EXPLANATION
                    # -------------------------------

                    "key_factor":
                        key_factor,

                    # -------------------------------
                    # ANALYTIC DATA
                    # -------------------------------

                    **{
                        f"analytic_{key}":
                            value
                        for key, value
                        in analytic_outcome.items()
                    },

                    # -------------------------------
                    # SIMULATION DATA
                    # -------------------------------

                    **sim_outcome,

                    # -------------------------------
                    # OUTCOME-CONDITIONED SCORE DIAGNOSTICS
                    # -------------------------------
                    **conditioned_analytic,
                    **conditioned_sim,
                }
            )

        # ====================================================
        # DATAFRAME
        # ====================================================

        df_output = pd.DataFrame(
            predictions
        )

        # ----------------------------------------------------
        # ARCHIVE CANONICAL PRE-DEADLINE PREDICTIONS
        # ----------------------------------------------------

        archived_count = archive_fixture_predictions(df_output)
        if archived_count:
            print(
                f"Archived {archived_count} new canonical fixture predictions "
                f"to {FIXTURE_HISTORY_FILE}"
            )

        # ----------------------------------------------------
        # SAVE LIVE JSON
        # ----------------------------------------------------

        df_output.to_json(
            OUTPUT_FILE,
            orient="records",
            indent=2,
        )

        # ----------------------------------------------------
        # TERMINAL OUTPUT
        # ----------------------------------------------------

        print(
            "=" * 70
        )

        print(
            f"Successfully generated "
            f"{len(df_output)} predictions."
        )

        print(
            f"Gameweek: {target_gw}"
        )

        print(
            f"Saved: {OUTPUT_FILE}"
        )

        print(
            "=" * 70
        )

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

                "outcome_confidence",

                "confidence_label",
            ]

            terminal_df = (
                df_output[
                    display_columns
                ].copy()
            )

            terminal_df = terminal_df.rename(
                columns={
                    "final_confidence": "exact_score_prob",
                    "outcome_confidence": "outcome_confidence",
                }
            )

            print(
                terminal_df.to_string(
                    index=False
                )
            )

        return df_output

    except Exception as e:

        print(
            f"Error processing predictions: {e}"
        )

        return pd.DataFrame()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    predict_team_match_outcomes()