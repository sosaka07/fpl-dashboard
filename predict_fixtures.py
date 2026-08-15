import os
import json
import re
import math
import requests
import numpy as np
import pandas as pd

from scipy.stats import poisson


# ============================================================
# PREMIER LEAGUE EXACT SCORE PREDICTOR
# ============================================================
#
# MODEL PHILOSOPHY
#
# 1. Professional market data is the PRIMARY fixture signal.
# 2. Market 1X2 probabilities determine the directional bias.
# 3. Market fixture xG determines the primary goal expectation.
# 4. Market totals determine the expected goal environment.
# 5. Asian handicap/spread determines expected goal difference.
# 6. Team form / player xG / FDR / H2H refine the market baseline.
# 7. The exact-score selector is MARKET-AWARE.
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

# Market fixture xG is the primary numerical baseline.
MARKET_FIXTURE_WEIGHT = 0.70

# Independent model contribution.
INDEPENDENT_XG_WEIGHT = 0.30

# Player xG contribution inside independent model.
PLAYER_XG_BLEND_WEIGHT = 0.40

# Market-derived team form contribution.
MARKET_FORM_BLEND_WEIGHT = 0.35

# H2H is deliberately small.
H2H_WEIGHT = 0.10

# FDR effect.
FDR_STRENGTH = 0.20

# Home advantage belongs mainly to the independent model.
# Market xG already contains the market's view of home advantage.
HOME_ADVANTAGE = 1.10


# ------------------------------------------------------------
# EXACT SCORE MARKET WEIGHTS
# ------------------------------------------------------------

# Market outcome probabilities are the strongest directional
# evidence when selecting the representative exact score.
EXACT_SCORE_MARKET_WEIGHT = 0.65

# Poisson score probability remains important.
EXACT_SCORE_POISSON_WEIGHT = 0.35

# If the market favorite beats the draw probability by this
# amount, we treat the fixture as directionally favored.
CLEAR_FAVORITE_GAP = 0.07

# If the favorite has this much probability edge over the
# second-best outcome, the score selector becomes directional.
STRONG_FAVORITE_GAP = 0.12

# Minimum xG edge required before forcing a directional
# representative score when the 1X2 market is only moderately
# separated.
MIN_XG_EDGE_FOR_DIRECTION = 0.15


# ------------------------------------------------------------
# PROMOTED TEAM ADJUSTMENTS
# ------------------------------------------------------------

PROMOTED_ATTACK_DISCOUNT = 0.80

PROMOTED_DEFENSE_PENALTY = 1.20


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
    Read Over/Under prices and determine whether the market leans
    toward a higher or lower goal environment.
    """

    if not isinstance(market, dict):
        return {
            "point": None,
            "over_prob": 0.5,
            "under_prob": 0.5,
        }

    lines = market.get(
        "totals_lines",
        [],
    )

    if not isinstance(lines, list):
        lines = []

    point = None
    over_price = None
    under_price = None

    for item in lines:

        if not isinstance(item, dict):
            continue

        p = safe_float(
            item.get("point"),
            None,
        )

        price = safe_float(
            item.get("price"),
            None,
        )

        name = str(
            item.get("name", "")
        ).lower()

        if (
            p is None
            or price is None
            or price <= 1.0
        ):
            continue

        if point is None:
            point = p

        if abs(p - point) > 1e-9:
            continue

        if name == "over":
            over_price = price

        elif name == "under":
            under_price = price

    if (
        over_price is None
        or under_price is None
    ):
        return {
            "point": point,
            "over_prob": 0.5,
            "under_prob": 0.5,
        }

    raw = [
        1.0 / over_price,
        1.0 / under_price,
    ]

    probs = normalize_probs(raw)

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
    Calibrate expected goals using:

    1. market_total_xg
    2. Over/Under market direction
    3. Asian handicap

    The market fixture xG itself remains the baseline.
    """

    if not isinstance(market, dict):
        return lam_h, lam_a

    # --------------------------------------------------------
    # TOTAL GOALS
    # --------------------------------------------------------

    market_total = safe_float(
        market.get("market_total_xg"),
        0.0,
    )

    current_total = lam_h + lam_a

    if (
        market_total > 0
        and current_total > 0
    ):
        ratio = (
            market_total
            / current_total
        )

        # Gentle correction.
        total_multiplier = clamp(
            1.0
            + (ratio - 1.0) * 0.40,
            0.94,
            1.06,
        )

        lam_h *= total_multiplier
        lam_a *= total_multiplier

    # --------------------------------------------------------
    # OVER / UNDER
    # --------------------------------------------------------

    totals = get_totals_signal(
        market
    )

    over_edge = (
        totals["over_prob"]
        - totals["under_prob"]
    )

    if abs(over_edge) > 0.01:
        total_multiplier = clamp(
            1.0 + over_edge * 0.08,
            0.96,
            1.04,
        )

        lam_h *= total_multiplier
        lam_a *= total_multiplier

    # --------------------------------------------------------
    # ASIAN HANDICAP
    # --------------------------------------------------------

    spread_target = market_spread_point(
        market
    )

    if spread_target is not None:

        current_difference = (
            lam_h - lam_a
        )

        difference_gap = (
            spread_target
            - current_difference
        )

        # Small movement in the expected
        # goal difference.
        correction = clamp(
            difference_gap * 0.06,
            -0.15,
            0.15,
        )

        total = max(
            lam_h + lam_a,
            0.20,
        )

        adjusted_h = max(
            0.05,
            lam_h + correction / 2.0,
        )

        adjusted_a = max(
            0.05,
            lam_a - correction / 2.0,
        )

        new_total = (
            adjusted_h
            + adjusted_a
        )

        # Preserve total after spread adjustment.
        adjusted_h *= (
            total / new_total
        )

        adjusted_a *= (
            total / new_total
        )

        lam_h = adjusted_h
        lam_a = adjusted_a

    return (
        max(0.05, lam_h),
        max(0.05, lam_a),
    )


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

PROMOTED_TEAM_FILES = {

    "coventry":
        "coventry_city_fc.json",

    "hull":
        "hull_city_afc.json",

    "ipswich":
        "ipswich_town_fc.json",
}


def load_promoted_team_form(
    base_dir=DATA_DIR,
    global_h2h_records=None,
):

    home_scored = {}
    home_conceded = {}
    home_played = {}

    away_scored = {}
    away_conceded = {}
    away_played = {}

    for canonical_key, filename in (
        PROMOTED_TEAM_FILES.items()
    ):

        path = os.path.join(
            base_dir,
            filename,
        )

        if not os.path.exists(path):
            continue

        try:

            with open(
                path,
                "r",
                encoding="utf-8",
            ) as f:
                data = json.load(f)

            accumulate_match_stats(
                data.get(
                    "matches",
                    [],
                ),

                home_scored,
                home_conceded,
                home_played,

                away_scored,
                away_conceded,
                away_played,

                global_h2h_records
                if global_h2h_records is not None
                else {},
            )

        except Exception:
            continue

    if not home_played:
        return {}

    championship_form, _, _ = build_team_form(
        home_scored,
        home_conceded,
        home_played,
        away_scored,
        away_conceded,
        away_played,
    )

    discounted_form = {}

    for key in PROMOTED_TEAM_FILES:

        stats = championship_form.get(
            key
        )

        if stats is None:
            continue

        discounted_form[key] = {

            "home_attack":
                stats["home_attack"]
                * PROMOTED_ATTACK_DISCOUNT,

            "home_defense":
                stats["home_defense"]
                * PROMOTED_DEFENSE_PENALTY,

            "away_attack":
                stats["away_attack"]
                * PROMOTED_ATTACK_DISCOUNT,

            "away_defense":
                stats["away_defense"]
                * PROMOTED_DEFENSE_PENALTY,
        }

    return discounted_form


# ============================================================
# DIXON-COLES RHO
# ============================================================

def get_dynamic_rho(
    h_defense,
    a_defense,
):

    avg_defense = (
        h_defense
        + a_defense
    ) / 2.0

    if avg_defense > 1.2:
        return -0.08

    if avg_defense < 0.9:
        return -0.02

    return -0.05


# ============================================================
# SCORE PROBABILITY MATRIX
# ============================================================

def score_probability_matrix(
    lam_h,
    lam_a,
    max_goals=MAX_GOALS,
    rho=-0.05,
):

    matrix = {}

    for hg in range(
        0,
        max_goals + 1,
    ):

        for ag in range(
            0,
            max_goals + 1,
        ):

            p_h = poisson.pmf(
                hg,
                lam_h,
            )

            p_a = poisson.pmf(
                ag,
                lam_a,
            )

            adjustment = 1.0

            if hg == 0 and ag == 0:

                adjustment = (
                    1.0
                    - lam_h
                    * lam_a
                    * rho
                )

            elif hg == 1 and ag == 0:

                adjustment = (
                    1.0
                    + lam_a
                    * rho
                )

            elif hg == 0 and ag == 1:

                adjustment = (
                    1.0
                    + lam_h
                    * rho
                )

            elif hg == 1 and ag == 1:

                adjustment = (
                    1.0
                    - rho
                )

            matrix[(hg, ag)] = (
                p_h
                * p_a
                * max(
                    0.0,
                    adjustment,
                )
            )

    total = sum(
        matrix.values()
    )

    if total > 0:

        matrix = {
            key:
                value / total
            for key, value
            in matrix.items()
        }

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
# PLAYER XG
# ============================================================

def compute_team_player_xg_ratio(
    players,
):

    by_team = {}

    for player in players:

        team_name = player.get(
            "team_name",
            "",
        )

        xg = safe_float(
            player.get(
                "expected_goals",
                0,
            ),
            0.0,
        )

        xa = safe_float(
            player.get(
                "expected_assists",
                0,
            ),
            0.0,
        )

        by_team.setdefault(
            team_name,
            [],
        ).append(
            xg + xa
        )

    team_xg_sum = {}

    for team_name, values in (
        by_team.items()
    ):

        top15 = sorted(
            values,
            reverse=True,
        )[:15]

        key = canonical_team_key(
            team_name
        )

        team_xg_sum[key] = sum(
            top15
        )

    league_avg = (
        sum(team_xg_sum.values())
        / len(team_xg_sum)
        if team_xg_sum
        else 1.0
    )

    return {
        team:
            value
            / max(
                league_avg,
                0.001,
            )
        for team, value
        in team_xg_sum.items()
    }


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
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    home_goals = rng.poisson(
        lam_h,
        size=n_sims,
    )

    away_goals = rng.poisson(
        lam_a,
        size=n_sims,
    )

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

def predict_team_match_outcomes():

    data_dir = DATA_DIR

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
    # BLEND MARKET FORM INTO TEAM FORM
    # --------------------------------------------------------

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
            }

            for element
            in boot_resp.get(
                "elements",
                [],
            )
        ]

        player_xg_ratio = (
            compute_team_player_xg_ratio(
                raw_players
            )
        )

        # ----------------------------------------------------
        # FIXTURES
        # ----------------------------------------------------

        fixture_response = requests.get(
            fixtures_url,
            timeout=15,
        )

        fixture_response.raise_for_status()

        fix_resp = fixture_response.json()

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

            # ------------------------------------------------
            # INDEPENDENT EXPECTED GOALS
            # ------------------------------------------------

            lam_h_independent = max(
                0.10,

                league_home_avg
                * blended_attack_h
                * fdr_home_mod

                * (
                    1.0
                    / max(
                        0.20,
                        a_stats[
                            "away_defense"
                        ],
                    )
                )

                * HOME_ADVANTAGE,
            )

            lam_a_independent = max(
                0.10,

                league_away_avg
                * blended_attack_a
                * fdr_away_mod

                * (
                    1.0
                    / max(
                        0.20,
                        h_stats[
                            "home_defense"
                        ],
                    )
                )

                / HOME_ADVANTAGE,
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

                lam_h_independent = (

                    (
                        1.0
                        - H2H_WEIGHT
                    )
                    * lam_h_independent

                    +

                    H2H_WEIGHT
                    * h2h_info[
                        "avg_home_goals"
                    ]
                )

                lam_a_independent = (

                    (
                        1.0
                        - H2H_WEIGHT
                    )
                    * lam_a_independent

                    +

                    H2H_WEIGHT
                    * h2h_info[
                        "avg_away_goals"
                    ]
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
            # FINAL XG BASELINE
            # ------------------------------------------------

            if market is not None:

                market_lam_h = safe_float(
                    market.get(
                        "market_lam_h"
                    ),
                    lam_h_independent,
                )

                market_lam_a = safe_float(
                    market.get(
                        "market_lam_a"
                    ),
                    lam_a_independent,
                )

                # Market is primary.
                lam_h = (
                    MARKET_FIXTURE_WEIGHT
                    * market_lam_h

                    +

                    INDEPENDENT_XG_WEIGHT
                    * lam_h_independent
                )

                lam_a = (
                    MARKET_FIXTURE_WEIGHT
                    * market_lam_a

                    +

                    INDEPENDENT_XG_WEIGHT
                    * lam_a_independent
                )

            else:

                lam_h = (
                    lam_h_independent
                )

                lam_a = (
                    lam_a_independent
                )

            # ------------------------------------------------
            # MARKET TOTAL + SPREAD
            # ------------------------------------------------

            lam_h, lam_a = (
                calibrate_market_xg(
                    lam_h,
                    lam_a,
                    market
                    if market is not None
                    else {},
                )
            )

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
            # DIXON-COLES
            # ------------------------------------------------

            dynamic_rho = (
                get_dynamic_rho(
                    h_stats[
                        "home_defense"
                    ],
                    a_stats[
                        "away_defense"
                    ],
                )
            )

            analytic_matrix = (
                score_probability_matrix(
                    lam_h,
                    lam_a,
                    MAX_GOALS,
                    dynamic_rho,
                )
            )

            analytic_outcome = (
                summarize_score_matrix(
                    analytic_matrix
                )
            )

            # ------------------------------------------------
            # SIMULATION
            # ------------------------------------------------

            sim_outcome, sim_matrix = (
                simulate_fixture_scorelines(
                    lam_h,
                    lam_a,
                    N_SIMS,
                )
            )

            # ------------------------------------------------
            # COMBINED MATRIX
            # ------------------------------------------------
            #
            # Simulation is a diagnostic representation of the
            # same lambda model, not an independent information
            # source.
            #
            # Therefore we retain the analytic matrix as the
            # primary mathematical distribution and use the
            # simulation only for displayed simulation metrics.
            # ------------------------------------------------

            combined_matrix = (
                analytic_matrix.copy()
            )

            # ------------------------------------------------
            # MARKET-AWARE EXACT SCORE
            # ------------------------------------------------

            final_score_selection = (
                choose_market_aware_exact_score(
                    combined_matrix,
                    market
                    if market is not None
                    else {},
                    lam_h,
                    lam_a,
                )
            )

            # ------------------------------------------------
            # FINAL OUTCOME PROBABILITIES
            # ------------------------------------------------
            #
            # The probabilities displayed in the terminal should
            # also reflect the market, rather than showing a
            # purely independent Poisson probability.
            # ------------------------------------------------

            model_home = sum(
                p
                for (hg, ag), p
                in analytic_matrix.items()
                if hg > ag
            )

            model_draw = sum(
                p
                for (hg, ag), p
                in analytic_matrix.items()
                if hg == ag
            )

            model_away = sum(
                p
                for (hg, ag), p
                in analytic_matrix.items()
                if hg < ag
            )

            model_probs = normalize_probs(
                [
                    model_home,
                    model_draw,
                    model_away,
                ]
            )

            if market is not None:

                mp = (
                    market_1x2_probability_dict(
                        market
                    )
                )

                # Market is primary, model refines it.
                final_probs = normalize_probs(
                    [
                        0.70
                        * mp["home"]
                        + 0.30
                        * model_probs[0],

                        0.70
                        * mp["draw"]
                        + 0.30
                        * model_probs[1],

                        0.70
                        * mp["away"]
                        + 0.30
                        * model_probs[2],
                    ]
                )

            else:

                final_probs = model_probs

            final_home_prob = (
                final_probs[0]
                * 100.0
            )

            final_draw_prob = (
                final_probs[1]
                * 100.0
            )

            final_away_prob = (
                final_probs[2]
                * 100.0
            )

            # ------------------------------------------------
            # SCORE CONFIDENCE
            # ------------------------------------------------

            selected_score = (
                final_score_selection[
                    "score"
                ]
            )

            selected_hg, selected_ag = (
                map(
                    int,
                    selected_score.split(
                        "-"
                    ),
                )
            )

            selected_raw_probability = (
                analytic_matrix.get(
                    (
                        selected_hg,
                        selected_ag,
                    ),
                    0.0,
                )
            )

            # Score confidence remains the actual probability
            # of that exact score under the final xG model.
            final_confidence = (
                selected_raw_probability
                * 100.0
            )

            # ------------------------------------------------
            # CONFIDENCE LABEL
            # ------------------------------------------------

            if final_confidence >= 15.0:

                confidence_label = (
                    "Very High"
                )

            elif final_confidence >= 8.0:

                confidence_label = (
                    "High"
                )

            elif final_confidence >= 5.0:

                confidence_label = (
                    "Medium"
                )

            else:

                confidence_label = (
                    "Low"
                )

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
                    analytic_outcome[
                        "home_cs_prob"
                    ],

                "away_cs_prob":
                    analytic_outcome[
                        "away_cs_prob"
                    ],
            }

            # ------------------------------------------------
            # QUALITATIVE CALIBRATION
            # ------------------------------------------------

            (
                consensus_outcome,
                key_factor,
            ) = apply_qualitative_calibration(
                norm_h,
                norm_a,
                h_raw,
                a_raw,
                lam_h,
                lam_a,
                consensus_outcome,
                external_overrides,
                combined_matrix,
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

                    "home_cs_prob":
                        round(
                            analytic_outcome[
                                "home_cs_prob"
                            ],
                            2,
                        ),

                    "away_cs_prob":
                        round(
                            analytic_outcome[
                                "away_cs_prob"
                            ],
                            2,
                        ),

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
                        final_score_selection[
                            "reason"
                        ],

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
                }
            )

        # ====================================================
        # DATAFRAME
        # ====================================================

        df_output = pd.DataFrame(
            predictions
        )

        # ----------------------------------------------------
        # SAVE JSON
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

                "confidence_label",
            ]

            terminal_df = (
                df_output[
                    display_columns
                ].copy()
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