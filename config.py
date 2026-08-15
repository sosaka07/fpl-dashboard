import os

# ============================================================
# MODEL CONFIGURATION & HYPERPARAMETERS
# ============================================================

# Paths & Directories
DATA_DIR = "premier_league_data"
PROMOTED_DATA_DIR = os.path.join(DATA_DIR, "promoted_teams")
MARKET_FILE = "market_odds.json"
OUTPUT_FILE = "fpl_fixture_predictions.json"
OVERRIDES_FILE = "gameweek_overrides.json"

# Targets & Execution Limits
TARGET_GW = None  # None uses FPL's "is_next" event
MAX_GOALS = 8
N_SIMS = 10000
RANDOM_SEED = 42
USE_MANUAL_OVERRIDES = False

# Core Feature Evidence Weights (Must sum to 1.0)
# config.py
FEATURE_WEIGHTS = {
    "market": 0.65,  # Increased from 0.50 to give bookmaker odds more authority
    "team": 0.08,
    "player": 0.05,
    "fdr": 0.15,
    "h2h": 0.05,
    "context": 0.02,
}

# Model Calibration Parameters
MODEL_PARAMS = {
    "min_feature_multiplier": 0.85,
    "max_feature_multiplier": 1.15,
    "gw1_non_market_scale": 0.75,
    "non_market_effect": 0.55,
    "home_advantage": 1.10,
    "h2h_max_adjustment": 0.08,
    "promoted_attack_discount": 0.80,
    "promoted_defense_penalty": 1.20,
}

# Decision Profile Rules for Exact Score Selection
SCORE_RULES = {
    "dominant_home": {
        "min_blended": 0.62,
        "min_lambda": 1.85,
    },
    "clean_away": {
        "min_blended": 0.45,
        "min_lambda": 1.45,
        "home_lambda_min": 0.90,
        "home_lambda_max": 1.20,
        "max_market_total": 2.85,
    },
    "high_event_draw": {
        "min_market_total": 2.60,
        "min_lambda": 1.00,
        "max_blended": 0.55,
        "min_away_diff": 0.15,
        "max_ind_edge": 0.35,
    },
}

# Team Alias Map (Centralized Lookup)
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
    "manchester united": ["man utd", "man united", "manchester united", "manchester utd"],
    "newcastle": ["newcastle", "newcastle united"],
    "norwich": ["norwich", "norwich city"],
    "nottingham forest": ["nott'm forest", "nottm forest", "nottingham forest", "forest"],
    "sheffield united": ["sheffield utd", "sheffield united"],
    "southampton": ["southampton", "saints"],
    "sunderland": ["sunderland"],
    "tottenham": ["spurs", "tottenham", "tottenham hotspur"],
    "watford": ["watford"],
    "west brom": ["west brom", "west bromwich albion", "west bromwich"],
    "west ham": ["west ham", "west ham united"],
    "wolves": ["wolves", "wolverhampton", "wolverhampton wanderers"],
}