"""Dynamic team-strength / FDR layer for the FPL predictor.

This module builds a generic dynamic team-strength rating from:
- the official FPL fixture-difficulty prior;
- archived PRE-MATCH market 1X2 probabilities;
- archived PRE-MATCH market expected goals;
- completed Premier League results and winning margin.

The rating is deliberately separate from the fixture model's existing live GF/GA
form stream. It updates only the FDR/structural-difficulty component downstream.
No club-specific or player-specific rules are permitted here.

Anti-leakage rules:
- only canonical archived pre-match predictions are used for market expectation;
- prediction-safe ratings use only fixtures with event < target_gameweek;
- completed matches in the current target Gameweek may be shown in live diagnostics,
  but are NOT allowed to change predictions for the same Gameweek;
- the file is rebuilt deterministically from history each run, so re-running the
  pipeline cannot apply the same result twice.
"""

from __future__ import annotations

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text

import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone

import requests
from typing import Any


FEATURES_FILE = "fpl_features.json"
FIXTURE_HISTORY_FILE = "fixture_prediction_history.json"
OUTPUT_FILE = "dynamic_team_ratings.json"
HISTORICAL_MATCHES_FILE = "fpl_historical_matches.json"
FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"

RATING_MIN = 1.0
RATING_MAX = 5.0
# Internal Model FDR may move slightly beyond the public FPL 1-5 scale.
# Only Effective FDR is bounded back to 1.0-5.0 for downstream use.
INTERNAL_RATING_MIN = 0.5
INTERNAL_RATING_MAX = 5.5
NEUTRAL_RATING = 3.0

# Result vs market expectation is the main learning signal.
RESULT_SURPRISE_WEIGHT = 0.70
MARGIN_SURPRISE_WEIGHT = 0.30
MARGIN_SURPRISE_SCALE = 2.50

# Early-season updates are intentionally small. K grows only as evidence grows.
K_MATCH_1 = 0.10
K_MATCH_5 = 0.16
K_MATCH_10 = 0.20
K_MAX = 0.22

# Effective-FDR authority of our own rating. Official FPL FDR stays the prior.
DYNAMIC_WEIGHT_MATCH_1 = 0.15
DYNAMIC_WEIGHT_MATCH_5 = 0.30
DYNAMIC_WEIGHT_MATCH_10 = 0.40
DYNAMIC_WEIGHT_MATCH_20 = 0.45
DYNAMIC_WEIGHT_MAX = 0.45

# Venue learning is deliberately a residual layer on top of the global team
# strength rating.  With only ~3 home / ~3 away matches per team at GW7, it
# must stay much smaller than the global update and shrink heavily until the
# venue sample grows.
VENUE_RESIDUAL_SHARE = 0.40
VENUE_RESIDUAL_MAX = 0.55
VENUE_AUTHORITY_MATCH_1 = 0.20
VENUE_AUTHORITY_MATCH_3 = 0.45
VENUE_AUTHORITY_MATCH_5 = 0.60
VENUE_AUTHORITY_MAX = 0.70

# Model FDR starts exactly at the official FPL prior. Internal ratings are allowed
# to move slightly outside 1-5 so weak/strong teams can continue weakening/strengthening.
# Effective FDR remains bounded to the public 1-5 scale downstream.
MODEL_PRIOR_RELIABILITY = 1.0


TEAM_ALIASES = {
    "manchester city": "man city",
    "man city": "man city",
    "manchester united": "man utd",
    "man utd": "man utd",
    "tottenham hotspur": "spurs",
    "tottenham": "spurs",
    "spurs": "spurs",
    "nottingham forest": "nott m forest",
    "nott'm forest": "nott m forest",
    "nott m forest": "nott m forest",
    "brighton and hove albion": "brighton",
    "brighton hove albion": "brighton",
    "newcastle united": "newcastle",
    "coventry": "coventry city",
    "coventry city": "coventry city",
    "hull": "hull city",
    "hull city": "hull city",
    "ipswich": "ipswich town",
    "ipswich town": "ipswich town",
    "leeds united": "leeds",
    "west ham united": "west ham",
    "wolverhampton wanderers": "wolves",
    "wolverhampton": "wolves",
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None:
            return default
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def normalize_team_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("&", " and ")
    text = re.sub(r"\((h|a)\)", " ", text, flags=re.I)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(fc|afc|football club)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return TEAM_ALIASES.get(text, text)


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def resolve_target_gameweek(features: list[dict], default: int = 1) -> int:
    future_gws = []
    for row in features if isinstance(features, list) else []:
        fixture_map = row.get("upcoming_fixtures", {}) if isinstance(row, dict) else {}
        if not isinstance(fixture_map, dict):
            continue
        for key in fixture_map:
            text = str(key).strip().upper()
            if not text.startswith("GW"):
                continue
            try:
                gw = int(text[2:])
            except (TypeError, ValueError):
                continue
            if gw > 0:
                future_gws.append(gw)
    return min(future_gws) if future_gws else int(default)


def build_official_priors(features: list[dict]) -> tuple[dict[str, float], dict[str, str]]:
    """Infer each club's structural FPL-strength prior from player fixture metadata.

    fetch_fpl_data stores, for a player's own club:
      team_fdr     = difficulty that player/club faces;
      opponent_fdr = difficulty the opponent faces, i.e. structural strength of
                     the player's own club for that fixture.

    We average opponent_fdr across future fixtures to remove venue/game-specific
    noise and obtain one generic starting team-strength prior.
    """
    values: dict[str, list[float]] = {}
    display_names: dict[str, str] = {}

    for row in features if isinstance(features, list) else []:
        if not isinstance(row, dict):
            continue
        team_name = str(row.get("team_name", "") or "").strip()
        key = normalize_team_name(team_name)
        if not key:
            continue
        display_names.setdefault(key, team_name or key.title())
        values.setdefault(key, [])

        fixture_map = row.get("upcoming_fixtures", {})
        if not isinstance(fixture_map, dict):
            continue
        for fixture in fixture_map.values():
            if not isinstance(fixture, dict):
                continue
            own_strength = safe_float(fixture.get("opponent_fdr"))
            if own_strength is not None:
                values[key].append(clamp(own_strength, RATING_MIN, RATING_MAX))

    priors = {
        key: (sum(vals) / len(vals) if vals else NEUTRAL_RATING)
        for key, vals in values.items()
    }
    return priors, display_names


def build_official_venue_strengths(features: list[dict]) -> dict[str, dict[str, float]]:
    """Return official FPL structural strength split by the team's own venue.

    For a player's own club, `opponent_fdr` is the difficulty the opponent faces,
    i.e. the official FPL strength of the player's club for that fixture. We group
    those values by whether the player's club is home or away. This is diagnostic
    only; it does not alter the rating model or downstream predictions.
    """
    values: dict[str, dict[str, list[float]]] = {}

    for row in features if isinstance(features, list) else []:
        if not isinstance(row, dict):
            continue
        team_name = str(row.get("team_name", "") or "").strip()
        key = normalize_team_name(team_name)
        if not key:
            continue
        values.setdefault(key, {"home": [], "away": []})

        fixture_map = row.get("upcoming_fixtures", {})
        if not isinstance(fixture_map, dict):
            continue
        for fixture in fixture_map.values():
            if not isinstance(fixture, dict):
                continue
            own_strength = safe_float(fixture.get("opponent_fdr"))
            if own_strength is None:
                continue

            display = str(fixture.get("team_display", "") or "")
            match = re.search(r"\(([HA])\)", display, flags=re.I)
            if not match:
                continue
            venue = "home" if match.group(1).upper() == "H" else "away"
            values[key][venue].append(clamp(own_strength, RATING_MIN, RATING_MAX))

    out: dict[str, dict[str, float]] = {}
    for key, venue_values in values.items():
        out[key] = {}
        for venue in ("home", "away"):
            vals = venue_values.get(venue, [])
            if vals:
                out[key][venue] = sum(vals) / len(vals)
    return out


def build_historical_venue_priors(current_teams: set[str]) -> dict[str, dict[str, float]]:
    """Build a stable team-specific home/away residual from historical results.

    This uses the project's archived prior-season/current-division match file only
    as a *venue shape* prior. Absolute team strength still comes from official FPL
    FDR + current-season Dynamic FDR, so promoted-team Championship history cannot
    make them globally stronger than Premier League teams.

    The residual is centred across current clubs, so generic league home advantage
    is not counted twice. A positive bias means the club historically performs
    relatively better at home than away; away receives the equal/opposite residual.
    """
    rows = load_json(HISTORICAL_MATCHES_FILE, [])
    if not isinstance(rows, list) or not rows:
        return {}

    stats: dict[str, dict[str, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        home = normalize_team_name(row.get("home_team"))
        away = normalize_team_name(row.get("away_team"))
        if home not in current_teams and away not in current_teams:
            continue
        hg = safe_float(row.get("home_score"))
        ag = safe_float(row.get("away_score"))
        if hg is None or ag is None:
            continue
        for team in (home, away):
            stats.setdefault(team, {
                "home_n": 0.0, "away_n": 0.0,
                "home_pts": 0.0, "away_pts": 0.0,
                "home_gd": 0.0, "away_gd": 0.0,
            })
        hs = stats[home]
        hs["home_n"] += 1.0
        hs["home_pts"] += 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
        hs["home_gd"] += hg - ag

        aas = stats[away]
        aas["away_n"] += 1.0
        aas["away_pts"] += 3.0 if ag > hg else (1.0 if ag == hg else 0.0)
        aas["away_gd"] += ag - hg

    raw: dict[str, float] = {}
    sample_counts: dict[str, tuple[int, int]] = {}
    for team in current_teams:
        s = stats.get(team, {})
        hn = int(s.get("home_n", 0.0) or 0)
        an = int(s.get("away_n", 0.0) or 0)
        if min(hn, an) < 6:
            continue
        home_ppg = s["home_pts"] / hn
        away_ppg = s["away_pts"] / an
        home_gd_pg = s["home_gd"] / hn
        away_gd_pg = s["away_gd"] / an
        # Blend results and scoring margin. Normalisation keeps this on a small
        # FDR-residual scale rather than becoming another absolute team rating.
        venue_edge = (
            0.60 * ((home_ppg - away_ppg) / 3.0)
            + 0.40 * ((home_gd_pg - away_gd_pg) / 2.5)
        )
        raw[team] = venue_edge
        sample_counts[team] = (hn, an)

    if not raw:
        return {}

    # Remove league-wide home advantage. Official FPL H/A already carries the
    # generic venue effect; this layer should contain only team-specific shape.
    league_mean = sum(raw.values()) / len(raw)
    out = {}
    for team, value in raw.items():
        residual = clamp(value - league_mean, -0.40, 0.40)
        hn, an = sample_counts[team]
        out[team] = {
            "home": residual,
            "away": -residual,
            "home_matches": hn,
            "away_matches": an,
            "source": "historical_results_centered_venue_prior",
        }
    return out


def k_factor(matches_before: int) -> float:
    n = max(0, int(matches_before))
    if n <= 0:
        return K_MATCH_1
    if n < 5:
        return K_MATCH_1 + (K_MATCH_5 - K_MATCH_1) * (n / 4.0)
    if n < 10:
        return K_MATCH_5 + (K_MATCH_10 - K_MATCH_5) * ((n - 4.0) / 5.0)
    return min(K_MAX, K_MATCH_10 + 0.002 * (n - 9.0))


def dynamic_authority(matches_played: int) -> float:
    n = max(0.0, float(matches_played or 0))
    if n <= 0:
        return 0.0
    if n <= 1:
        return DYNAMIC_WEIGHT_MATCH_1 * n
    if n <= 5:
        return DYNAMIC_WEIGHT_MATCH_1 + ((n - 1.0) / 4.0) * (
            DYNAMIC_WEIGHT_MATCH_5 - DYNAMIC_WEIGHT_MATCH_1
        )
    if n <= 10:
        return DYNAMIC_WEIGHT_MATCH_5 + ((n - 5.0) / 5.0) * (
            DYNAMIC_WEIGHT_MATCH_10 - DYNAMIC_WEIGHT_MATCH_5
        )
    if n <= 20:
        return DYNAMIC_WEIGHT_MATCH_10 + ((n - 10.0) / 10.0) * (
            DYNAMIC_WEIGHT_MATCH_20 - DYNAMIC_WEIGHT_MATCH_10
        )
    return DYNAMIC_WEIGHT_MAX


def venue_authority(matches_played: int) -> float:
    """Conservative authority for venue-specific residual evidence."""
    n = max(0.0, float(matches_played or 0))
    if n <= 0:
        return 0.0
    if n <= 1:
        return VENUE_AUTHORITY_MATCH_1 * n
    if n <= 3:
        return VENUE_AUTHORITY_MATCH_1 + ((n - 1.0) / 2.0) * (
            VENUE_AUTHORITY_MATCH_3 - VENUE_AUTHORITY_MATCH_1
        )
    if n <= 5:
        return VENUE_AUTHORITY_MATCH_3 + ((n - 3.0) / 2.0) * (
            VENUE_AUTHORITY_MATCH_5 - VENUE_AUTHORITY_MATCH_3
        )
    return min(
        VENUE_AUTHORITY_MAX,
        VENUE_AUTHORITY_MATCH_5 + 0.025 * (n - 5.0),
    )


VENUE_VALIDATION_MIN_FIXTURES = 40
VENUE_VALIDATION_TOLERANCE = 1e-6


def validate_venue_layer(
    history_rows: list[dict],
    priors: dict[str, float],
    official_venue_strengths: dict[str, dict[str, float]],
    historical_venue_priors: dict[str, dict[str, float]],
) -> dict:
    """Walk-forward do-no-harm validation for the venue residual layer.

    We compare the legacy global Dynamic FDR against the same model plus the
    candidate home/away residual.  Each fixture is scored *before* its result is
    applied, so the replay is causal.  The venue layer is allowed downstream only
    when it improves mean squared error of expected home-result strength.
    """
    global_ratings = dict(priors)
    venue_ratings = dict(priors)
    global_matches = {key: 0 for key in priors}
    venue_matches_total = {key: 0 for key in priors}
    venue_residuals = {key: {"home": 0.0, "away": 0.0} for key in priors}
    venue_matches = {key: {"home": 0, "away": 0} for key in priors}

    global_errors = []
    venue_errors = []

    for row in history_rows:
        home_key = normalize_team_name(row.get("home_team"))
        away_key = normalize_team_name(row.get("away_team"))
        if not home_key or not away_key:
            continue

        for key in (home_key, away_key):
            prior = priors.get(key, NEUTRAL_RATING)
            global_ratings.setdefault(key, prior)
            venue_ratings.setdefault(key, prior)
            global_matches.setdefault(key, 0)
            venue_matches_total.setdefault(key, 0)
            venue_residuals.setdefault(key, {"home": 0.0, "away": 0.0})
            venue_matches.setdefault(key, {"home": 0, "away": 0})

        home_official = safe_float(
            official_venue_strengths.get(home_key, {}).get("home"),
            priors.get(home_key, NEUTRAL_RATING),
        ) or priors.get(home_key, NEUTRAL_RATING)
        away_official = safe_float(
            official_venue_strengths.get(away_key, {}).get("away"),
            priors.get(away_key, NEUTRAL_RATING),
        ) or priors.get(away_key, NEUTRAL_RATING)

        wh = dynamic_authority(global_matches.get(home_key, 0))
        wa = dynamic_authority(global_matches.get(away_key, 0))
        global_home = (1.0 - wh) * home_official + wh * global_ratings[home_key]
        global_away = (1.0 - wa) * away_official + wa * global_ratings[away_key]

        vwh = dynamic_authority(venue_matches_total.get(home_key, 0))
        vwa = dynamic_authority(venue_matches_total.get(away_key, 0))
        historical_home = safe_float(
            historical_venue_priors.get(home_key, {}).get("home"), 0.0
        ) or 0.0
        historical_away = safe_float(
            historical_venue_priors.get(away_key, {}).get("away"), 0.0
        ) or 0.0
        venue_home_model = venue_ratings[home_key] + historical_home + (
            venue_authority(venue_matches[home_key]["home"])
            * venue_residuals[home_key]["home"]
        )
        venue_away_model = venue_ratings[away_key] + historical_away + (
            venue_authority(venue_matches[away_key]["away"])
            * venue_residuals[away_key]["away"]
        )
        venue_home = (1.0 - vwh) * home_official + vwh * venue_home_model
        venue_away = (1.0 - vwa) * away_official + vwa * venue_away_model

        p_global = rating_expected_home_result(global_home, global_away)
        p_venue = rating_expected_home_result(venue_home, venue_away)
        hg = safe_float(row.get("home_goals"))
        ag = safe_float(row.get("away_goals"))
        if hg is not None and ag is not None:
            actual = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            global_errors.append((p_global - actual) ** 2)
            venue_errors.append((p_venue - actual) ** 2)

        apply_result(global_ratings, global_matches, row)
        apply_result(
            venue_ratings,
            venue_matches_total,
            row,
            venue_residuals=venue_residuals,
            venue_matches=venue_matches,
        )

    n = min(len(global_errors), len(venue_errors))
    global_mse = (sum(global_errors) / n) if n else None
    venue_mse = (sum(venue_errors) / n) if n else None
    active = bool(
        n >= VENUE_VALIDATION_MIN_FIXTURES
        and global_mse is not None
        and venue_mse is not None
        and venue_mse <= global_mse - VENUE_VALIDATION_TOLERANCE
    )
    return {
        "method": "causal_walk_forward_expected_home_result_mse",
        "sample_count": n,
        "minimum_fixtures": VENUE_VALIDATION_MIN_FIXTURES,
        "legacy_global_mse": round(global_mse, 6) if global_mse is not None else None,
        "venue_candidate_mse": round(venue_mse, 6) if venue_mse is not None else None,
        "mse_delta_candidate_minus_legacy": (
            round(venue_mse - global_mse, 6)
            if global_mse is not None and venue_mse is not None
            else None
        ),
        "passed": active,
        "active": active,
        "guidance": (
            "Venue-aware Dynamic FDR combines a historical team-specific venue prior "
            "with current-season venue residual learning. It is prediction-active when "
            "causal replay beats the legacy global Dynamic FDR."
        ),
    }


def rating_expected_home_result(home_rating: float, away_rating: float) -> float:
    """Fallback expectation if archived market 1X2 is unavailable."""
    diff = clamp(home_rating - away_rating, -4.0, 4.0)
    return 1.0 / (1.0 + 10.0 ** (-diff / 1.60))


def market_expected_home_result(prediction: dict, home_rating: float, away_rating: float) -> tuple[float, str]:
    p_home = safe_float(prediction.get("market_home_win_prob"))
    p_draw = safe_float(prediction.get("market_draw_prob"))
    p_away = safe_float(prediction.get("market_away_win_prob"))

    if p_home is not None and p_draw is not None and p_away is not None:
        probs = [p_home, p_draw, p_away]
        if max(probs) > 1.0:
            probs = [p / 100.0 for p in probs]
        total = sum(max(0.0, p) for p in probs)
        if total > 0:
            p_home, p_draw, p_away = [max(0.0, p) / total for p in probs]
            return clamp(p_home + 0.5 * p_draw, 0.02, 0.98), "archived_market_1x2"

    return rating_expected_home_result(home_rating, away_rating), "rating_fallback"


def margin_surprise(prediction: dict, actual_home_goals: float, actual_away_goals: float) -> tuple[float, float | None]:
    market_h = safe_float(prediction.get("market_lam_h"))
    market_a = safe_float(prediction.get("market_lam_a"))
    actual_margin = float(actual_home_goals) - float(actual_away_goals)

    if market_h is None or market_a is None:
        return 0.0, None

    expected_margin = market_h - market_a
    surprise = math.tanh((actual_margin - expected_margin) / MARGIN_SURPRISE_SCALE)
    return clamp(surprise, -1.0, 1.0), expected_margin


def parse_utc_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def prediction_has_market_data(prediction: dict) -> bool:
    if not isinstance(prediction, dict):
        return False

    probs = [
        safe_float(prediction.get("market_home_win_prob")),
        safe_float(prediction.get("market_draw_prob")),
        safe_float(prediction.get("market_away_win_prob")),
    ]
    valid_probs = all(value is not None and value > 0 for value in probs)

    market_h = safe_float(prediction.get("market_lam_h"))
    market_a = safe_float(prediction.get("market_lam_a"))
    valid_xg = (
        market_h is not None
        and market_a is not None
        and market_h > 0
        and market_a > 0
    )

    return valid_probs or valid_xg


def select_pre_match_prediction(record: dict, kickoff_time: Any) -> tuple[dict, str]:
    """Return the newest causal pre-kickoff snapshot, preferring market-backed runs.

    Canonical history remains untouched. We merely READ prediction + reruns and
    select the latest snapshot saved before kickoff. If at least one causal snapshot
    contains archived market 1X2/xG, the latest such market-backed snapshot wins.
    Otherwise we use the latest causal snapshot of any kind.
    """
    if not isinstance(record, dict):
        return {}, "none"

    candidates: list[tuple[datetime, dict, str]] = []
    kickoff_dt = parse_utc_timestamp(kickoff_time)

    raw_candidates = []
    canonical = record.get("prediction")
    if isinstance(canonical, dict):
        raw_candidates.append((canonical, "canonical"))

    reruns = record.get("prediction_reruns", [])
    if isinstance(reruns, list):
        for idx, item in enumerate(reruns):
            if isinstance(item, dict):
                raw_candidates.append((item, f"rerun_{idx + 1}"))

    for snapshot, source in raw_candidates:
        saved_dt = parse_utc_timestamp(snapshot.get("saved_at_utc"))
        if saved_dt is None:
            continue
        if kickoff_dt is not None and saved_dt >= kickoff_dt:
            continue
        candidates.append((saved_dt, snapshot, source))

    # Backward-compatible fallback for older history without timestamps.
    if not candidates:
        if isinstance(canonical, dict):
            return canonical, "canonical_timestamp_fallback"
        return {}, "none"

    market_candidates = [c for c in candidates if prediction_has_market_data(c[1])]
    pool = market_candidates if market_candidates else candidates
    saved_dt, snapshot, source = max(pool, key=lambda item: item[0])
    return snapshot, (
        f"latest_pre_kickoff_market:{source}"
        if market_candidates
        else f"latest_pre_kickoff:{source}"
    )


def fetch_official_completed_results() -> list[dict]:
    """Fetch completed/provisional Premier League results from the official FPL API.

    Uses the same completion policy as the fixture audit:
      finished OR finished_provisional OR started with official minutes >= 90.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": "FPL-Predictor-Dynamic-FDR/1.1",
        "Accept": "application/json",
    })

    bootstrap = session.get(FPL_BOOTSTRAP_URL, timeout=15)
    bootstrap.raise_for_status()
    bootstrap_data = bootstrap.json()
    teams = {
        int(team.get("id")): str(team.get("name", ""))
        for team in bootstrap_data.get("teams", [])
        if team.get("id") is not None
    }

    response = session.get(FPL_FIXTURES_URL, timeout=15)
    response.raise_for_status()
    fixtures = response.json()

    rows = []
    for fixture in fixtures if isinstance(fixtures, list) else []:
        if not isinstance(fixture, dict):
            continue

        gw = fixture.get("event")
        hg = fixture.get("team_h_score")
        ag = fixture.get("team_a_score")
        if gw is None or hg is None or ag is None:
            continue

        completed = (
            bool(fixture.get("finished", False))
            or bool(fixture.get("finished_provisional", False))
            or (
                bool(fixture.get("started", False))
                and (safe_float(fixture.get("minutes"), 0.0) or 0.0) >= 90.0
            )
        )
        if not completed:
            continue

        home = teams.get(int(fixture.get("team_h")), "")
        away = teams.get(int(fixture.get("team_a")), "")
        if not normalize_team_name(home) or not normalize_team_name(away):
            continue

        rows.append({
            "gw": int(gw),
            "fixture_id": fixture.get("id"),
            "kickoff_time": str(fixture.get("kickoff_time") or ""),
            "home_team": home,
            "away_team": away,
            "home_goals": float(hg),
            "away_goals": float(ag),
            "finished": bool(fixture.get("finished", False)),
            "finished_provisional": bool(fixture.get("finished_provisional", False)),
            "started": bool(fixture.get("started", False)),
            "minutes": safe_float(fixture.get("minutes"), 0.0) or 0.0,
        })

    rows.sort(key=lambda r: (r["gw"], r["kickoff_time"], r.get("fixture_id") or 0))
    return rows


def find_history_record(history: dict, gw: int, home_team: str, away_team: str) -> tuple[str, dict]:
    gw_store = history.get(str(int(gw)), {}) if isinstance(history, dict) else {}
    if not isinstance(gw_store, dict):
        return "", {}

    h_key = normalize_team_name(home_team)
    a_key = normalize_team_name(away_team)
    for fixture_key, record in gw_store.items():
        if not isinstance(record, dict):
            continue
        rh = normalize_team_name(record.get("home_team"))
        ra = normalize_team_name(record.get("away_team"))
        if rh == h_key and ra == a_key:
            return str(fixture_key), record

    return f"{h_key}__{a_key}", {}


def completed_history_rows(history: dict,*,local_only=False) -> tuple[list[dict], str]:
    """Build rating rows using official live results + archived pre-match predictions.

    Official FPL results are preferred so a match becomes eligible as soon as it is
    finished/provisional/90+ minutes. If the network is unavailable, fall back to
    locally archived `actual` blocks without changing any historical file.
    """
    rows = []

    try:
        official_rows = [] if local_only else fetch_official_completed_results()
    except Exception as exc:
        official_rows = []
        print(f"[Dynamic FDR Warning] Official FPL result fetch failed: {exc}")
        print("[Dynamic FDR Warning] Falling back to locally archived actual results.")

    if official_rows:
        for actual in official_rows:
            fixture_key, record = find_history_record(
                history,
                actual["gw"],
                actual["home_team"],
                actual["away_team"],
            )
            prediction, prediction_source = select_pre_match_prediction(
                record, actual.get("kickoff_time")
            )

            rows.append({
                "gw": int(actual["gw"]),
                "fixture_key": fixture_key,
                "fixture_id": actual.get("fixture_id"),
                "kickoff_time": str(actual.get("kickoff_time") or ""),
                "home_team": actual["home_team"],
                "away_team": actual["away_team"],
                "home_goals": float(actual["home_goals"]),
                "away_goals": float(actual["away_goals"]),
                "prediction": prediction,
                "prediction_source": prediction_source,
                "actual_source": "official_fpl_api",
            })

        rows.sort(key=lambda r: (r["gw"], r["kickoff_time"], r["fixture_key"]))
        return rows, "official_fpl_api"

    # Offline/local fallback.
    for gw_key, gw_store in (history or {}).items():
        try:
            gw = int(gw_key)
        except (TypeError, ValueError):
            continue
        if not isinstance(gw_store, dict):
            continue

        for fixture_key, record in gw_store.items():
            if not isinstance(record, dict):
                continue
            actual = record.get("actual") or {}
            if not isinstance(actual, dict):
                continue
            if actual.get("home_goals") is None or actual.get("away_goals") is None:
                continue
            completed = (
                bool(actual.get("finished", False))
                or bool(actual.get("finished_provisional", False))
                or (
                    bool(actual.get("started", False))
                    and (safe_float(actual.get("minutes"), 0.0) or 0.0) >= 90.0
                )
            )
            if not completed:
                continue

            home = str(record.get("home_team") or actual.get("home_team") or "")
            away = str(record.get("away_team") or actual.get("away_team") or "")
            if not normalize_team_name(home) or not normalize_team_name(away):
                continue

            prediction, prediction_source = select_pre_match_prediction(
                record, actual.get("kickoff_time")
            )

            rows.append({
                "gw": gw,
                "fixture_key": str(fixture_key),
                "fixture_id": actual.get("fixture_id"),
                "kickoff_time": str(actual.get("kickoff_time") or ""),
                "home_team": home,
                "away_team": away,
                "home_goals": float(actual.get("home_goals")),
                "away_goals": float(actual.get("away_goals")),
                "prediction": prediction,
                "prediction_source": prediction_source,
                "actual_source": "local_fixture_history",
            })

    rows.sort(key=lambda r: (r["gw"], r["kickoff_time"], r["fixture_key"]))
    return rows, "local_fixture_history"


def apply_result(
    ratings: dict[str, float],
    matches: dict[str, int],
    row: dict,
    *,
    venue_residuals: dict[str, dict[str, float]] | None = None,
    venue_matches: dict[str, dict[str, int]] | None = None,
) -> dict:
    home_key = normalize_team_name(row["home_team"])
    away_key = normalize_team_name(row["away_team"])
    ratings.setdefault(home_key, NEUTRAL_RATING)
    ratings.setdefault(away_key, NEUTRAL_RATING)
    matches.setdefault(home_key, 0)
    matches.setdefault(away_key, 0)

    h_rating_before = ratings[home_key]
    a_rating_before = ratings[away_key]

    expected_home, expectation_source = market_expected_home_result(
        row["prediction"], h_rating_before, a_rating_before
    )

    hg = float(row["home_goals"])
    ag = float(row["away_goals"])
    actual_home = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    result_surprise = actual_home - expected_home

    margin_signal, expected_margin = margin_surprise(row["prediction"], hg, ag)
    composite = (
        RESULT_SURPRISE_WEIGHT * result_surprise
        + MARGIN_SURPRISE_WEIGHT * margin_signal
    )

    # Use the more-experienced team's count only to prevent asymmetric K values.
    shared_matches_before = min(matches[home_key], matches[away_key])
    k = k_factor(shared_matches_before)
    delta = k * composite

    ratings[home_key] = clamp(
        h_rating_before + delta, INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
    )
    ratings[away_key] = clamp(
        a_rating_before - delta, INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
    )
    matches[home_key] += 1
    matches[away_key] += 1

    # Learn a *small* venue-specific residual in addition to the global team
    # rating.  Positive composite means the home side outperformed expectation,
    # so its home residual strengthens and the away side's away residual weakens.
    # This is intentionally shrunk later by venue_authority(); we do not want
    # three early home games to redefine a team's entire strength profile.
    venue_home_delta = 0.0
    venue_away_delta = 0.0
    if venue_residuals is not None and venue_matches is not None:
        venue_residuals.setdefault(home_key, {"home": 0.0, "away": 0.0})
        venue_residuals.setdefault(away_key, {"home": 0.0, "away": 0.0})
        venue_matches.setdefault(home_key, {"home": 0, "away": 0})
        venue_matches.setdefault(away_key, {"home": 0, "away": 0})

        venue_home_delta = VENUE_RESIDUAL_SHARE * delta
        venue_away_delta = -VENUE_RESIDUAL_SHARE * delta
        venue_residuals[home_key]["home"] = clamp(
            venue_residuals[home_key]["home"] + venue_home_delta,
            -VENUE_RESIDUAL_MAX,
            VENUE_RESIDUAL_MAX,
        )
        venue_residuals[away_key]["away"] = clamp(
            venue_residuals[away_key]["away"] + venue_away_delta,
            -VENUE_RESIDUAL_MAX,
            VENUE_RESIDUAL_MAX,
        )
        venue_matches[home_key]["home"] += 1
        venue_matches[away_key]["away"] += 1

    return {
        "gw": row["gw"],
        "home_team": row["home_team"],
        "away_team": row["away_team"],
        "score": f"{int(hg)}-{int(ag)}",
        "expectation_source": expectation_source,
        "prediction_snapshot_source": row.get("prediction_source", "unknown"),
        "actual_result_source": row.get("actual_source", "unknown"),
        # [KEYWORD: DATED_COMPLETED_RESULT_HANDOFF] The fixture strength fit
        # must be able to consume completed matches in a partially finished GW.
        # Preserve official provenance/date instead of retaining only a score.
        "kickoff_time": row.get("kickoff_time"),
        "fixture_id": row.get("fixture_id"),
        "completed": bool(row.get('actual_source') in ('official_fpl_api', 'local_fixture_history')
                          and row.get('kickoff_time')),
        "expected_home_result": round(expected_home, 4),
        "actual_home_result": actual_home,
        "result_surprise": round(result_surprise, 4),
        "market_expected_margin": (
            round(expected_margin, 4) if expected_margin is not None else None
        ),
        "actual_margin": round(hg - ag, 4),
        "margin_surprise_signal": round(margin_signal, 4),
        "k_factor": round(k, 4),
        "rating_delta_home": round(delta, 4),
        "venue_home_delta": round(venue_home_delta, 4),
        "venue_away_delta": round(venue_away_delta, 4),
        "home_rating_before": round(h_rating_before, 4),
        "home_rating_after": round(ratings[home_key], 4),
        "away_rating_before": round(a_rating_before, 4),
        "away_rating_after": round(ratings[away_key], 4),
    }



def build_prediction_attack_defence_components(
    history_rows: list[dict],
    target_gw: int,
    team_keys: set[str],
) -> tuple[dict[str, dict], dict]:
    """Build prediction-safe attack/defence strength components from goals.

    These are deliberately *separate* from the global result-based Dynamic FDR.
    The global rating answers "how strong is this team overall?"; these components
    answer "how strong is its attack?" and "how strong is its defence?".

    Anti-leakage: only completed fixtures with gw < target_gw are used.
    Early-season samples are shrunk heavily toward the league scoring environment.
    Higher rating always means stronger (stronger attack / stronger defence).
    """
    eligible = [
        r for r in history_rows
        if int(r.get("gw", 0) or 0) < int(target_gw)
    ]

    # The pipeline writes only a validated decay. Missing/invalid reports
    # fall back to the established equal-weight calculation.
    recency_report = load_json('recent_form_validation.json', {})
    try:
        component_decay = float(recency_report.get('production_component_decay', 1.0))
    except (ValueError, TypeError, AttributeError):
        component_decay = 1.0
    if component_decay not in (1.0, 0.92, 0.82, 0.70):
        component_decay = 1.0

    stats = {
        key: {
            "gf": 0.0, "ga": 0.0, "matches": 0,
            "home_gf": 0.0, "home_ga": 0.0, "home_matches": 0,
            "away_gf": 0.0, "away_ga": 0.0, "away_matches": 0,
        }
        for key in team_keys
    }
    total_goals = 0.0
    total_team_matches = 0

    for row in eligible:
        hk = normalize_team_name(row.get("home_team"))
        ak = normalize_team_name(row.get("away_team"))
        hg = safe_float(row.get("home_goals"), safe_float(row.get("team_h_score"), None))
        ag = safe_float(row.get("away_goals"), safe_float(row.get("team_a_score"), None))
        # completed_history_rows normalizes scores to home_goals/away_goals in
        # some archives and team_h_score/team_a_score in others. Fall back to
        # the score string when necessary.
        if hg is None or ag is None:
            score = str(row.get("score", "") or "")
            m = re.match(r"\s*(\d+)\s*[-:]\s*(\d+)\s*$", score)
            if m:
                hg, ag = float(m.group(1)), float(m.group(2))
        if hg is None or ag is None or not hk or not ak:
            continue
        stats.setdefault(hk, {"gf":0.0,"ga":0.0,"matches":0,"home_gf":0.0,"home_ga":0.0,"home_matches":0,"away_gf":0.0,"away_ga":0.0,"away_matches":0})
        stats.setdefault(ak, {"gf":0.0,"ga":0.0,"matches":0,"home_gf":0.0,"home_ga":0.0,"home_matches":0,"away_gf":0.0,"away_ga":0.0,"away_matches":0})
        weight = component_decay ** max(0, int(target_gw) - int(row.get('gw', 0) or 0) - 1)
        stats[hk]["gf"] += weight*hg; stats[hk]["ga"] += weight*ag; stats[hk]["matches"] += weight
        stats[hk]["home_gf"] += weight*hg; stats[hk]["home_ga"] += weight*ag; stats[hk]["home_matches"] += weight
        stats[ak]["gf"] += weight*ag; stats[ak]["ga"] += weight*hg; stats[ak]["matches"] += weight
        stats[ak]["away_gf"] += weight*ag; stats[ak]["away_ga"] += weight*hg; stats[ak]["away_matches"] += weight
        total_goals += hg + ag
        total_team_matches += 2

    league_avg = (total_goals / total_team_matches) if total_team_matches else 1.45
    league_avg = max(0.80, min(2.20, league_avg))

    # Equivalent-match priors keep six-match samples from becoming extreme.
    GLOBAL_PRIOR_MATCHES = 5.0
    VENUE_PRIOR_MATCHES = 6.0
    SCALE = 1.55

    def _component(g_for, g_against, n, prior_n):
        n = max(0.0, float(n or 0))
        gf_rate = (float(g_for or 0.0) + league_avg * prior_n) / max(1e-9, n + prior_n)
        ga_rate = (float(g_against or 0.0) + league_avg * prior_n) / max(1e-9, n + prior_n)
        attack = clamp(3.0 + SCALE * math.log(max(0.35, gf_rate) / league_avg), 1.0, 5.0)
        defence = clamp(3.0 + SCALE * math.log(league_avg / max(0.35, ga_rate)), 1.0, 5.0)
        return attack, defence, gf_rate, ga_rate

    out = {}
    for key, st in stats.items():
        a, d, gf_rate, ga_rate = _component(st["gf"], st["ga"], st["matches"], GLOBAL_PRIOR_MATCHES)
        ah, dh, hgf, hga = _component(st["home_gf"], st["home_ga"], st["home_matches"], VENUE_PRIOR_MATCHES)
        aa, da, agf, aga = _component(st["away_gf"], st["away_ga"], st["away_matches"], VENUE_PRIOR_MATCHES)
        out[key] = {
            "attack_component_fdr": round(a, 4),
            "defence_component_fdr": round(d, 4),
            "attack_component_fdr_home": round(ah, 4),
            "defence_component_fdr_home": round(dh, 4),
            "attack_component_fdr_away": round(aa, 4),
            "defence_component_fdr_away": round(da, 4),
            "component_matches_used": int(st["matches"]),
            "component_home_matches_used": int(st["home_matches"]),
            "component_away_matches_used": int(st["away_matches"]),
            "shrunk_gf_per_match": round(gf_rate, 4),
            "shrunk_ga_per_match": round(ga_rate, 4),
            "shrunk_home_gf_per_match": round(hgf, 4),
            "shrunk_home_ga_per_match": round(hga, 4),
            "shrunk_away_gf_per_match": round(agf, 4),
            "shrunk_away_ga_per_match": round(aga, 4),
        }

    meta = {
        "league_goals_per_team_match": round(league_avg, 4),
        "global_prior_equivalent_matches": GLOBAL_PRIOR_MATCHES,
        "venue_prior_equivalent_matches": VENUE_PRIOR_MATCHES,
        "component_scale": SCALE,
        "validated_recent_form_decay": component_decay,
        "eligible_completed_fixtures": len(eligible),
    }
    return out, meta

def build_rating_payload(*,local_only=False) -> dict:
    features = load_json(FEATURES_FILE, [])
    history = load_json(FIXTURE_HISTORY_FILE, {})

    if not isinstance(features, list) or not features:
        raise RuntimeError(f"Missing/invalid {FEATURES_FILE}; run fetch + features first.")

    target_gw = resolve_target_gameweek(features)
    priors, display_names = build_official_priors(features)
    history_rows, result_source = completed_history_rows(history,local_only=local_only)

    # Ensure teams seen only in archived history still receive a neutral prior.
    for row in history_rows:
        for name in (row["home_team"], row["away_team"]):
            key = normalize_team_name(name)
            priors.setdefault(key, NEUTRAL_RATING)
            display_names.setdefault(key, name)

    # Start our internal model exactly at the official FPL prior. Do not regress
    # extreme teams toward neutral: evidence should be able to move an FPL-2 team
    # below 2.0 or an FPL-5 team above 5.0 internally.
    model_priors = {
        key: clamp(float(value), INTERNAL_RATING_MIN, INTERNAL_RATING_MAX)
        for key, value in priors.items()
    }

    official_venue_strengths = build_official_venue_strengths(features)
    historical_venue_priors = build_historical_venue_priors(set(model_priors))
    venue_validation = validate_venue_layer(
        history_rows,
        model_priors,
        official_venue_strengths,
        historical_venue_priors,
    )
    component_ratings, component_meta = build_prediction_attack_defence_components(
        history_rows, target_gw, set(model_priors)
    )

    prediction_ratings = dict(model_priors)
    live_ratings = dict(model_priors)
    prediction_matches = {key: 0 for key in priors}
    live_matches = {key: 0 for key in priors}
    prediction_updates = []
    live_updates = []
    prediction_venue_residuals = {key: {"home": 0.0, "away": 0.0} for key in priors}
    live_venue_residuals = {key: {"home": 0.0, "away": 0.0} for key in priors}
    prediction_venue_matches = {key: {"home": 0, "away": 0} for key in priors}
    live_venue_matches = {key: {"home": 0, "away": 0} for key in priors}

    for row in history_rows:
        # Live diagnostic state learns from every completed result available now.
        live_updates.append(
            apply_result(
                live_ratings,
                live_matches,
                row,
                venue_residuals=live_venue_residuals,
                venue_matches=live_venue_matches,
            )
        )

        # Prediction state is stricter: never use current-target-GW outcomes.
        if int(row["gw"]) < int(target_gw):
            prediction_updates.append(
                apply_result(
                    prediction_ratings,
                    prediction_matches,
                    row,
                    venue_residuals=prediction_venue_residuals,
                    venue_matches=prediction_venue_matches,
                )
            )

    teams = {}
    for key in sorted(set(priors) | set(prediction_ratings) | set(live_ratings)):
        pred_n = int(prediction_matches.get(key, 0))
        live_n = int(live_matches.get(key, 0))
        pred_home_n = int(prediction_venue_matches.get(key, {}).get("home", 0) or 0)
        pred_away_n = int(prediction_venue_matches.get(key, {}).get("away", 0) or 0)
        live_home_n = int(live_venue_matches.get(key, {}).get("home", 0) or 0)
        live_away_n = int(live_venue_matches.get(key, {}).get("away", 0) or 0)

        pred_global = clamp(prediction_ratings.get(key, NEUTRAL_RATING), INTERNAL_RATING_MIN, INTERNAL_RATING_MAX)
        live_global = clamp(live_ratings.get(key, NEUTRAL_RATING), INTERNAL_RATING_MIN, INTERNAL_RATING_MAX)
        pred_home_resid = float(prediction_venue_residuals.get(key, {}).get("home", 0.0) or 0.0)
        pred_away_resid = float(prediction_venue_residuals.get(key, {}).get("away", 0.0) or 0.0)
        live_home_resid = float(live_venue_residuals.get(key, {}).get("home", 0.0) or 0.0)
        live_away_resid = float(live_venue_residuals.get(key, {}).get("away", 0.0) or 0.0)

        historical_home_resid = safe_float(
            historical_venue_priors.get(key, {}).get("home"), 0.0
        ) or 0.0
        historical_away_resid = safe_float(
            historical_venue_priors.get(key, {}).get("away"), 0.0
        ) or 0.0

        pred_home_rating = clamp(
            pred_global + historical_home_resid
            + venue_authority(pred_home_n) * pred_home_resid,
            INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
        )
        pred_away_rating = clamp(
            pred_global + historical_away_resid
            + venue_authority(pred_away_n) * pred_away_resid,
            INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
        )
        live_home_rating = clamp(
            live_global + historical_home_resid
            + venue_authority(live_home_n) * live_home_resid,
            INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
        )
        live_away_rating = clamp(
            live_global + historical_away_resid
            + venue_authority(live_away_n) * live_away_resid,
            INTERNAL_RATING_MIN, INTERNAL_RATING_MAX
        )

        teams[key] = {
            "team_name": display_names.get(key, key.title()),
            "official_prior_fdr": round(clamp(priors.get(key, NEUTRAL_RATING), RATING_MIN, RATING_MAX), 4),
            "model_start_fdr": round(clamp(model_priors.get(key, NEUTRAL_RATING), INTERNAL_RATING_MIN, INTERNAL_RATING_MAX), 4),
            "prediction_model_fdr": round(pred_global, 4),
            "prediction_model_fdr_home": round(pred_home_rating, 4),
            "prediction_model_fdr_away": round(pred_away_rating, 4),
            "historical_home_venue_residual": round(historical_home_resid, 4),
            "historical_away_venue_residual": round(historical_away_resid, 4),
            "historical_home_matches_used": int(historical_venue_priors.get(key, {}).get("home_matches", 0) or 0),
            "historical_away_matches_used": int(historical_venue_priors.get(key, {}).get("away_matches", 0) or 0),
            "prediction_home_matches_used": pred_home_n,
            "prediction_away_matches_used": pred_away_n,
            "prediction_home_venue_authority": round(venue_authority(pred_home_n), 4),
            "prediction_away_venue_authority": round(venue_authority(pred_away_n), 4),
            "prediction_home_residual": round(pred_home_resid, 4),
            "prediction_away_residual": round(pred_away_resid, 4),
            **component_ratings.get(key, {}),
            "live_model_fdr": round(live_global, 4),
            "live_model_fdr_home": round(live_home_rating, 4),
            "live_model_fdr_away": round(live_away_rating, 4),
            "live_home_matches_used": live_home_n,
            "live_away_matches_used": live_away_n,
            "prediction_matches_used": pred_n,
            "live_matches_used": live_n,
            "prediction_dynamic_weight": round(dynamic_authority(pred_n), 4),
            "live_dynamic_weight": round(dynamic_authority(live_n), 4),
        }

    return {
        "schema_version": 4,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_gameweek": int(target_gw),
        "anti_leakage_rule": "prediction_model_fdr uses completed fixtures with event < target_gameweek only; market inputs must come from archived snapshots saved before kickoff",
        "completed_result_source": result_source,
        "completed_fixture_count": len(history_rows),
        "config": {
            "effective_rating_min": RATING_MIN,
            "effective_rating_max": RATING_MAX,
            "internal_rating_min": INTERNAL_RATING_MIN,
            "internal_rating_max": INTERNAL_RATING_MAX,
            "result_surprise_weight": RESULT_SURPRISE_WEIGHT,
            "margin_surprise_weight": MARGIN_SURPRISE_WEIGHT,
            "margin_surprise_scale": MARGIN_SURPRISE_SCALE,
            "dynamic_weight_match_1": DYNAMIC_WEIGHT_MATCH_1,
            "dynamic_weight_match_5": DYNAMIC_WEIGHT_MATCH_5,
            "dynamic_weight_match_10": DYNAMIC_WEIGHT_MATCH_10,
            "dynamic_weight_match_20": DYNAMIC_WEIGHT_MATCH_20,
            "dynamic_weight_max": DYNAMIC_WEIGHT_MAX,
            "venue_residual_share": VENUE_RESIDUAL_SHARE,
            "venue_residual_max": VENUE_RESIDUAL_MAX,
            "venue_authority_match_1": VENUE_AUTHORITY_MATCH_1,
            "venue_authority_match_3": VENUE_AUTHORITY_MATCH_3,
            "venue_authority_match_5": VENUE_AUTHORITY_MATCH_5,
            "venue_authority_max": VENUE_AUTHORITY_MAX,
            "venue_layer_active": bool(venue_validation.get("active", False)),
            "historical_venue_prior_file": HISTORICAL_MATCHES_FILE,
            "historical_venue_prior_team_count": len(historical_venue_priors),
            "venue_validation": venue_validation,
            "model_prior_reliability": MODEL_PRIOR_RELIABILITY,
            "attack_defence_components_active": True,
            "attack_defence_component_meta": component_meta,
        },
        "teams": teams,
        "prediction_updates": prediction_updates,
        "live_updates": live_updates,
    }


def load_dynamic_team_ratings(path: str = OUTPUT_FILE) -> dict:
    payload = load_json(path, {})
    return payload if isinstance(payload, dict) else {}


def get_team_rating(
    team_name: str,
    payload: dict,
    *,
    use_live: bool = False,
    venue: str | None = None,
) -> tuple[float | None, int, float]:
    teams = payload.get("teams", {}) if isinstance(payload, dict) else {}
    entry = teams.get(normalize_team_name(team_name), {}) if isinstance(teams, dict) else {}
    if not isinstance(entry, dict) or not entry:
        return None, 0, 0.0

    venue_key = str(venue or "").strip().lower()
    if venue_key not in {"home", "away"}:
        venue_key = ""

    # Venue ratings combine a historical team-specific venue prior with the
    # current-season residual. The causal replay gate remains as a safety check.
    metadata = payload.get("config", {}) if isinstance(payload, dict) else {}
    if venue_key and not bool(metadata.get("venue_layer_active", False)):
        venue_key = ""

    if use_live:
        field = f"live_model_fdr_{venue_key}" if venue_key else "live_model_fdr"
        rating = safe_float(entry.get(field), safe_float(entry.get("live_model_fdr")))
        matches = int(entry.get("live_matches_used", 0) or 0)
        weight = safe_float(entry.get("live_dynamic_weight"), 0.0) or 0.0
    else:
        field = f"prediction_model_fdr_{venue_key}" if venue_key else "prediction_model_fdr"
        rating = safe_float(entry.get(field), safe_float(entry.get("prediction_model_fdr")))
        matches = int(entry.get("prediction_matches_used", 0) or 0)
        weight = safe_float(entry.get("prediction_dynamic_weight"), 0.0) or 0.0

    return rating, matches, clamp(weight, 0.0, DYNAMIC_WEIGHT_MAX)



def get_team_component_rating(
    team_name: str,
    payload: dict,
    component: str,
    *,
    venue: str | None = None,
) -> tuple[float | None, int]:
    """Return prediction-safe attack or defence component rating (1-5)."""
    comp = str(component or "").strip().lower()
    if comp not in {"attack", "defence"}:
        return None, 0
    teams = payload.get("teams", {}) if isinstance(payload, dict) else {}
    entry = teams.get(normalize_team_name(team_name), {}) if isinstance(teams, dict) else {}
    if not isinstance(entry, dict) or not entry:
        return None, 0
    venue_key = str(venue or "").strip().lower()
    if venue_key not in {"home", "away"}:
        venue_key = ""
    field = f"{comp}_component_fdr_{venue_key}" if venue_key else f"{comp}_component_fdr"
    rating = safe_float(entry.get(field), safe_float(entry.get(f"{comp}_component_fdr")))
    nfield = f"component_{venue_key}_matches_used" if venue_key else "component_matches_used"
    matches = int(entry.get(nfield, entry.get("component_matches_used", 0)) or 0)
    return rating, matches


def effective_component_fdr(
    official_fdr: float,
    strength_team_name: str,
    payload: dict,
    component: str,
    *,
    venue: str | None = None,
) -> tuple[float, float, int, float]:
    """Blend overall official FDR prior with attack/defence-specific evidence.

    Component evidence is intentionally bounded below the global Dynamic-FDR
    authority early in the season. At six matches it receives roughly 35%
    authority; it can rise gradually but never dominate the official prior.
    """
    official = clamp(safe_float(official_fdr, NEUTRAL_RATING) or NEUTRAL_RATING, RATING_MIN, RATING_MAX)
    rating, matches = get_team_component_rating(strength_team_name, payload, component, venue=venue)
    if rating is None or matches <= 0:
        return official, official, 0, 0.0
    # 0.70 * n/(n+6): n=6 => 0.35; n=12 => 0.467; asymptote 0.70.
    weight = min(0.55, 0.70 * (float(matches) / (float(matches) + 6.0)))
    blended = (1.0 - weight) * official + weight * clamp(rating, 1.0, 5.0)
    return clamp(blended, 1.0, 5.0), clamp(rating, 1.0, 5.0), matches, weight

def effective_fdr(
    official_fdr: float,
    strength_team_name: str,
    payload: dict,
    *,
    use_live: bool = False,
    venue: str | None = None,
) -> tuple[float, float, int, float]:
    """Blend official FPL fixture difficulty with prediction-safe team strength.

    `venue` refers to the venue of `strength_team_name` in the fixture.  When
    available, a heavily-shrunk home/away residual is used on top of the global
    team rating.  Omitting `venue` preserves the legacy global behavior.
    """
    official = clamp(
        safe_float(official_fdr, NEUTRAL_RATING) or NEUTRAL_RATING,
        RATING_MIN, RATING_MAX
    )
    model_rating, matches, weight = get_team_rating(
        strength_team_name, payload, use_live=use_live, venue=venue
    )
    if model_rating is None or matches <= 0 or weight <= 0:
        return official, official, 0, 0.0

    model_rating = clamp(model_rating, INTERNAL_RATING_MIN, INTERNAL_RATING_MAX)
    blended = (1.0 - weight) * official + weight * model_rating
    return clamp(blended, RATING_MIN, RATING_MAX), model_rating, matches, weight


def main(*,local_only=False) -> None:
    payload = build_rating_payload(local_only=local_only)
    _atomic_write_json(OUTPUT_FILE, payload, indent=2, ensure_ascii=False)

    teams = payload.get("teams", {})
    target_gw = payload.get("target_gameweek")
    print("=" * 78)
    print("DYNAMIC TEAM FDR / STRENGTH")
    print(f"Target GW: {target_gw}")
    print(f"Teams: {len(teams)}")
    print("Prediction-safe ratings exclude results from the target GW itself.")
    print(f"Completed result source: {payload.get('completed_result_source', 'unknown')} | fixtures: {payload.get('completed_fixture_count', 0)}")
    venue_validation = payload.get("config", {}).get("venue_validation", {})
    print(
        "Venue layer gate: "
        f"active={bool(venue_validation.get('active', False))} | "
        f"legacy MSE={venue_validation.get('legacy_global_mse')} | "
        f"venue MSE={venue_validation.get('venue_candidate_mse')} | "
        f"Δ={venue_validation.get('mse_delta_candidate_minus_legacy')}"
    )
    print("=" * 78)

    updates = payload.get("prediction_updates", [])
    if updates:
        print("Prediction-safe result updates:")
        for update in updates:
            market_margin = update.get("market_expected_margin")
            margin_text = (
                f"market margin {market_margin:+.2f}"
                if isinstance(market_margin, (int, float))
                else "market margin n/a"
            )
            print(
                f"GW{update.get('gw')} {update.get('home_team')} {update.get('score')} "
                f"{update.get('away_team')} | "
                f"expectation={update.get('expectation_source')} | "
                f"snapshot={update.get('prediction_snapshot_source')} | "
                f"surprise={update.get('result_surprise', 0.0):+.3f} | "
                f"{margin_text} | "
                f"margin signal={update.get('margin_surprise_signal', 0.0):+.3f} | "
                f"delta={update.get('rating_delta_home', 0.0):+.4f}"
            )
        print("-" * 78)

    # Transparent team-strength summary: show the official venue-specific FPL
    # strength, the evidence-driven movement, and the final dynamic team FDR.
    # This is display-only and does not change any prediction calculation.
    venue_strengths = build_official_venue_strengths(load_json(FEATURES_FILE, []))
    print("TEAM FDR SUMMARY")
    print(
        "Official FPL H/A = venue-specific team strength from FPL; "
        "Prior = venue-averaged structural starting point."
    )
    print(
        "Dyn H/A = global FDR + historical venue prior + current-season residual; "
        "Effective H/A uses this venue rating when the causal replay gate is active."
    )
    print("-" * 152)
    print(
        f"{'Team':<24} {'Official FPL H/A':<20} {'Prior':>6} {'Evidence':>9} "
        f"{'n':>2} {'w':>5} {'Dyn H/A':<17} {'Effective H/A':<19} {'Live':>6}"
    )
    print("-" * 152)

    for key, entry in sorted(
        teams.items(),
        key=lambda item: item[1].get("prediction_model_fdr", 3.0),
        reverse=True,
    ):
        official = float(entry.get("official_prior_fdr", 3.0) or 3.0)
        model = float(entry.get("prediction_model_fdr", 3.0) or 3.0)
        matches = int(entry.get("prediction_matches_used", 0) or 0)
        weight = float(entry.get("prediction_dynamic_weight", 0.0) or 0.0)
        live = float(entry.get("live_model_fdr", 3.0) or 3.0)
        evidence_delta = model - official

        venue = venue_strengths.get(key, {})
        official_h = safe_float(venue.get("home"))
        official_a = safe_float(venue.get("away"))
        official_h = official if official_h is None else official_h
        official_a = official if official_a is None else official_a

        model_h = float(entry.get("prediction_model_fdr_home", model) or model)
        model_a = float(entry.get("prediction_model_fdr_away", model) or model)
        venue_active = bool(payload.get("config", {}).get("venue_layer_active", False))
        applied_h = model_h if venue_active else model
        applied_a = model_a if venue_active else model
        effective_h = clamp((1.0 - weight) * official_h + weight * applied_h, RATING_MIN, RATING_MAX)
        effective_a = clamp((1.0 - weight) * official_a + weight * applied_a, RATING_MIN, RATING_MAX)

        print(
            f"{entry.get('team_name', 'Team'):<24} "
            f"H {official_h:.2f} / A {official_a:.2f}   "
            f"{official:>6.2f} {evidence_delta:>+9.2f} "
            f"{matches:>2d} {weight:>5.2f} "
            f"H {model_h:.2f}/A {model_a:.2f}  "
            f"H {effective_h:.2f} / A {effective_a:.2f}   {live:>6.2f}"
        )

    print("-" * 152)
    print("Evidence = Dynamic team FDR - official structural prior; positive means stronger, negative means weaker.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-only',action='store_true',help='Use archived results; never call the FPL API')
    main(local_only=parser.parse_args().local_only)
