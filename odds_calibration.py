"""Fetch and normalize bookmaker market data for fixture prediction.

The module builds market inputs such as 1X2 probabilities, totals and Asian
spread information. Credentials are read from ODDS_API_KEY in the environment.

Market data preparation lives here; final fixture blending and exact-score
prediction remain in predict_fixtures.py."""

import os
import json
import time
import math
import requests
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from utils.common import safe_float

# Configuration
ODDS_API_KEY = os.getenv("ODDS_API_KEY")
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds/"
CACHE_FILE = "odds_cache.json"
OUTPUT_FILE = "market_odds.json"
CACHE_TTL_SECONDS = 6 * 3600  # 6 Hours local cache TTL
CACHE_SCHEMA_VERSION = 4

DEFAULT_TOTAL_XG = 2.65
MIN_TOTAL_XG = 0.50
MAX_TOTAL_XG = 6.50
MAX_POISSON_GOALS = 12


# Multi-region market consensus configuration.
# Requesting regions instead of a single bookmaker lets the API return multiple
# books. We then keep a curated set of established/high-usage bookmakers when
# available and build a robust consensus across them.
DEFAULT_REGIONS = "uk,eu,us"

# Preferred bookmaker keys/titles. Availability varies by region/event, so this
# is a preference list rather than a hard requirement.
# Regional anchor books. These are always prioritised when the API returns them.
# Odds API keys verified against the provider's bookmaker list:
#   EU -> onexbet (1xBet)
#   UK -> skybet   (Sky Bet)
#   US -> fanduel, draftkings, betmgm
REGIONAL_ANCHOR_BOOKMAKERS = [
    "onexbet",
    "skybet",
    "fanduel",
    "draftkings",
    "betmgm",
]

PREFERRED_BOOKMAKERS = [
    "onexbet",
    "skybet",
    "fanduel",
    "draftkings",
    "betmgm",
    "pinnacle",
    "betfair",
    "betfair_ex_uk",
    "betfair_ex_eu",
    "williamhill",
    "william_hill",
    "bet365",
    "ladbrokes_uk",
    "coral",
    "unibet_uk",
    "unibet_eu",
    "betvictor",
    "marathonbet",
    "bovada",
    "betrivers",
    "pointsbetus",
    "caesars",
]

MIN_BOOKMAKERS_FOR_CONSENSUS = 3
MAX_BOOKMAKERS_PER_EVENT = 12


def normalize_probs(values):
    arr = np.array(values, dtype=float)
    arr = np.clip(arr, 0.0, None)
    total = arr.sum()
    if total <= 0:
        return np.ones(len(arr), dtype=float) / max(1, len(arr))
    return arr / total


def asian_line_components(line):
    """
    Split an Asian quarter line into the two half-lines used for settlement.

    Examples:
        2.75  -> (2.5, 3.0)
        2.25  -> (2.0, 2.5)
        -0.25 -> (-0.5, 0.0)
        -0.75 -> (-1.0, -0.5)
        3.0   -> (3.0, 3.0)
    """
    line = float(line)
    doubled = line * 2.0
    low = math.floor(doubled + 1e-9) / 2.0
    high = math.ceil(doubled - 1e-9) / 2.0
    return low, high


def asian_single_line_profit(metric, line, odds, side):
    """
    Net profit for a one-unit Asian bet on one non-quarter component.

    metric:
      totals -> total goals
      spread -> goal margin from the selected team's perspective

    side:
      'over' / 'under' for totals
      'team' for an Asian handicap, where metric + line is evaluated
    """
    if side == "over":
        result = metric - line
    elif side == "under":
        result = line - metric
    else:  # team handicap
        result = metric + line

    if result > 1e-9:
        return odds - 1.0
    if result < -1e-9:
        return -1.0
    return 0.0


def asian_bet_profit(metric, line, odds, side):
    """Quarter-line aware Asian bet profit for one unit total stake."""
    lo, hi = asian_line_components(line)
    return 0.5 * (
        asian_single_line_profit(metric, lo, odds, side)
        + asian_single_line_profit(metric, hi, odds, side)
    )


def fair_two_way_odds(price_a, price_b):
    """
    Remove the two-way bookmaker overround while preserving the quoted price
    relationship. Returns fair decimal odds for both sides.
    """
    price_a = safe_float(price_a)
    price_b = safe_float(price_b)
    if not price_a or not price_b or price_a <= 1.0 or price_b <= 1.0:
        return None, None

    raw_a = 1.0 / price_a
    raw_b = 1.0 / price_b
    margin = raw_a + raw_b
    if margin <= 0:
        return None, None

    p_a = raw_a / margin
    p_b = raw_b / margin
    return 1.0 / p_a, 1.0 / p_b


def poisson_total_expected_profit(lam_total, line, odds, side):
    max_goals = max(MAX_POISSON_GOALS, int(math.ceil(lam_total + 8.0)))
    expected = 0.0
    for goals in range(max_goals + 1):
        prob = poisson.pmf(goals, lam_total)
        expected += prob * asian_bet_profit(goals, line, odds, side)
    return expected


def choose_main_totals_pair(ou_outcomes):
    """
    Choose the bookmaker's main total line when multiple lines are available.
    Preference is given to a complete Over/Under pair with prices closest to
    an even market, which is normally the primary total.
    """
    grouped = {}
    for item in ou_outcomes or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip().lower()
        point = safe_float(item.get("point"))
        price = safe_float(item.get("price"))
        if name not in {"over", "under"} or point is None or price is None or price <= 1.0:
            continue
        grouped.setdefault(point, {})[name] = price

    candidates = []
    for point, prices in grouped.items():
        if "over" not in prices or "under" not in prices:
            continue
        balance = abs(math.log(prices["over"] / prices["under"]))
        candidates.append((balance, abs(point - DEFAULT_TOTAL_XG), point, prices))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x[0], x[1]))
    _, _, point, prices = candidates[0]
    return {
        "point": point,
        "over_price": prices["over"],
        "under_price": prices["under"],
    }


def infer_total_xg_from_asian_market(ou_outcomes, fallback=DEFAULT_TOTAL_XG):
    """
    Infer total expected goals from ANY common Asian total line (2.0, 2.25,
    2.5, 2.75, 3.0, 3.25, ...), including pushes and quarter-line splits.

    We de-vig the quoted Over/Under pair, then find the Poisson mean that makes
    both fair Asian bets as close to zero expected profit as possible.
    """
    main = choose_main_totals_pair(ou_outcomes)
    if main is None:
        return fallback, None, "fallback_league_average"

    line = main["point"]
    fair_over, fair_under = fair_two_way_odds(
        main["over_price"],
        main["under_price"],
    )
    if fair_over is None or fair_under is None:
        return fallback, line, "fallback_league_average"

    def objective(lam):
        ev_over = poisson_total_expected_profit(lam, line, fair_over, "over")
        ev_under = poisson_total_expected_profit(lam, line, fair_under, "under")
        return ev_over * ev_over + ev_under * ev_under

    result = minimize_scalar(
        objective,
        bounds=(MIN_TOTAL_XG, MAX_TOTAL_XG),
        method="bounded",
        options={"xatol": 1e-6},
    )

    if not result.success or not math.isfinite(result.x):
        return fallback, line, "fallback_league_average"

    return float(result.x), line, "asian_total_fit"


def poisson_1x2_probs(lam_h, lam_a):
    max_goals = max(
        MAX_POISSON_GOALS,
        int(math.ceil(max(lam_h, lam_a) + 8.0)),
    )
    home = draw = away = 0.0
    for hg in range(max_goals + 1):
        ph = poisson.pmf(hg, lam_h)
        for ag in range(max_goals + 1):
            p = ph * poisson.pmf(ag, lam_a)
            if hg > ag:
                home += p
            elif hg == ag:
                draw += p
            else:
                away += p

    probs = normalize_probs([home, draw, away])
    return float(probs[0]), float(probs[1]), float(probs[2])


def expected_handicap_profit(lam_h, lam_a, selected_side, line, odds):
    """Expected profit of a fair Asian handicap price under Poisson scores."""
    max_goals = max(
        MAX_POISSON_GOALS,
        int(math.ceil(max(lam_h, lam_a) + 8.0)),
    )
    expected = 0.0

    for hg in range(max_goals + 1):
        ph = poisson.pmf(hg, lam_h)
        for ag in range(max_goals + 1):
            p = ph * poisson.pmf(ag, lam_a)
            margin = (hg - ag) if selected_side == "home" else (ag - hg)
            expected += p * asian_bet_profit(margin, line, odds, "team")

    return expected


def extract_spread_pair(spreads_data, home_team, away_team):
    home_entry = None
    away_entry = None

    for item in spreads_data or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        point = safe_float(item.get("point"))
        price = safe_float(item.get("price"))
        if point is None or price is None or price <= 1.0:
            continue
        if name == home_team:
            home_entry = {"point": point, "price": price}
        elif name == away_team:
            away_entry = {"point": point, "price": price}

    if home_entry and away_entry:
        fair_h, fair_a = fair_two_way_odds(home_entry["price"], away_entry["price"])
        if fair_h is not None and fair_a is not None:
            home_entry["fair_price"] = fair_h
            away_entry["fair_price"] = fair_a
            return home_entry, away_entry

    return None, None


def fit_market_team_lambdas(
    total_xg,
    p_home,
    p_draw,
    p_away,
    spreads_data,
    home_team,
    away_team,
):
    """
    Split the market total into home/away Poisson means by fitting the 1X2
    distribution and, when available, the Asian handicap market.

    The total is fixed to the independently inferred Asian-total xG, so the
    optimization only determines the goal share between the two teams.
    """
    total_xg = max(0.20, float(total_xg))
    target = normalize_probs([p_home, p_draw, p_away])
    home_spread, away_spread = extract_spread_pair(
        spreads_data,
        home_team,
        away_team,
    )

    lower = 0.05
    upper = max(lower + 1e-6, total_xg - 0.05)

    def objective(lam_h):
        lam_a = max(0.05, total_xg - lam_h)
        model_h, model_d, model_a = poisson_1x2_probs(lam_h, lam_a)

        # 1X2 is the primary split signal.
        loss = (
            5.0 * (model_h - target[0]) ** 2
            + 4.0 * (model_d - target[1]) ** 2
            + 5.0 * (model_a - target[2]) ** 2
        )

        # Asian handicap adds direct information about expected margin.
        if home_spread and away_spread:
            ev_h = expected_handicap_profit(
                lam_h,
                lam_a,
                "home",
                home_spread["point"],
                home_spread["fair_price"],
            )
            ev_a = expected_handicap_profit(
                lam_h,
                lam_a,
                "away",
                away_spread["point"],
                away_spread["fair_price"],
            )
            loss += 0.35 * (ev_h * ev_h + ev_a * ev_a)

        return loss

    result = minimize_scalar(
        objective,
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1e-6},
    )

    if not result.success or not math.isfinite(result.x):
        # Safe 1X2-based fallback, preserving the previous intuition.
        ratio = float(target[0] + 0.5 * target[1])
        lam_h = max(0.05, total_xg * ratio)
        lam_a = max(0.05, total_xg - lam_h)
        return lam_h, lam_a, "1x2_ratio_fallback"

    lam_h = max(0.05, float(result.x))
    lam_a = max(0.05, total_xg - lam_h)
    return lam_h, lam_a, "joint_1x2_spread_fit"



def devig_three_way_odds(home_price, draw_price, away_price):
    """Convert one bookmaker's 1X2 prices into fair probabilities."""
    h = safe_float(home_price)
    d = safe_float(draw_price)
    a = safe_float(away_price)
    if not h or not d or not a or min(h, d, a) <= 1.0:
        return None

    probs = normalize_probs([1.0 / h, 1.0 / d, 1.0 / a])
    return float(probs[0]), float(probs[1]), float(probs[2])


def robust_median(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.median(vals))


def bookmaker_preference_rank(bookmaker):
    """
    Rank preferred/reliable books ahead of generic books without requiring any
    one specific provider. Unknown books remain usable as fallback evidence.
    """
    key = str(bookmaker.get("key", "") or "").strip().lower()
    title = str(bookmaker.get("title", "") or "").strip().lower()

    for rank, preferred in enumerate(PREFERRED_BOOKMAKERS):
        p = preferred.lower()
        if key == p or title == p or p in key or p in title:
            return rank

    return len(PREFERRED_BOOKMAKERS) + 100


def choose_bookmakers(bookmakers):
    """
    Select bookmakers for consensus while guaranteeing that our regional anchor
    books are included whenever The Odds API actually returns them for the event.

    Priority:
      EU: 1xBet (key: onexbet)
      UK: Sky Bet (key: skybet)
      US: FanDuel, DraftKings, BetMGM

    We cannot force a bookmaker to publish a particular EPL market. If an anchor
    is absent from the API response for a fixture, the model falls back to the
    remaining preferred/high-quality books rather than dropping the fixture.
    """
    usable = [b for b in (bookmakers or []) if isinstance(b, dict)]
    if not usable:
        return []

    by_key = {
        str(b.get("key", "") or "").strip().lower(): b
        for b in usable
        if str(b.get("key", "") or "").strip()
    }

    selected = []
    selected_keys = set()

    # First include regional anchors whenever they are actually returned.
    for anchor_key in REGIONAL_ANCHOR_BOOKMAKERS:
        bm = by_key.get(anchor_key)
        if bm is not None and anchor_key not in selected_keys:
            selected.append(bm)
            selected_keys.add(anchor_key)

    # Then fill remaining slots using the broader preference ranking.
    ranked = sorted(
        usable,
        key=lambda b: (
            bookmaker_preference_rank(b),
            str(b.get("last_update", "")),
        )
    )

    for bm in ranked:
        key = str(bm.get("key", "") or "").strip().lower()
        if key in selected_keys:
            continue
        selected.append(bm)
        if key:
            selected_keys.add(key)
        if len(selected) >= MAX_BOOKMAKERS_PER_EVENT:
            break

    return selected[:MAX_BOOKMAKERS_PER_EVENT]


def extract_market(bookmaker, key):
    markets = bookmaker.get("markets", []) or []
    return next(
        (m for m in markets if isinstance(m, dict) and m.get("key") == key),
        None,
    )


def process_single_bookmaker(bookmaker, home_team, away_team):
    """
    Derive one bookmaker's fair 1X2 probabilities, total xG and team lambdas.
    Incomplete books are still allowed to contribute to 1X2 consensus, while
    only books with valid totals can contribute to total/lambda consensus.
    """
    h2h_market = extract_market(bookmaker, "h2h")
    if not h2h_market:
        return None

    odds_dict = {
        out.get("name"): out.get("price")
        for out in h2h_market.get("outcomes", [])
        if isinstance(out, dict)
    }

    fair_1x2 = devig_three_way_odds(
        odds_dict.get(home_team),
        odds_dict.get("Draw"),
        odds_dict.get(away_team),
    )
    if fair_1x2 is None:
        return None

    p_h, p_d, p_a = fair_1x2

    totals_market = extract_market(bookmaker, "totals")
    spreads_market = extract_market(bookmaker, "spreads")

    totals_lines = []
    ou_outcomes = []
    if totals_market:
        ou_outcomes = totals_market.get("outcomes", []) or []
        totals_lines = [
            {
                "name": o.get("name"),
                "point": o.get("point"),
                "price": o.get("price"),
            }
            for o in ou_outcomes
            if isinstance(o, dict)
        ]

    spreads_lines = []
    if spreads_market:
        spreads_lines = [
            {
                "name": o.get("name"),
                "point": o.get("point"),
                "price": o.get("price"),
            }
            for o in (spreads_market.get("outcomes", []) or [])
            if isinstance(o, dict)
        ]

    total_xg, total_line, total_method = infer_total_xg_from_asian_market(
        ou_outcomes,
        fallback=DEFAULT_TOTAL_XG,
    )

    # Do not let a missing totals market masquerade as real evidence.
    has_real_total = total_method != "fallback_league_average"

    lam_h = lam_a = None
    lambda_method = None
    if has_real_total:
        lam_h, lam_a, lambda_method = fit_market_team_lambdas(
            total_xg,
            p_h,
            p_d,
            p_a,
            spreads_lines,
            home_team,
            away_team,
        )

    return {
        "key": bookmaker.get("key", ""),
        "title": bookmaker.get("title", bookmaker.get("key", "")),
        "last_update": bookmaker.get("last_update", ""),
        "h2h_last_update": h2h_market.get("last_update"),
        "totals_last_update": totals_market.get("last_update") if totals_market else None,
        "spreads_last_update": spreads_market.get("last_update") if spreads_market else None,
        "p_home": p_h,
        "p_draw": p_d,
        "p_away": p_a,
        "total_xg": float(total_xg) if has_real_total else None,
        "total_line": total_line,
        "total_method": total_method,
        "lam_h": float(lam_h) if lam_h is not None else None,
        "lam_a": float(lam_a) if lam_a is not None else None,
        "lambda_method": lambda_method,
        "raw_h2h_odds": odds_dict,
        "totals_lines": totals_lines,
        "spreads_lines": spreads_lines,
    }


def build_consensus_for_event(bookmaker_records):
    """
    Robust consensus:
      - median of de-vigged 1X2 probabilities
      - median of bookmaker-implied total xG
      - median of per-book fitted home/away lambdas
    Also reports dispersion so downstream confidence can later account for
    bookmaker disagreement.
    """
    records = [r for r in bookmaker_records if isinstance(r, dict)]
    if not records:
        return None

    p_h = robust_median([r.get("p_home") for r in records])
    p_d = robust_median([r.get("p_draw") for r in records])
    p_a = robust_median([r.get("p_away") for r in records])
    if None in (p_h, p_d, p_a):
        return None

    p_h, p_d, p_a = normalize_probs([p_h, p_d, p_a])

    total_values = [r["total_xg"] for r in records if r.get("total_xg") is not None]
    lam_h_values = [r["lam_h"] for r in records if r.get("lam_h") is not None]
    lam_a_values = [r["lam_a"] for r in records if r.get("lam_a") is not None]

    if total_values:
        market_total_xg = robust_median(total_values)
        market_total_method = "multi_bookmaker_median"
    else:
        market_total_xg = DEFAULT_TOTAL_XG
        market_total_method = "fallback_league_average"

    if lam_h_values and lam_a_values:
        market_lam_h = robust_median(lam_h_values)
        market_lam_a = robust_median(lam_a_values)
        market_lambda_method = "multi_bookmaker_median"
    else:
        # Safe fallback preserving the previous interpretation.
        ratio = float(p_h + 0.5 * p_d)
        market_lam_h = max(0.05, market_total_xg * ratio)
        market_lam_a = max(0.05, market_total_xg - market_lam_h)
        market_lambda_method = "consensus_1x2_ratio_fallback"

    total_std = float(np.std(total_values)) if len(total_values) >= 2 else 0.0
    lam_h_std = float(np.std(lam_h_values)) if len(lam_h_values) >= 2 else 0.0
    lam_a_std = float(np.std(lam_a_values)) if len(lam_a_values) >= 2 else 0.0

    return {
        "market_lam_h": round(float(market_lam_h), 3),
        "market_lam_a": round(float(market_lam_a), 3),
        "market_total_xg": round(float(market_total_xg), 3),
        "market_total_line": robust_median(
            [r.get("total_line") for r in records if r.get("total_line") is not None]
        ),
        "market_total_method": market_total_method,
        "market_lambda_method": market_lambda_method,
        "p_home_win": round(float(p_h) * 100, 1),
        "p_draw": round(float(p_d) * 100, 1),
        "p_away_win": round(float(p_a) * 100, 1),
        "bookmaker_count": len(records),
        "bookmakers_used": [r.get("title", r.get("key", "")) for r in records],
        "market_total_xg_std": round(total_std, 3),
        "market_lam_h_std": round(lam_h_std, 3),
        "market_lam_a_std": round(lam_a_std, 3),
        "bookmaker_breakdown": records,
        # Backwards-compatible placeholders expected by existing downstream code.
        "raw_h2h_odds": {},
        "totals_lines": [],
        "spreads_lines": [],
        "btts_odds": {},
        "bookmaker_used": "Multi-bookmaker consensus",
        "last_update": max(
            [str(r.get("last_update", "")) for r in records] or [""]
        ),
    }

def fetch_market_implied_xg(
    api_key=ODDS_API_KEY,
    regions=DEFAULT_REGIONS,
    force_refresh=False,
):
    """
    Fetch live 1X2, Asian spread and Asian total markets from UK/EU/US and build
    a robust multi-bookmaker consensus with local caching.

    The API returns multiple books for the requested regions. We prefer a curated
    list of established/high-usage bookmakers, but do not require any single
    bookmaker to be present for a fixture.
    """
    # --- 1. Check Local Cache First ---
    if not force_refresh and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            cached_time = cache_data.get("timestamp", 0)
            cached_schema = int(cache_data.get("schema_version", 1) or 1)

            if (
                cached_schema >= CACHE_SCHEMA_VERSION
                and time.time() - cached_time < CACHE_TTL_SECONDS
            ):
                minutes_old = int((time.time() - cached_time) / 60)
                print(
                    f"[Odds Engine] Loaded cached market odds ({minutes_old}m old). "
                    "0 API credits used."
                )
                return {
                    tuple(item["pair"]): item["data"]
                    for item in cache_data.get("records", [])
                }

            if cached_schema < CACHE_SCHEMA_VERSION:
                print(
                    "[Odds Engine] Existing cache uses the old calibration schema; "
                    "refreshing once to build multi-bookmaker consensus."
                )
        except Exception as e:
            print(f"[Warning] Failed to read cache: {e}")

    # Keep credentials outside source code. This check is deliberately after
    # the valid-cache path so a fresh cache can still be reused without an API key.
    if not api_key:
        print(
            "[Odds Engine] ODDS_API_KEY is not set. "
            "Set it as an environment variable, or use --skip-odds "
            "to reuse an existing market_odds.json."
        )
        return {}

    # --- 2. Request three regions and all required markets ---
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal",
    }

    region_count = len([r for r in str(regions).split(",") if r.strip()])
    market_count = 3
    estimated_cost = region_count * market_count

    print(
        "[Odds Engine] Calling live Odds-API endpoint for "
        f"{regions} | h2h,spreads,totals "
        f"(estimated cost: {estimated_cost} credits)..."
    )

    try:
        response = requests.get(ODDS_API_URL, params=params, timeout=15)
    except Exception as e:
        print(f"[Error] Failed to connect to Odds-API: {e}")
        return {}

    remaining_requests = response.headers.get("x-requests-remaining")
    used_requests = response.headers.get("x-requests-used")
    last_request_cost = response.headers.get("x-requests-last")

    print(
        "[API Quota Status] "
        f"Last request: {last_request_cost if last_request_cost is not None else 'N/A'} | "
        f"Used: {used_requests if used_requests is not None else 'N/A'} | "
        f"Remaining: {remaining_requests if remaining_requests is not None else 'N/A'}"
    )

    if response.status_code != 200:
        print(
            f"[Warning] Odds-API call failed with status "
            f"{response.status_code}: {response.text}"
        )
        return {}

    events = response.json()
    market_xg_map = {}
    cache_records = []

    for event in events:
        h_team_raw = event.get("home_team", "")
        a_team_raw = event.get("away_team", "")

        selected_books = choose_bookmakers(event.get("bookmakers", []))
        if not selected_books:
            continue

        records = []
        for bm in selected_books:
            record = process_single_bookmaker(
                bm,
                h_team_raw,
                a_team_raw,
            )
            if record is not None:
                records.append(record)

        if not records:
            continue

        consensus = build_consensus_for_event(records)
        if consensus is None:
            continue

        # Surface whether consensus depth is strong or thin.
        consensus["consensus_quality"] = (
            "strong"
            if len(records) >= 5
            else ("usable" if len(records) >= MIN_BOOKMAKERS_FOR_CONSENSUS else "thin")
        )

        record_keys = {
            str(r.get("key", "") or "").strip().lower()
            for r in records
        }
        consensus["regional_anchor_usage"] = {
            "eu_1xbet": "onexbet" in record_keys,
            "uk_skybet": "skybet" in record_keys,
            "us_fanduel": "fanduel" in record_keys,
            "us_draftkings": "draftkings" in record_keys,
            "us_betmgm": "betmgm" in record_keys,
        }

        pair_key = (h_team_raw, a_team_raw)
        market_xg_map[pair_key] = consensus
        cache_records.append(
            {
                "pair": list(pair_key),
                "data": consensus,
            }
        )

        anchor_names = []
        usage = consensus.get("regional_anchor_usage", {})
        if usage.get("eu_1xbet"):
            anchor_names.append("1xBet(EU)")
        if usage.get("uk_skybet"):
            anchor_names.append("Sky Bet(UK)")
        if usage.get("us_fanduel"):
            anchor_names.append("FanDuel(US)")
        if usage.get("us_draftkings"):
            anchor_names.append("DraftKings(US)")
        if usage.get("us_betmgm"):
            anchor_names.append("BetMGM(US)")

        anchor_text = ", ".join(anchor_names) if anchor_names else "no regional anchors available"

        print(
            f"[Market Consensus] {h_team_raw} vs {a_team_raw}: "
            f"{len(records)} books | "
            f"xG {consensus['market_lam_h']:.2f}-{consensus['market_lam_a']:.2f} | "
            f"Total {consensus['market_total_xg']:.2f} | "
            f"Anchors: {anchor_text}"
        )

    # --- 3. Update Internal Cache File ---
    try:
        cache_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "timestamp": time.time(),
            "regions": regions,
            "records": cache_records,
        }
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_payload, f, indent=2)
    except Exception as e:
        print(f"[Warning] Failed to write cache: {e}")

    return market_xg_map

def export_market_odds_json():
    """Fetch market data and write market_odds.json."""
    market_data = fetch_market_implied_xg()
    if not market_data:
        print("[Odds Engine] No market data exported.")
        return

    json_export = [
        {
            "home_team": h,
            "away_team": a,
            **metrics,
        }
        for (h, a), metrics in market_data.items()
    ]

    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(json_export, f, indent=2)
        print(
            f"[Odds Engine] Successfully saved {len(json_export)} "
            f"multi-market records to '{OUTPUT_FILE}'."
        )
    except Exception as e:
        print(f"[Error] Failed to write '{OUTPUT_FILE}': {e}")


if __name__ == "__main__":
    export_market_odds_json()
