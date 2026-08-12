import os
import json
import time
import requests
import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

# Configuration
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "3fc339ae4287cb28593278281d38be62")
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds/"
CACHE_FILE = "odds_cache.json"
OUTPUT_FILE = "market_odds.json"
CACHE_TTL_SECONDS = 6 * 3600  # 6 Hours local cache TTL


def impl_total_goals(p_under_2_5):
    """
    Finds total expected goals (T) such that Poisson P(X <= 2) equals p_under_2_5.
    """
    def target(T):
        return poisson.cdf(2, T) - p_under_2_5

    try:
        return brentq(target, 0.5, 6.0)
    except ValueError:
        return 2.65  # Fallback to standard Premier League goal average


def fetch_market_implied_xg(
    api_key=ODDS_API_KEY, 
    region="uk", 
    bookmaker="pinnacle", 
    force_refresh=False
):
    """
    Fetches live comprehensive markets (1X2, spreads, totals) with local disk-caching.
    Preserves all raw bookmaker data structures while computing implied metrics.
    """
    # --- 1. Check Local Cache First ---
    if not force_refresh and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            cached_time = cache_data.get("timestamp", 0)
            if time.time() - cached_time < CACHE_TTL_SECONDS:
                minutes_old = int((time.time() - cached_time) / 60)
                print(f"[Odds Engine] Loaded cached market odds ({minutes_old}m old). 0 API credits used.")
                return {tuple(item["pair"]): item["data"] for item in cache_data.get("records", [])}
        except Exception as e:
            print(f"[Warning] Failed to read cache: {e}")

    # --- 2. Request Core Supported Markets ---
    params = {
        "apiKey": api_key,
        "regions": region,
        "bookmakers": bookmaker,
        "markets": "h2h,spreads,totals",  # Removed 'btts' to fix 422 INVALID_MARKET
        "oddsFormat": "decimal",
    }

    print("[Odds Engine] Calling live Odds-API endpoint for all markets (1 Credit spent)...")
    try:
        response = requests.get(ODDS_API_URL, params=params, timeout=10)
    except Exception as e:
        print(f"[Error] Failed to connect to Odds-API: {e}")
        return {}

    remaining_requests = response.headers.get("x-requests-remaining")
    used_requests = response.headers.get("x-requests-used")
    if remaining_requests:
        print(f"[API Quota Status] Used: {used_requests} | Remaining: {remaining_requests}")

    if response.status_code != 200:
        print(f"[Warning] Odds-API call failed with status {response.status_code}: {response.text}")
        return {}

    events = response.json()
    market_xg_map = {}
    cache_records = []

    for event in events:
        h_team_raw = event.get("home_team", "")
        a_team_raw = event.get("away_team", "")

        bookmakers = event.get("bookmakers", [])
        bm = bookmakers[0] if bookmakers else None
        if not bm:
            continue

        markets_list = bm.get("markets", [])
        
        h2h_market = next((m for m in markets_list if m["key"] == "h2h"), None)
        totals_market = next((m for m in markets_list if m["key"] == "totals"), None)
        spreads_market = next((m for m in markets_list if m["key"] == "spreads"), None)

        if not h2h_market:
            continue

        # Extract 1X2 Odds & Juice Removal
        odds_dict = {out["name"]: out["price"] for out in h2h_market.get("outcomes", [])}
        o_home = odds_dict.get(h_team_raw)
        o_away = odds_dict.get(a_team_raw)
        o_draw = odds_dict.get("Draw")

        p_h, p_d, p_a = 0.333, 0.333, 0.333
        if o_home and o_away and o_draw:
            raw_p_h, raw_p_d, raw_p_a = 1.0 / o_home, 1.0 / o_draw, 1.0 / o_away
            margin = raw_p_h + raw_p_d + raw_p_a
            p_h, p_d, p_a = raw_p_h / margin, raw_p_d / margin, raw_p_a / margin

        # Extract Totals (Over/Under lines)
        total_xg = 2.65
        all_totals_lines = []
        if totals_market:
            ou_outcomes = totals_market.get("outcomes", [])
            for o in ou_outcomes:
                all_totals_lines.append({
                    "name": o.get("name"),
                    "point": o.get("point"),
                    "price": o.get("price")
                })
            u25_price = next((o["price"] for o in ou_outcomes if o["name"] == "Under" and o.get("point") == 2.5), None)
            o25_price = next((o["price"] for o in ou_outcomes if o["name"] == "Over" and o.get("point") == 2.5), None)
            if u25_price and o25_price:
                p_under_25 = (1.0 / u25_price) / ((1.0 / u25_price) + (1.0 / o25_price))
                total_xg = impl_total_goals(p_under_25)

        # Extract Spreads (Asian/European Handicaps)
        spreads_data = []
        if spreads_market:
            for o in spreads_market.get("outcomes", []):
                spreads_data.append({
                    "name": o.get("name"),
                    "point": o.get("point"),
                    "price": o.get("price")
                })

        home_strength_ratio = p_h + 0.5 * p_d
        lam_m_h = max(0.1, total_xg * home_strength_ratio)
        lam_m_a = max(0.1, total_xg - lam_m_h)

        # Comprehensive data payload containing all available market info
        data_payload = {
            "market_lam_h": round(lam_m_h, 3),
            "market_lam_a": round(lam_m_a, 3),
            "market_total_xg": round(total_xg, 2),
            "p_home_win": round(p_h * 100, 1),
            "p_draw": round(p_d * 100, 1),
            "p_away_win": round(p_a * 100, 1),
            "raw_h2h_odds": odds_dict,
            "totals_lines": all_totals_lines,
            "spreads_lines": spreads_data,
            "btts_odds": {},  # Default empty map
            "bookmaker_used": bm.get("title", bookmaker),
            "last_update": bm.get("last_update", "")
        }

        pair_key = (h_team_raw, a_team_raw)
        market_xg_map[pair_key] = data_payload
        cache_records.append({"pair": list(pair_key), "data": data_payload})

    # --- 3. Update Internal Cache File ---
    try:
        cache_payload = {"timestamp": time.time(), "records": cache_records}
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_payload, f, indent=2)
    except Exception as e:
        print(f"[Warning] Failed to write cache: {e}")

    return market_xg_map


def export_market_odds_json():
    """
    Executes odds fetching and writes the comprehensive multi-market JSON file.
    """
    market_data = fetch_market_implied_xg()
    if not market_data:
        print("[Odds Engine] No market data exported.")
        return

    json_export = [
        {
            "home_team": h,
            "away_team": a,
            **metrics
        }
        for (h, a), metrics in market_data.items()
    ]

    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(json_export, f, indent=2)
        print(f"[Odds Engine] Successfully saved {len(json_export)} multi-market records to '{OUTPUT_FILE}'.")
    except Exception as e:
        print(f"[Error] Failed to write '{OUTPUT_FILE}': {e}")


if __name__ == "__main__":
    export_market_odds_json()