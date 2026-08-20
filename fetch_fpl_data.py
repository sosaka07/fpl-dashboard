import json
import os
import pandas as pd
import requests
import time

def fetch_fpl_data(output_file="fpl_features.json"):
    """
    Fetches live FPL player metrics.
    - Stores immediate upcoming fixture at top-level for single-GW views (app.py).
    - Stores 'upcoming_fixtures' dictionary mapping all future GWs for multi-week models (1_team.py).
    """
    print("--- Fetching Live Data from Official FPL API ---")
    bootstrap_url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"
    
    # 1. Load existing local cache to preserve historical data if it exists
    existing_history_map = {}
    if os.path.exists(output_file):
        try:
            print(f"📂 Found existing {output_file}. Loading local historical cache...")
            with open(output_file, "r") as f:
                old_data = json.load(f)
                for item in old_data:
                    key = (item.get("web_name"), item.get("team_name"))
                    if "history_past" in item and item["history_past"]:
                        existing_history_map[key] = item["history_past"]
        except Exception as cache_err:
            print(f"⚠️ Could not load local history cache: {cache_err}. Will re-fetch if needed.")

    try:
        resp = requests.get(bootstrap_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        
        elements = data.get("elements", [])
        team_rows = data.get("teams", [])
        teams = {t["id"]: t["name"] for t in team_rows}
        team_meta = {t["id"]: t for t in team_rows}
        element_types = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

        def _mean_team_strength(field, default=1000.0):
            vals = []
            for t in team_rows:
                try:
                    v = float(t.get(field))
                    if v > 0:
                        vals.append(v)
                except (TypeError, ValueError):
                    pass
            return (sum(vals) / len(vals)) if vals else default

        league_avg_attack_home = _mean_team_strength("strength_attack_home")
        league_avg_attack_away = _mean_team_strength("strength_attack_away")
        league_avg_defence_home = _mean_team_strength("strength_defence_home")
        league_avg_defence_away = _mean_team_strength("strength_defence_away")

        # Identify next immediate Gameweek ID
        next_gw = next((event["id"] for event in data.get("events", []) if event.get("is_next")), 1)

        # 2. Build future fixture maps AND retain all-fixture context so
        # current-season player match history can be enriched with FDR.
        all_fixtures_by_gw = {}
        fixture_context_by_id = {}
        try:
            fix_resp = requests.get(fixtures_url, timeout=10)
            fix_resp.raise_for_status()
            fixtures_data = fix_resp.json()

            for f in fixtures_data:
                gw_id = f.get("event")
                fixture_id = f.get("id")
                h_team_id = f.get("team_h")
                a_team_id = f.get("team_a")

                if fixture_id is not None:
                    fixture_context_by_id[fixture_id] = f

                if not gw_id:
                    continue

                # Keep upcoming_fixtures genuinely future-only. generate_predictions
                # uses the minimum GW key as the next prediction week.
                if int(gw_id) < int(next_gw) or f.get("finished", False):
                    continue

                all_fixtures_by_gw.setdefault(gw_id, {})

                h_meta = team_meta.get(h_team_id, {})
                a_meta = team_meta.get(a_team_id, {})

                all_fixtures_by_gw[gw_id][h_team_id] = {
                    "team_display": f"{teams.get(h_team_id, 'UNKNOWN')} (H)",
                    "opponent_display": f"{teams.get(a_team_id, 'UNKNOWN')} (A)",
                    "opponent_team_id": a_team_id,
                    "team_fdr": f.get("team_h_difficulty", 3),
                    "opponent_fdr": f.get("team_a_difficulty", 3),
                    "opponent_defence_strength": a_meta.get("strength_defence_away"),
                    "opponent_attack_strength": a_meta.get("strength_attack_away"),
                    "league_avg_defence_strength": league_avg_defence_away,
                    "league_avg_attack_strength": league_avg_attack_away,
                }

                all_fixtures_by_gw[gw_id][a_team_id] = {
                    "team_display": f"{teams.get(a_team_id, 'UNKNOWN')} (A)",
                    "opponent_display": f"{teams.get(h_team_id, 'UNKNOWN')} (H)",
                    "opponent_team_id": h_team_id,
                    "team_fdr": f.get("team_a_difficulty", 3),
                    "opponent_fdr": f.get("team_h_difficulty", 3),
                    "opponent_defence_strength": h_meta.get("strength_defence_home"),
                    "opponent_attack_strength": h_meta.get("strength_attack_home"),
                    "league_avg_defence_strength": league_avg_defence_home,
                    "league_avg_attack_strength": league_avg_attack_home,
                }
        except Exception as fix_err:
            print(f"⚠️ Could not fetch fixtures: {fix_err}. Defaulting FDR values.")

        def safe_float(val, default=0.0):
            try:
                return float(val) if val is not None else default
            except (ValueError, TypeError):
                return default

        parsed_players = []
        fetched_history_count = 0
        reused_history_count = 0

        print("Processing player records, match logs, and defensive contributions...")
        
        for p in elements:
            player_id = p.get("id")
            team_id = p.get("team")
            web_name = p.get("web_name", "Unknown")
            team_name = teams.get(team_id, "UNKNOWN")

            # A. Extract Next Immediate Fixture (for app.py)
            next_fix_info = all_fixtures_by_gw.get(next_gw, {}).get(team_id, {
                "team_display": team_name,
                "opponent_display": "TBD",
                "team_fdr": 3,
                "opponent_fdr": 3
            })

            # B. Extract Multi-Gameweek Schedule (for 1_team.py predictions)
            player_upcoming_fixtures = {}
            for gw_id, team_map in all_fixtures_by_gw.items():
                if team_id in team_map:
                    player_upcoming_fixtures[f"GW{gw_id}"] = team_map[team_id]

            # C. Past History Cache logic
            cache_key = (web_name, team_name)
            if cache_key in existing_history_map:
                history_past = existing_history_map[cache_key]
                reused_history_count += 1
            else:
                history_past = []

            minutes_played = p.get("minutes", 0)
            starts_count = p.get("starts", 0)

            summary_url = f"https://fantasy.premierleague.com/api/element-summary/{player_id}/"
            match_tackles = 0
            match_cbi = 0
            match_recoveries = 0
            match_saves = 0
            current_season_history = []

            # Only fetch element-summary when necessary:
            # - If history_past is already cached locally, keep it frozen.
            # - If the player has not played any current-season minutes, there is
            #   no current-season match history to collect, so skip the request.
            # - If the player has current-season minutes, fetch summary so we can
            #   collect current-season tackles/CBI/recoveries/saves.
            need_history_fetch = cache_key not in existing_history_map
            need_current_match_history = safe_float(minutes_played, 0.0) > 0.0
            need_summary_fetch = need_history_fetch or need_current_match_history

            summary_data = {}
            summary_ok = False

            if need_summary_fetch:
                # Retry transient FPL API connection/time-out errors.
                # This keeps the exact same endpoint and exact same fields.
                for attempt in range(1, 4):
                    try:
                        summary_resp = requests.get(
                            summary_url,
                            timeout=(10, 20)
                        )
                        summary_resp.raise_for_status()
                        summary_data = summary_resp.json()
                        summary_ok = True
                        break

                    except requests.RequestException as e:
                        if attempt < 3:
                            wait_seconds = 1.5 * attempt
                            print(
                                f"⚠️ Summary fetch retry {attempt}/3 for {web_name}: {e}"
                            )
                            time.sleep(wait_seconds)
                        else:
                            print(
                                f"⚠️ Could not fetch summary for {web_name} after 3 attempts: {e}"
                            )

                    except ValueError as e:
                        if attempt < 3:
                            wait_seconds = 1.5 * attempt
                            print(
                                f"⚠️ Invalid JSON retry {attempt}/3 for {web_name}: {e}"
                            )
                            time.sleep(wait_seconds)
                        else:
                            print(
                                f"⚠️ Could not parse summary for {web_name} after 3 attempts: {e}"
                            )

            if summary_ok:
                # Only populate history_past if it is genuinely missing locally.
                # Existing 25/26 and older history remains untouched.
                if need_history_fetch:
                    raw_history = summary_data.get("history_past", [])
                    for season in raw_history:
                        history_past.append({
                            "season_name": season.get("season_name"),
                            "total_points": season.get("total_points"),
                            "starts": season.get("starts"),
                            "minutes": season.get("minutes"),
                            "goals_scored": season.get("goals_scored"),
                            "assists": season.get("assists"),
                            "expected_goals": safe_float(season.get("expected_goals")),
                            "expected_assists": safe_float(season.get("expected_assists")),
                            "clean_sheets": season.get("clean_sheets")
                        })
                    fetched_history_count += 1

                # Current-season detailed match history is retained match-by-match.
                # This is official FPL element-summary data only.
                if need_current_match_history:
                    fixture_history = summary_data.get("history", [])
                    for match in fixture_history:
                        match_tackles += safe_float(match.get("tackles", 0))
                        match_cbi += safe_float(match.get("clearances_blocks_interceptions", 0))
                        match_recoveries += safe_float(match.get("recoveries", 0))
                        match_saves += safe_float(match.get("saves", 0))

                        fixture_id = match.get("fixture")
                        fixture_ctx = fixture_context_by_id.get(fixture_id, {})
                        was_home = bool(match.get("was_home", False))
                        opponent_id = match.get("opponent_team")

                        current_season_history.append({
                            "round": match.get("round"),
                            "fixture": fixture_id,
                            "kickoff_time": match.get("kickoff_time"),
                            "opponent_team": opponent_id,
                            "opponent_name": teams.get(opponent_id, "UNKNOWN"),
                            "was_home": was_home,
                            "fdr": (
                                fixture_ctx.get("team_h_difficulty", 3)
                                if was_home
                                else fixture_ctx.get("team_a_difficulty", 3)
                            ),
                            "minutes": safe_float(match.get("minutes", 0)),
                            "total_points": safe_float(match.get("total_points", 0)),
                            "goals_scored": safe_float(match.get("goals_scored", 0)),
                            "assists": safe_float(match.get("assists", 0)),
                            "expected_goals": safe_float(match.get("expected_goals", 0)),
                            "expected_assists": safe_float(match.get("expected_assists", 0)),
                            "expected_goal_involvements": safe_float(
                                match.get("expected_goal_involvements", 0)
                            ),
                            "expected_goals_conceded": safe_float(
                                match.get("expected_goals_conceded", 0)
                            ),
                            "clean_sheets": safe_float(match.get("clean_sheets", 0)),
                            "goals_conceded": safe_float(match.get("goals_conceded", 0)),
                            "saves": safe_float(match.get("saves", 0)),
                            "bonus": safe_float(match.get("bonus", 0)),
                            "bps": safe_float(match.get("bps", 0)),
                            "influence": safe_float(match.get("influence", 0)),
                            "creativity": safe_float(match.get("creativity", 0)),
                            "threat": safe_float(match.get("threat", 0)),
                            "ict_index": safe_float(match.get("ict_index", 0)),
                            "yellow_cards": safe_float(match.get("yellow_cards", 0)),
                            "red_cards": safe_float(match.get("red_cards", 0)),
                            "defensive_contribution": safe_float(
                                match.get("defensive_contribution", 0)
                            ),
                            "tackles": safe_float(match.get("tackles", 0)),
                            "clearances_blocks_interceptions": safe_float(
                                match.get("clearances_blocks_interceptions", 0)
                            ),
                            "recoveries": safe_float(match.get("recoveries", 0)),
                        })
            
            tackles = match_tackles if match_tackles > 0 else safe_float(p.get("tackles", 0))
            cbi = match_cbi if match_cbi > 0 else safe_float(p.get("clearances_blocks_interceptions", 0))
            recoveries = match_recoveries if match_recoveries > 0 else safe_float(p.get("recoveries", 0))
            saves = match_saves if match_saves > 0 else safe_float(p.get("saves", 0))

            points_per_match = safe_float(p.get("points_per_game", 0.0))
            position_id = p.get("element_type")
            
            if position_id == 1:
                defcon = 0.0
            elif position_id in [3, 4]:
                defcon = cbi + tackles + recoveries
            else:
                defcon = cbi + tackles
            
            if defcon == 0 and position_id != 1:
                influence = safe_float(p.get("influence", 0.0))
                defcon = influence * 0.15

            parsed_players.append({
                "id": player_id,
                "team_id": team_id,
                "web_name": web_name,
                "team_name": team_name,
                # Direct immediate fields for app.py
                "team_display": next_fix_info["team_display"],
                "opponent_team": next_fix_info["opponent_display"],
                "fdr": next_fix_info["opponent_fdr"],
                "team_fdr": next_fix_info["team_fdr"],
                # Multi-Gameweek fixture map for 1_team.py predictions engine
                "upcoming_fixtures": player_upcoming_fixtures,
                
                "position": element_types.get(position_id, "UNK"),
                "now_cost": p.get("now_cost", 50),
                "now_cost_m": round(p.get("now_cost", 50) / 10.0, 1),
                "total_points": p.get("total_points", 0),
                "event_points": p.get("event_points", 0),
                "points_per_match": points_per_match,
                "goals_scored": p.get("goals_scored", 0),
                "clean_sheets": p.get("clean_sheets", 0),
                "saves": int(saves),
                "form": safe_float(p.get("form")),
                "ict_index": safe_float(p.get("ict_index")),
                "selected_by_percent": safe_float(p.get("selected_by_percent")),

                # Extra official FPL metrics used for realistic live calibration.
                "bonus": safe_float(p.get("bonus")),
                "bps": safe_float(p.get("bps")),
                "yellow_cards": safe_float(p.get("yellow_cards")),
                "red_cards": safe_float(p.get("red_cards")),
                "goals_conceded": safe_float(p.get("goals_conceded")),
                "expected_goals_conceded": safe_float(p.get("expected_goals_conceded")),
                "expected_goals_conceded_per_90": safe_float(
                    p.get("expected_goals_conceded_per_90")
                ),
                "influence": safe_float(p.get("influence")),
                "creativity": safe_float(p.get("creativity")),
                "threat": safe_float(p.get("threat")),
                "current_season_history": current_season_history,

                # LIVE PLAYER AVAILABILITY (official FPL bootstrap fields)
                "status": p.get("status", "a"),
                "chance_of_playing_this_round": p.get("chance_of_playing_this_round"),
                "chance_of_playing_next_round": p.get("chance_of_playing_next_round"),
                "news": p.get("news", ""),
                "news_added": p.get("news_added"),
                "expected_goal_involvements": safe_float(p.get("expected_goal_involvements")),
                "xGI_per_90": safe_float(p.get("expected_goal_involvements_per_90")),
                "expected_goals_per_90": safe_float(p.get("expected_goals_per_90", 0.15)),
                "expected_assists_per_90": safe_float(p.get("expected_assists_per_90", 0.10)),
                "tackles": int(tackles),
                "clearances_blocks_interceptions": int(cbi),
                "total_cbi": int(cbi),
                "recoveries": int(recoveries),
                "defcon": int(defcon),
                "minutes": minutes_played,
                "starts": starts_count,
                "history_past": history_past
            })
            
        df = pd.DataFrame(parsed_players)
        df['value_xGI'] = (df['xGI_per_90'] / df['now_cost_m']).round(4)
        
        if output_file:
            df.to_json(output_file, orient="records", indent=4)
            print(f"✅ Reused history for {reused_history_count} players | Fetched new history for {fetched_history_count} players.")
            print(f"✅ Saved live features to {output_file}")
            
        return df

    except requests.RequestException as e:
        print(f"❌ Error fetching from FPL API: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    fetch_fpl_data()