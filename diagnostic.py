import os
import json
import requests

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_ELEMENT_SUMMARY_URL = "https://fantasy.premierleague.com/api/element-summary/{}/"

def fetch_and_archive_25_26_data():
    """Fetches full player summaries and detailed metrics from the 2025/26 season 
    and saves them to a permanent local JSON archive file.
    """
    print("[Archival Utility] Requesting core FPL bootstrap-static data...")
    try:
        response = requests.get(FPL_BOOTSTRAP_URL, timeout=15)
        response.raise_for_status()
        bootstrap_data = response.json()
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to fetch bootstrap-static endpoint: {e}")
        return

    elements = bootstrap_data.get("elements", [])
    teams = {t["id"]: t["name"] for t in bootstrap_data.get("teams", [])}
    positions = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

    archived_dataset = {}
    total_players = len(elements)
    print(f"[Archival Utility] Processing and freezing stats for {total_players} players...")

    for idx, player in enumerate(elements, 1):
        player_id = player.get("id")
        minutes = float(player.get("minutes", 0) or 0)
        
        # Calculate rates per 90 from 2025/26 season totals
        if minutes > 0:
            past_xg_90 = (float(player.get("expected_goals", 0) or 0) / minutes) * 90.0
            past_xa_90 = (float(player.get("expected_assists", 0) or 0) / minutes) * 90.0
            past_xgi_90 = (float(player.get("expected_goal_involvements", 0) or 0) / minutes) * 90.0
            past_dc_90 = (float(player.get("defcon", player.get("clearances_blocks_interceptions", 0)) or 0) / minutes) * 90.0
            past_saves_90 = (float(player.get("saves", 0) or 0) / minutes) * 90.0
        else:
            past_xg_90, past_xa_90, past_xgi_90, past_dc_90, past_saves_90 = 0.0, 0.0, 0.0, 0.0, 0.0

        # Construct comprehensive schema mapping every variable consumed by generate_predictions.py
        archived_dataset[str(player_id)] = {
            "id": player_id,
            "web_name": player.get("web_name"),
            "first_name": player.get("first_name"),
            "second_name": player.get("second_name"),
            "team_id": player.get("team"),
            "team_name": teams.get(player.get("team"), ""),
            "position": positions.get(player.get("element_type"), "MID"),
            "element_type": player.get("element_type"),
            
            # Core Performance Metrics
            "minutes": minutes,
            "starts": player.get("starts", 0),
            "total_points": player.get("total_points", 0),
            "goals_scored": player.get("goals_scored", 0),
            "assists": player.get("assists", 0),
            "clean_sheets": player.get("clean_sheets", 0),
            "goals_conceded": player.get("goals_conceded", 0),
            "bonus": player.get("bonus", 0),
            "bps": player.get("bps", 0),
            "influence": float(player.get("influence", 0.0) or 0.0),
            "creativity": float(player.get("creativity", 0.0) or 0.0),
            "threat": float(player.get("threat", 0.0) or 0.0),
            "ict_index": float(player.get("ict_index", 0.0) or 0.0),
            
            # Underlying Tactical Metrics
            "expected_goals": float(player.get("expected_goals", 0.0) or 0.0),
            "expected_assists": float(player.get("expected_assists", 0.0) or 0.0),
            "expected_goal_involvements": float(player.get("expected_goal_involvements", 0.0) or 0.0),
            "expected_goals_conceded": float(player.get("expected_goals_conceded", 0.0) or 0.0),
            
            # Per-90 Computed Baselines (Used directly by prediction script)
            "past_expected_goals_per_90": round(past_xg_90, 4),
            "past_expected_assists_per_90": round(past_xa_90, 4),
            "past_expected_goal_involvements_per_90": round(past_xgi_90, 4),
            "past_dc_per_90": round(past_dc_90, 4),
            "past_saves_per_90": round(past_saves_90, 4),
            
            # Defensive Contribution Components (xDC Engine Inputs)
            "defcon": float(player.get("defcon", 0.0) or 0.0),
            "clearances_blocks_interceptions": float(player.get("clearances_blocks_interceptions", 0.0) or 0.0),
            "tackles": float(player.get("tackles", 0.0) or 0.0),
            "recoveries": float(player.get("recoveries", 0.0) or 0.0),
            "saves": float(player.get("saves", 0.0) or 0.0),
            
            # Pre-season & Pedigree Modifiers
            "preseason_xg_90": float(player.get("preseason_xg_90", past_xg_90) or past_xg_90),
            "preseason_xa_90": float(player.get("preseason_xa_90", past_xa_90) or past_xa_90),
            "preseason_out_of_position": player.get("preseason_out_of_position", False),
            "preseason_penalty_taker": player.get("preseason_penalty_taker", False),
            "history_past": player.get("history_past", [])
        }

        if idx % 100 == 0 or idx == total_players:
            print(f" -> Prepared {idx}/{total_players} players...")

    # Write archived dataset to local JSON
    output_filename = "fpl_history_25_26.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(archived_dataset, f, indent=2)

    print(f"[COMPLETE] Successfully exported complete 25/26 player metrics to '{output_filename}'.")

if __name__ == "__main__":
    fetch_and_archive_25_26_data()