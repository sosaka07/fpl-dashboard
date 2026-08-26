import json
from pathlib import Path
from datetime import datetime, timezone

SOURCE_FILE = "fpl_predictions_gw1_saved.json"
HISTORY_FILE = "player_prediction_history.json"


def player_id_key(player, index):
    if player.get("id") is not None:
        return str(player["id"])
    return (
        f"name_team:{str(player.get('web_name', '')).lower()}|"
        f"{str(player.get('team_name', '')).lower()}|{index}"
    )


def main():
    source = Path(SOURCE_FILE)
    history_path = Path(HISTORY_FILE)

    if not source.exists():
        raise FileNotFoundError(
            f"Missing {SOURCE_FILE}. This must be the saved pre-GW1 "
            "fpl_predictions_latest.json, renamed to fpl_predictions_gw1_saved.json."
        )

    old_players = json.loads(source.read_text(encoding="utf-8"))

    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = {}

    players = {}

    for idx, p in enumerate(old_players):
        xp_map = p.get("predicted_xp_by_gw") or {}
        opt_map = p.get("optimizer_xp_by_gw") or {}
        fixtures = p.get("upcoming_fixtures") or {}
        gw_fix = fixtures.get("GW1") or {}

        pid = player_id_key(p, idx)

        players[pid] = {
            "id": p.get("id"),
            "web_name": p.get("web_name"),
            "team_name": p.get("team_name"),
            "position": p.get("position"),
            "element_type": p.get("element_type"),
            "now_cost": p.get("now_cost"),
            "now_cost_m": p.get("now_cost_m"),
            "selected_by_percent": p.get("selected_by_percent"),
            "predicted_xp": xp_map.get(
                "GW1",
                p.get("predicted_xP", p.get("predicted_points", 0.0)),
            ),
            "optimizer_xp": opt_map.get(
                "GW1",
                p.get("optimizer_xP", xp_map.get("GW1", p.get("predicted_xP", 0.0))),
            ),
            "predicted_xg": p.get("predicted_xg"),
            "predicted_xa": p.get("predicted_xa"),
            "predicted_xdc": p.get("predicted_xDC"),
            "predicted_dc_per_90": p.get("predicted_dc_per_90"),
            "predicted_dc_xp": p.get("predicted_dc_xP"),
            "predicted_saves_per_90": p.get("predicted_saves_per_90"),
            "expected_minutes": p.get("expected_minutes"),
            "team_display": gw_fix.get("team_display", p.get("team_display")),
            "opponent_display": gw_fix.get("opponent_display", p.get("opponent_team")),
            "team_fdr": gw_fix.get("team_fdr", p.get("team_fdr")),
            "opponent_fdr": gw_fix.get("opponent_fdr", p.get("opponent_fdr")),
            "fixture_cs_prob": p.get("fixture_cs_prob"),
            "fixture_team_xg": p.get("fixture_team_xg"),
            "fixture_opponent_xg": p.get("fixture_opponent_xg"),
            "form": p.get("form"),
            "live_total_points": p.get("total_points"),
            "live_minutes": p.get("minutes"),
            "live_starts": p.get("starts"),
            "recent_xg_per_90": p.get("recent_xg_per_90"),
            "recent_xa_per_90": p.get("recent_xa_per_90"),
            "availability_multiplier": p.get("availability_multiplier"),
            "availability_label": p.get("availability_label"),
            "availability_chance": p.get("availability_chance"),
            "team_defensive_reliability": p.get("team_defensive_reliability"),
            "team_defensive_quality_index": p.get("team_defensive_quality_index"),
            "historical_team_cs_rate": p.get("historical_team_cs_rate"),
            "historical_team_gc_per_match": p.get("historical_team_gc_per_match"),
        }

    snapshot = {
        "gameweek": 1,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "player_count": len(players),
        "history_source": "backfilled_from_saved_pre_gw1_fpl_predictions_latest",
        "players": players,
    }

    history.setdefault("1", {})

    if "canonical" not in history["1"]:
        history["1"]["canonical"] = snapshot

    history["1"]["latest"] = snapshot
    history["1"]["run_count"] = max(
        1,
        int(history["1"].get("run_count", 0) or 0),
    )

    history_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Backfilled GW1 player predictions for {len(players)} players.")
    print("Existing GW2+ prediction history was preserved.")


if __name__ == "__main__":
    main()