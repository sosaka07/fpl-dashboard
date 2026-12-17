"""Optimize a separate lineup using the clean sheets in the published scores."""

from collections import defaultdict
import math

from dynamic_fdr import normalize_team_name
from utils.fixture_confidence import published_fixture_score
from utils.shared_team_optimizer import solve_joint_squad_and_xi


def solve_scoreline_lineup(players, fixtures, gw, budget):
    """Condition clean-sheet points on one published score per team for this GW."""
    team_scores = defaultdict(list)
    for fixture in fixtures:
        if str(fixture.get("event")) != str(gw):
            continue
        scores, _ = published_fixture_score(fixture)
        home = normalize_team_name(fixture.get("home_team"))
        away = normalize_team_name(fixture.get("away_team"))
        if scores is None or not home or not away or home == away:
            return None, "A fixture is missing its published score."
        team_scores[home].append(scores[1] == 0)
        team_scores[away].append(scores[0] == 0)

    if not team_scores:
        return None, "Published fixture scores are unavailable for this gameweek."
    if any(len(matches) != 1 for matches in team_scores.values()):
        return None, "The scoreline lineup requires one published fixture per team."

    gw_key = f"GW{gw}"
    scenario_players = []
    for player in players:
        scores = team_scores.get(normalize_team_name(player.get("team_name")))
        components_by_gw = player.get("xp_components_by_gw") or {}
        components = components_by_gw.get(gw_key, {})
        current_cs = components.get("clean_sheet")
        cs_probability = (player.get("fixture_cs_prob_by_gw") or {}).get(gw_key)
        raw = player["gw_xp_map"].get(gw_key, 0.0)
        if (not scores or not isinstance(current_cs, (int, float)) or not math.isfinite(current_cs)
                or not isinstance(cs_probability, (int, float)) or not 0 < cs_probability <= 100):
            scenario_players.append(player)
            continue
        # The existing clean-sheet component already accounts for the player's
        # availability and chance of playing 60 minutes.
        scenario_cs = current_cs * 100 / cs_probability if scores[0] else 0.0
        delta = scenario_cs - current_cs
        if not delta:
            scenario_players.append(player)
            continue
        scenario_xp = round(max(0.0, raw + delta), 2)
        score = player["optimizer_gw_xp_map"].get(gw_key, raw)
        scenario_players.append(dict(
            player,
            gw_xp_map={**player["gw_xp_map"], gw_key: scenario_xp},
            optimizer_gw_xp_map={**player["optimizer_gw_xp_map"], gw_key: max(0.0, score + delta)},
            xp_components_by_gw={**components_by_gw, gw_key: dict(components, clean_sheet=scenario_cs)},
        ))

    return solve_joint_squad_and_xi(scenario_players, [gw], budget=budget)
