import os
import json
import re
import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson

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

_ALIAS_LOOKUP = {}
for _canonical, _aliases in TEAM_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_LOOKUP[_alias] = _canonical


def canonical_team_key(name):
    if not name:
        return ""
    cleaned = name.lower().strip()
    cleaned = re.sub(r"\bafc\b", "", cleaned)
    cleaned = re.sub(r"\bfc\b", "", cleaned)
    cleaned = cleaned.replace("&", " ").replace("'", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return _ALIAS_LOOKUP.get(cleaned, cleaned)


def accumulate_match_stats(matches_list, home_scored, home_conceded, home_played,
                           away_scored, away_conceded, away_played, h2h_records):
    for match in matches_list:
        if match.get("status") != "FINISHED":
            continue

        h_team = canonical_team_key(match["homeTeam"]["name"])
        a_team = canonical_team_key(match["awayTeam"]["name"])

        ft = match.get("score", {}).get("fullTime", {})
        h_goals = ft.get("home", 0)
        a_goals = ft.get("away", 0)

        if h_goals is None or a_goals is None:
            continue

        pair_key = tuple(sorted([h_team, a_team]))
        if pair_key not in h2h_records:
            h2h_records[pair_key] = []
        h2h_records[pair_key].append({
            "home": h_team, 
            "h_goals": h_goals, 
            "away": a_team, 
            "a_goals": a_goals
        })

        home_scored[h_team] = home_scored.get(h_team, 0) + h_goals
        home_conceded[h_team] = home_conceded.get(h_team, 0) + a_goals
        home_played[h_team] = home_played.get(h_team, 0) + 1

        away_scored[a_team] = away_scored.get(a_team, 0) + a_goals
        away_conceded[a_team] = away_conceded.get(a_team, 0) + h_goals
        away_played[a_team] = away_played.get(a_team, 0) + 1


def build_team_form(home_scored, home_conceded, home_played, away_scored, away_conceded, away_played):
    total_home_goals = sum(home_scored.values())
    total_home_games = sum(home_played.values())
    total_away_goals = sum(away_scored.values())
    total_away_games = sum(away_played.values())

    league_home_avg = (total_home_goals / total_home_games) if total_home_games > 0 else 1.0
    league_away_avg = (total_away_goals / total_away_games) if total_away_games > 0 else 1.0

    all_teams = set(list(home_played.keys()) + list(away_played.keys()))
    team_form = {}
    for t in all_teams:
        h_p = max(1, home_played.get(t, 1))
        a_p = max(1, away_played.get(t, 1))
        team_form[t] = {
            "home_attack": (home_scored.get(t, 0) / h_p) / league_home_avg,
            "home_defense": (home_conceded.get(t, 0) / h_p) / league_away_avg,
            "away_attack": (away_scored.get(t, 0) / a_p) / league_away_avg,
            "away_defense": (away_conceded.get(t, 0) / a_p) / league_home_avg,
        }
    return team_form, league_home_avg, league_away_avg


PROMOTED_TEAM_FILES = {
    "coventry": "coventry_city_fc.json",
    "hull": "hull_city_afc.json",
    "ipswich": "ipswich_town_fc.json",
}

PROMOTED_ATTACK_DISCOUNT = 0.80
PROMOTED_DEFENSE_PENALTY = 1.20


def load_promoted_team_form(base_dir=".", global_h2h_records=None):
    home_scored, home_conceded, home_played = {}, {}, {}
    away_scored, away_conceded, away_played = {}, {}, {}
    
    for canon_key, filename in PROMOTED_TEAM_FILES.items():
        path = os.path.join(base_dir, filename)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            accumulate_match_stats(
                data.get("matches", []), home_scored, home_conceded,
                home_played, away_scored, away_conceded, away_played, 
                global_h2h_records if global_h2h_records is not None else {}
            )
        except Exception as e:
            print(f"[Warning] Failed to parse {filename}: {e}")

    if not home_played:
        return {}

    championship_form, _, _ = build_team_form(
        home_scored, home_conceded, home_played,
        away_scored, away_conceded, away_played
    )

    discounted_form = {}
    for key in PROMOTED_TEAM_FILES:
        stats = championship_form.get(key)
        if stats is None:
            continue
        discounted_form[key] = {
            "home_attack": stats["home_attack"] * PROMOTED_ATTACK_DISCOUNT,
            "home_defense": stats["home_defense"] * PROMOTED_DEFENSE_PENALTY,
            "away_attack": stats["away_attack"] * PROMOTED_ATTACK_DISCOUNT,
            "away_defense": stats["away_defense"] * PROMOTED_DEFENSE_PENALTY,
        }
    return discounted_form


def score_probability_matrix(lam_h, lam_a, max_goals=8, rho=-0.05):
    goal_range = range(0, max_goals + 1)
    matrix = {}
    
    for hg in goal_range:
        for ag in goal_range:
            p_h = poisson.pmf(hg, lam_h)
            p_a = poisson.pmf(ag, lam_a)
            
            if hg == 0 and ag == 0:
                adj = 1.0 - (lam_h * lam_a * rho)
            elif hg == 1 and ag == 0:
                adj = 1.0 + (lam_a * rho)
            elif hg == 0 and ag == 1:
                adj = 1.0 + (lam_h * rho)
            elif hg == 1 and ag == 1:
                adj = 1.0 - rho
            else:
                adj = 1.0
                
            matrix[(hg, ag)] = p_h * p_a * max(0.0, adj)

    total_p = sum(matrix.values())
    if total_p > 0:
        matrix = {k: v / total_p for k, v in matrix.items()}

    return matrix


def summarize_score_matrix(matrix):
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
    
    most_likely_tuple = max(matrix.items(), key=lambda x: x[1])
    most_likely_score = f"{most_likely_tuple[0][0]}-{most_likely_tuple[0][1]}"
    most_likely_prob = round(most_likely_tuple[1] * 100.0, 1)

    home_win = sum(p for (hg, ag), p in matrix.items() if hg > ag) * 100.0
    draw = sum(p for (hg, ag), p in matrix.items() if hg == ag) * 100.0
    away_win = sum(p for (hg, ag), p in matrix.items() if hg < ag) * 100.0
    home_cs = sum(p for (hg, ag), p in matrix.items() if ag == 0) * 100.0
    away_cs = sum(p for (hg, ag), p in matrix.items() if hg == 0) * 100.0

    return {
        "most_likely_score": most_likely_score,
        "most_likely_prob": most_likely_prob,
        "home_win_prob": round(home_win, 1),
        "draw_prob": round(draw, 1),
        "away_win_prob": round(away_win, 1),
        "home_cs_prob": round(home_cs, 1),
        "away_cs_prob": round(away_cs, 1),
    }


def compute_team_player_xg_ratio(players):
    by_team = {}
    for p in players:
        team_name = p.get("team_name", "")
        xg = float(p.get("expected_goals", 0) or 0)
        xa = float(p.get("expected_assists", 0) or 0)
        xgi = xg + xa
        by_team.setdefault(team_name, []).append(xgi)

    team_xg_sum = {}
    for team_name, xgi_list in by_team.items():
        top15 = sorted(xgi_list, reverse=True)[:15]
        key = canonical_team_key(team_name)
        team_xg_sum[key] = sum(top15)

    league_avg = sum(team_xg_sum.values()) / len(team_xg_sum) if team_xg_sum else 1.0
    return {team: val / league_avg for team, val in team_xg_sum.items()}


N_SIMS = 1000
PLAYER_XG_BLEND_WEIGHT = 0.5
H2H_WEIGHT = 0.20


def simulate_fixture_scorelines(lam_h, lam_a, n_sims=N_SIMS):
    tally = {}
    outcome_counts = {"home_win": 0, "draw": 0, "away_win": 0}
    home_cs = 0
    away_cs = 0

    for _ in range(n_sims):
        hg = int(poisson.rvs(lam_h))
        ag = int(poisson.rvs(lam_a))

        key = (hg, ag)
        tally[key] = tally.get(key, 0) + 1

        if hg > ag:
            outcome_counts["home_win"] += 1
        elif hg < ag:
            outcome_counts["away_win"] += 1
        else:
            outcome_counts["draw"] += 1

        if ag == 0:
            home_cs += 1
        if hg == 0:
            away_cs += 1

    sim_matrix = {k: count / n_sims for k, count in tally.items()}

    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    top3 = ranked[:3]
    top3 = top3 + [((0, 0), 0)] * (3 - len(top3))
    top3_total = sum(count for _, count in ranked[:3])

    summary_stats = {
        "sim_n": n_sims,
        "sim_top1_score": f"{top3[0][0][0]}-{top3[0][0][1]}",
        "sim_top1_prob": round(top3[0][1] / n_sims * 100.0, 1),
        "sim_top2_score": f"{top3[1][0][0]}-{top3[1][0][1]}",
        "sim_top2_prob": round(top3[1][1] / n_sims * 100.0, 1),
        "sim_top3_score": f"{top3[2][0][0]}-{top3[2][0][1]}",
        "sim_top3_prob": round(top3[2][1] / n_sims * 100.0, 1),
        "sim_other_prob": round(max(0.0, 100.0 - (top3_total / n_sims * 100.0)), 1),
        "sim_home_win_prob": round(outcome_counts["home_win"] / n_sims * 100.0, 1),
        "sim_draw_prob": round(outcome_counts["draw"] / n_sims * 100.0, 1),
        "sim_away_win_prob": round(outcome_counts["away_win"] / n_sims * 100.0, 1),
        "sim_home_cs_prob": round(home_cs / n_sims * 100.0, 1),
        "sim_away_cs_prob": round(away_cs / n_sims * 100.0, 1),
    }
    return summary_stats, sim_matrix


def predict_team_match_outcomes():
    print("--- [Poisson-Grid Prediction Engine] Deterministic Scoreline Distribution ---")
    
    data_dir = "premier_league_data"
    matches_path = os.path.join(data_dir, "matches.json")
    
    team_form = {}
    matches_list = []
    h2h_records = {}
    
    if os.path.exists(matches_path):
        try:
            with open(matches_path, "r", encoding="utf-8") as f:
                matches_data = json.load(f)
                matches_list = matches_data.get("matches", [])
        except Exception as e:
            print(f"[Warning] Failed to parse matches.json: {e}")
            
    home_scored, home_conceded, home_played = {}, {}, {}
    away_scored, away_conceded, away_played = {}, {}, {}

    accumulate_match_stats(matches_list, home_scored, home_conceded, home_played,
                           away_scored, away_conceded, away_played, h2h_records)

    team_form, league_home_avg, league_away_avg = build_team_form(
        home_scored, home_conceded, home_played, away_scored, away_conceded, away_played
    )

    promoted_form = load_promoted_team_form(base_dir=data_dir if os.path.isdir(data_dir) else ".", global_h2h_records=h2h_records)
    for key, stats in promoted_form.items():
        if key not in team_form:
            team_form[key] = stats

    bootstrap_url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"
    
    try:
        boot_resp = requests.get(bootstrap_url, timeout=10).json()
        
        target_gw = next((e['id'] for e in boot_resp.get('events', []) if e.get('is_next')), None)
        if not target_gw:
            target_gw = next((e['id'] for e in boot_resp.get('events', []) if e.get('is_current')), 1)
            
        fpl_teams_map = {t['id']: t['name'] for t in boot_resp.get('teams', [])}

        raw_players = [
            {
                "team_name": fpl_teams_map.get(el.get("team"), ""),
                "minutes": el.get("minutes", 0),
                "expected_goals": el.get("expected_goals", 0),
                "expected_assists": el.get("expected_assists", 0),
            }
            for el in boot_resp.get("elements", [])
        ]
        player_xg_ratio = compute_team_player_xg_ratio(raw_players)
        
        fix_resp = requests.get(fixtures_url, timeout=10).json()
        
        gw_fixtures = [f for f in fix_resp if f.get("event") == target_gw and not f.get("finished", False)]
        
        if not gw_fixtures:
            upcoming_fixtures = [f for f in fix_resp if not f.get("finished", False) and f.get("event") is not None]
            if upcoming_fixtures:
                target_gw = upcoming_fixtures[0].get("event")
                gw_fixtures = [f for f in fix_resp if f.get("event") == target_gw and not f.get("finished", False)]

        predictions = []
        unmatched_teams = set()

        for fix in gw_fixtures:
            h_raw = fpl_teams_map.get(fix["team_h"], "")
            a_raw = fpl_teams_map.get(fix["team_a"], "")

            norm_h = canonical_team_key(h_raw)
            norm_a = canonical_team_key(a_raw)

            fdr_home = fix.get("team_h_difficulty", 3)
            fdr_away = fix.get("team_a_difficulty", 3)

            h_stats = team_form.get(norm_h)
            a_stats = team_form.get(norm_a)

            if h_stats is None:
                unmatched_teams.add(h_raw)
            if a_stats is None:
                unmatched_teams.add(a_raw)

            promoted_stats = {"home_attack": 0.85, "home_defense": 1.15, "away_attack": 0.85, "away_defense": 1.15}
            h_stats = h_stats or promoted_stats
            a_stats = a_stats or promoted_stats
            
            fdr_home_mod = 1.0 + ((3 - fdr_home) * 0.25)
            fdr_away_mod = 1.0 + ((3 - fdr_away) * 0.25)

            player_ratio_h = player_xg_ratio.get(norm_h, 1.0)
            player_ratio_a = player_xg_ratio.get(norm_a, 1.0)
            
            blended_attack_h = (PLAYER_XG_BLEND_WEIGHT * player_ratio_h + (1 - PLAYER_XG_BLEND_WEIGHT) * h_stats["home_attack"])
            blended_attack_a = (PLAYER_XG_BLEND_WEIGHT * player_ratio_a + (1 - PLAYER_XG_BLEND_WEIGHT) * a_stats["away_attack"])
            
            HOME_ADVANTAGE = 1.15

            # Initial base expected goals (Poisson baseline)
            lam_h_base = max(0.1, league_home_avg * blended_attack_h * max(0.4, fdr_home_mod) * (1.0 / max(0.2, a_stats["away_defense"])) * HOME_ADVANTAGE)
            lam_a_base = max(0.1, league_away_avg * blended_attack_a * max(0.4, fdr_away_mod) * (1.0 / max(0.2, h_stats["home_defense"])) / HOME_ADVANTAGE)

            # --- Calculate Actual H2H Historical Goal Averages ---
            pair_key = tuple(sorted([norm_h, norm_a]))
            historical_matches = h2h_records.get(pair_key, [])

            h2h_h_goals = []
            h2h_a_goals = []
            for m in historical_matches:
                if m["home"] == norm_h and m["away"] == norm_a:
                    h2h_h_goals.append(m["h_goals"])
                    h2h_a_goals.append(m["a_goals"])
                elif m["home"] == norm_a and m["away"] == norm_h:
                    h2h_h_goals.append(m["a_goals"])
                    h2h_a_goals.append(m["h_goals"])

            # Blend H2H Goal Average into Expected Goals (lam_h and lam_a)
            if h2h_h_goals:
                avg_h2h_h = sum(h2h_h_goals) / len(h2h_h_goals)
                avg_h2h_a = sum(h2h_a_goals) / len(h2h_a_goals)
                
                lam_h = (1.0 - H2H_WEIGHT) * lam_h_base + H2H_WEIGHT * avg_h2h_h
                lam_a = (1.0 - H2H_WEIGHT) * lam_a_base + H2H_WEIGHT * avg_h2h_a
            else:
                lam_h = lam_h_base
                lam_a = lam_a_base

            # 1. Analytic Matrix generated from Poisson lam_h and lam_a
            analytic_matrix = score_probability_matrix(lam_h_base, lam_a_base)
            analytic_outcome = summarize_score_matrix(analytic_matrix)

            # 2. Simulation Matrix generated from Poisson lam_h and lam_a
            sim_outcome, sim_matrix = simulate_fixture_scorelines(lam_h_base, lam_a_base, n_sims=N_SIMS)

            # Check for historical H2H records
            pair_key = tuple(sorted([norm_h, norm_a]))
            historical_matches = h2h_records.get(pair_key, [])

            if len(historical_matches) > 0:
                # Historical matches exist: combine sim, analytic, and actual H2H scorelines
                total_h_goals = 0.0
                total_a_goals = 0.0

                # 1. Analytic expected scoreline contribution
                analytic_top = max(analytic_matrix.items(), key=lambda x: x[1])[0]
                total_h_goals += analytic_top[0]
                total_a_goals += analytic_top[1]

                # 2. Simulation expected scoreline contribution
                sim_top_str = sim_outcome["sim_top1_score"].split("-")
                total_h_goals += int(sim_top_str[0])
                total_a_goals += int(sim_top_str[1])

                # 3 & 4. H2H historical scoreline contributions
                for m in historical_matches:
                    if m["home"] == norm_h and m["away"] == norm_a:
                        total_h_goals += m["h_goals"]
                        total_a_goals += m["a_goals"]
                    else:
                        total_h_goals += m["a_goals"]
                        total_a_goals += m["h_goals"]

                # Total goals divided by 4 (Analytic + Sim + 2 H2H matches)
                final_h_goals = round(total_h_goals / 4.0)
                final_a_goals = round(total_a_goals / 4.0)
                final_scoreline = f"{final_h_goals}-{final_a_goals}"

                # Matrix probabilities for output metrics using 50/50 blend
                all_score_keys = set(list(analytic_matrix.keys()) + list(sim_matrix.keys()))
                combined_matrix = {
                    k: (analytic_matrix.get(k, 0.0) + sim_matrix.get(k, 0.0)) / 2.0 
                    for k in all_score_keys
                }
                consensus_outcome = summarize_score_matrix(combined_matrix)
                consensus_outcome["final_predicted_score"] = final_scoreline

            else:
                # No H2H matches exist: direct 50/50 average of Analytic & Simulation
                all_score_keys = set(list(analytic_matrix.keys()) + list(sim_matrix.keys()))
                combined_matrix = {
                    k: (analytic_matrix.get(k, 0.0) + sim_matrix.get(k, 0.0)) / 2.0 
                    for k in all_score_keys
                }
                consensus_outcome = summarize_score_matrix(combined_matrix)
                consensus_outcome["final_predicted_score"] = consensus_outcome["most_likely_score"]

            predictions.append({
                "event": target_gw,
                "home_team": h_raw,
                "home_short": h_raw[:3].upper(),
                "away_team": a_raw,
                "away_short": a_raw[:3].upper(),
                "predicted_home_xg": round(lam_h_base, 2),
                "predicted_away_xg": round(lam_a_base, 2),
                "h2h_matches_count": len(historical_matches),
                "final_predicted_score": consensus_outcome["final_predicted_score"],
                "final_confidence": consensus_outcome["most_likely_prob"],
                "home_win_prob": consensus_outcome["home_win_prob"],
                "draw_prob": consensus_outcome["draw_prob"],
                "away_win_prob": consensus_outcome["away_win_prob"],
                "home_cs_prob": consensus_outcome["home_cs_prob"],
                "away_cs_prob": consensus_outcome["away_cs_prob"],
                "most_likely_score": consensus_outcome["most_likely_score"],
                "most_likely_prob": consensus_outcome["most_likely_prob"],
                **analytic_outcome,
                **sim_outcome,
            })
            
        df_output = pd.DataFrame(predictions)
        df_output.to_json("fpl_fixture_predictions.json", orient="records", indent=2)
        print(f"[Success] Generated {len(df_output)} predictions with fully serialized metrics.")
        return df_output

    except Exception as e:
        print(f"❌ Error processing predictions: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    predict_team_match_outcomes()