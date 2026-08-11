import math
import json
import os
import pandas as pd
import numpy as np
from scipy.stats import poisson

def get_current_gameweek(default_gw=1) -> int:
    """
    Dynamically determines the next upcoming/current gameweek
    from the downloaded FPL features or fixture data.
    """
    if os.path.exists("fpl_fixture_predictions.json"):
        try:
            fix_df = pd.read_json("fpl_fixture_predictions.json")
            gw_col = 'event' if 'event' in fix_df.columns else ('gameweek' if 'gameweek' in fix_df.columns else None)
            if gw_col and not fix_df.empty:
                return int(fix_df[gw_col].min())
        except Exception:
            pass

    if os.path.exists("fpl_features.json"):
        try:
            feat_df = pd.read_json("fpl_features.json")
            if 'event' in feat_df.columns and not feat_df.empty:
                return int(feat_df['event'].min())
        except Exception:
            pass

    return default_gw

def compute_historical_pedigree(history_past):
    """
    Computes a historical baseline score from past seasons' total points.
    """
    if not history_past or not isinstance(history_past, list):
        return 0.0
    
    total_past_points = 0
    valid_seasons = 0
    for season in history_past:
        pts = season.get("total_points", 0)
        if pts is not None and pts > 0:
            total_past_points += float(pts)
            valid_seasons += 1
            
    if valid_seasons == 0:
        return 0.0
    
    avg_season_points = total_past_points / valid_seasons
    return min(1.0, avg_season_points / 200.0)

def normalize_team_name(name: str) -> str:
    """
    Standardizes team names and 3-letter aliases (TLAs) to unified team identifiers
    for the 2026/27 Premier League season.
    """
    if not name:
        return ""
    clean = str(name).lower().strip().replace("_", " ").replace("-", " ").replace("&", "and")
    aliases = {
        "arsenal": "arsenal", "ars": "arsenal",
        "aston villa": "aston villa", "avl": "aston villa",
        "bournemouth": "bournemouth", "bou": "bournemouth",
        "brentford": "brentford", "bre": "brentford",
        "brighton": "brighton", "brighton and hove albion": "brighton", "bha": "brighton",
        "chelsea": "chelsea", "che": "chelsea",
        "coventry city": "coventry city", "coventry": "coventry city", "cov": "coventry city",
        "crystal palace": "crystal palace", "cry": "crystal palace", "cpe": "crystal palace",
        "everton": "everton", "eve": "everton",
        "fulham": "fulham", "ful": "fulham",
        "hull city": "hull city", "hull": "hull city", "hul": "hull city",
        "ipswich town": "ipswich town", "ipswich": "ipswich town", "ips": "ipswich town",
        "leeds": "leeds", "leeds united": "leeds", "lee": "leeds",
        "liverpool": "liverpool", "liv": "liverpool",
        "man city": "manchester city", "manchester city": "manchester city", "mci": "manchester city",
        "man utd": "manchester united", "man united": "manchester united", "manchester united": "manchester united", "mun": "manchester united",
        "newcastle": "newcastle", "newcastle utd": "newcastle", "newcastle united": "newcastle", "new": "newcastle",
        "nott'm forest": "nottingham forest", "nottingham forest": "nottingham forest", "forest": "nottingham forest", "nfo": "nottingham forest",
        "sunderland": "sunderland", "sun": "sunderland",
        "spurs": "tottenham", "tottenham": "tottenham", "tottenham hotspur": "tottenham", "tot": "tottenham"
    }
    return aliases.get(clean, clean)

def get_fdr_multiplier(fdr, is_home):
    fdr_int = int(round(float(fdr)))
    fdr_int = max(1, min(5, fdr_int))
    
    fdr_table = {1: 1.35, 2: 1.15, 3: 1.00, 4: 0.65, 5: 0.50}
    multiplier = fdr_table[fdr_int]
    
    if not is_home:
        multiplier *= 0.88
        
    return multiplier

def generate_predictions(start_gw=None, max_horizon=5):
    if start_gw is None:
        start_gw = get_current_gameweek()

    target_gws = list(range(start_gw, start_gw + max_horizon))
    print(f"[Phase 2] Executing Multi-GW FDR/Venue xP Engine for GWs {target_gws} (Start GW: {start_gw}, Horizon: {start_gw + max_horizon - 1})...")
    
    try:
        df = pd.read_json("fpl_features.json")
    except Exception as e:
        print(f"[Phase 2 CRITICAL FAILURE] Could not load fpl_features.json: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # 1. Load fpl_fixture_predictions.json
    fixture_df = pd.DataFrame()
    try:
        fixture_df = pd.read_json("fpl_fixture_predictions.json")
    except Exception:
        pass

    # 2. Load matches.json for H2H history
    all_matches = []
    try:
        with open("matches.json", "r") as f:
            all_matches = json.load(f)
    except Exception:
        pass

    # 3. Parse individual team JSON files for Home vs Away splits
    team_venue_stats = {}
    teams_list = df['team_name'].dropna().unique()

    for team in teams_list:
        norm_t = normalize_team_name(team)
        safe_name = team.lower().replace(" ", "_").replace("&", "").replace("-", "_") + ".json"
        team_file_path = os.path.join("teams", safe_name)
        
        home_goals_scored, home_goals_conceded = [], []
        away_goals_scored, away_goals_conceded = [], []
        
        if os.path.exists(team_file_path):
            try:
                with open(team_file_path, "r") as tf:
                    t_matches = json.load(tf)
                    for m in t_matches:
                        is_home = str(m.get('venue', '')).lower() == 'home'
                        scored = float(m.get('goals_scored', 0) or 0)
                        conceded = float(m.get('goals_conceded', 0) or 0)
                        
                        if is_home:
                            home_goals_scored.append(scored)
                            home_goals_conceded.append(conceded)
                        else:
                            away_goals_scored.append(scored)
                            away_goals_conceded.append(conceded)
            except Exception:
                pass
                
        team_subset = df[df['team_name'] == team]
        fallback_xg = float(team_subset['expected_goals_per_90'].mean() or 1.35) / 2.0
        
        h_att = np.mean(home_goals_scored) if home_goals_scored else fallback_xg
        h_def = np.mean(home_goals_conceded) if home_goals_conceded else fallback_xg
        a_att = np.mean(away_goals_scored) if away_goals_scored else fallback_xg
        a_def = np.mean(away_goals_conceded) if away_goals_conceded else fallback_xg
        
        team_venue_stats[norm_t] = {
            "home_att": max(0.4, h_att),
            "home_def": max(0.4, h_def),
            "away_att": max(0.4, a_att),
            "away_def": max(0.4, a_def)
        }

    # 4. Build H2H Lookups (Normalized keys)
    h2h_lookup = {}
    for m in all_matches:
        t1 = normalize_team_name(str(m.get('team_a', '')))
        t2 = normalize_team_name(str(m.get('team_b', '')))
        if t1 and t2:
            t1_score = float(m.get('team_a_goals', 0) or 0)
            t2_score = float(m.get('team_b_goals', 0) or 0)
            h2h_lookup[(t1, t2)] = {"t1_goals": t1_score, "t2_goals": t2_score}
            h2h_lookup[(t2, t1)] = {"t1_goals": t2_score, "t2_goals": t1_score}

    # 5. Build GW Fixture Lookups (Normalized keys)
    gw_start_fixture_lookup = {}
    future_fixture_lookup = {gw: {} for gw in target_gws}

    if not fixture_df.empty and 'home_team' in fixture_df.columns and 'away_team' in fixture_df.columns:
        for _, f in fixture_df.iterrows():
            event = int(f.get('event', f.get('gameweek', start_gw)))
            h_team = str(f.get('home_team', ''))
            a_team = str(f.get('away_team', ''))
            norm_h = normalize_team_name(h_team)
            norm_a = normalize_team_name(a_team)
            
            if event == start_gw:
                h_stats = team_venue_stats.get(norm_h, {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0})
                a_stats = team_venue_stats.get(norm_a, {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0})
                
                base_h_xg = (h_stats["home_att"] + a_stats["away_def"]) / 2.0
                base_a_xg = (a_stats["away_att"] + h_stats["home_def"]) / 2.0
                
                h2h_data = h2h_lookup.get((norm_h, norm_a))
                if h2h_data:
                    h2h_h_factor = max(0.8, min(1.2, (h2h_data["t1_goals"] + 1.0) / (h2h_data["t2_goals"] + 1.0)))
                    base_h_xg *= h2h_h_factor
                    base_a_xg /= h2h_h_factor

                h_xg = max(0.2, float(f.get('predicted_home_xg', base_h_xg)))
                a_xg = max(0.2, float(f.get('predicted_away_xg', base_a_xg)))
                
                gw_start_fixture_lookup[norm_h] = {"cs_prob": float(poisson.pmf(0, a_xg)), "expected_xg": h_xg, "fdr": float(f.get('away_fdr', 3.0)), "is_home": True}
                gw_start_fixture_lookup[norm_a] = {"cs_prob": float(poisson.pmf(0, h_xg)), "expected_xg": a_xg, "fdr": float(f.get('home_fdr', 3.0)), "is_home": False}
            
            if event in target_gws:
                future_fixture_lookup[event][norm_h] = {
                    "fdr": float(f.get('away_fdr', f.get('team_a_difficulty', 3.0))),
                    "team_fdr": float(f.get('home_fdr', f.get('team_h_difficulty', 3.0))),
                    "is_home": True
                }
                future_fixture_lookup[event][norm_a] = {
                    "fdr": float(f.get('home_fdr', f.get('team_h_difficulty', 3.0))),
                    "team_fdr": float(f.get('away_fdr', f.get('team_a_difficulty', 3.0))),
                    "is_home": False
                }

    max_total_pts = max(float(df['total_points'].max()), 1.0)
    max_ict = max(float(df['ict_index'].max()), 1.0)
    max_xgi = max(float(df['expected_goal_involvements'].max()), 1.0)

    historical_scores = df['history_past'].apply(compute_historical_pedigree) if 'history_past' in df.columns else 0.0

    df['pedigree_score'] = (
        0.35 * (df['total_points'] / max_total_pts) +
        0.30 * historical_scores + 
        0.25 * (df['ict_index'] / max_ict) +
        0.10 * (df['expected_goal_involvements'] / max_xgi)
    )

    def calculate_horizon_metrics(row):
        pos = str(row.get('position', 'MID')).upper()
        team_name = str(row.get('team_name', ''))
        norm_team = normalize_team_name(team_name)
        minutes = float(row.get('minutes', 0.0) or 0.0)
        total_points = float(row.get('total_points', 0.0) or 0.0)
        
        if minutes < 300 and total_points < 20:
            return pd.Series([0.0, {f"GW{gw}": 0.0 for gw in target_gws}, 0.0, 0.0, 0.0, 0.0, 0.0])

        starts = float(row.get('starts', 0.0) or 0.0)

        min_confidence = min(1.0, minutes / 1500.0)
        starts_confidence = min(1.0, starts / 30.0)
        min_confidence = min(min_confidence, starts_confidence)
        base_xg_90 = float(row.get('expected_goals_per_90', 0.15) or 0.15) * min_confidence
        base_xa_90 = float(row.get('expected_assists_per_90', 0.10) or 0.10) * min_confidence

        defcon_total = float(row.get('defcon', 0.0) or 0.0)
        total_cbi = float(row.get('clearances_blocks_interceptions', 0.0) or 0.0)
        total_tackles = float(row.get('tackles', 0.0) or 0.0)
        total_recoveries = float(row.get('recoveries', 0.0) or 0.0)
        total_saves = float(row.get('saves', 0.0) or 0.0)

        if pos == 'GKP':
            raw_dc_per_90 = 0.0
            if starts < 28:
                raw_saves_per_90 = ((total_saves / minutes) * 90.0) if minutes > 0 else 0.0
                credibility = min(1.0, starts / 15.0)
                raw_saves_per_90 = (raw_saves_per_90 * credibility) + (3.0 * (1.0 - credibility))
            else:
                raw_saves_per_90 = (total_saves / starts) if starts > 0 else 0.0
        elif pos in ['MID', 'FWD']:
            raw_saves_per_90 = 0.0
            if starts < 28:
                derived_dc = total_tackles + total_cbi + total_recoveries
                raw_dc_per_90 = ((derived_dc / minutes) * 90.0) if minutes > 0 else 0.0
                credibility = min(1.0, starts / 15.0)
                raw_dc_per_90 = (raw_dc_per_90 * credibility) + (3.5 * (1.0 - credibility))
            else:
                raw_dc_per_90 = ((total_cbi / starts) + (total_tackles / starts) + (total_recoveries / starts)) if starts > 0 else 0.0
        else: # DEF
            raw_saves_per_90 = 0.0
            if starts < 28:
                raw_dc_per_90 = ((defcon_total / minutes) * 90.0) if minutes > 0 else 0.0
                credibility = min(1.0, starts / 15.0)
                raw_dc_per_90 = (raw_dc_per_90 * credibility) + (3.5 * (1.0 - credibility))
            else:
                raw_dc_per_90 = ((total_cbi / starts) + (total_tackles / starts)) if starts > 0 else 0.0

        pedigree = float(row.get('pedigree_score', 0.1) or 0.1)
        pedigree_multiplier = 0.92 + (pedigree * 0.16)

        upcoming_fixtures = row.get('upcoming_fixtures', {})
        if not isinstance(upcoming_fixtures, dict):
            upcoming_fixtures = {}

        gw_xp_map = {}

        for gw in target_gws:
            gw_key = f"GW{gw}"

            if gw == start_gw and norm_team in gw_start_fixture_lookup:
                ctx = gw_start_fixture_lookup[norm_team]
                cs_prob = ctx["cs_prob"]
                fdr = float(ctx["fdr"])
                is_home = ctx.get("is_home", True)
            else:
                if gw in future_fixture_lookup and norm_team in future_fixture_lookup[gw]:
                    fix_ctx = future_fixture_lookup[gw][norm_team]
                    fdr = fix_ctx["fdr"]
                    team_fdr = fix_ctx["team_fdr"]
                    opp_fdr = fdr
                    is_home = fix_ctx.get("is_home", True)
                else:
                    fix_info = upcoming_fixtures.get(gw_key, {})
                    team_disp = str(fix_info.get('team_display', ''))
                    is_home = '(h)' in team_disp.lower()
                    fdr = float(fix_info.get('team_fdr', fix_info.get('fdr', 3.0)))
                    team_fdr = fdr
                    opp_fdr = fdr
                
                cs_prob = max(0.10, min(0.60, 0.30 + ((opp_fdr - team_fdr) * 0.05)))

            fdr_dc_multiplier = max(0.90, min(1.45, 1.0 + (fdr - 3.0) * 0.20))
            fdr_multiplier = get_fdr_multiplier(fdr, is_home)
            appearance_xp = 2.0 * min_confidence

            predicted_xdc = raw_dc_per_90 * fdr_dc_multiplier
            predicted_saves = raw_saves_per_90 * fdr_dc_multiplier

            if pos == 'FWD':
                match_event_xp = appearance_xp + (base_xg_90 * 4.0 * fdr_multiplier) + (base_xa_90 * 3.0 * fdr_multiplier) + ((raw_dc_per_90 / 12.0) * 2.0)
                ceiling_limit = 10.5
            elif pos == 'MID':
                match_event_xp = appearance_xp + (base_xg_90 * 5.0 * fdr_multiplier) + (base_xa_90 * 3.0 * fdr_multiplier) + (cs_prob * 1.0 * min_confidence) + ((raw_dc_per_90 / 12.0) * 2.0)
                ceiling_limit = 8.5
            elif pos == 'DEF':
                match_event_xp = appearance_xp + (cs_prob * 4.0 * min_confidence * fdr_multiplier) + (base_xg_90 * 6.0 * fdr_multiplier) + (base_xa_90 * 3.0 * fdr_multiplier) + ((raw_dc_per_90 / 10.0) * 2.0) - ((1.0 - cs_prob) * 0.5)
                ceiling_limit = 8.0
            else: # GKP
                match_event_xp = appearance_xp + (cs_prob * 4.0 * min_confidence * fdr_multiplier) + (predicted_saves / 3.0) - ((1.0 - cs_prob) * 0.5)
                ceiling_limit = 7.5

            model_xp = match_event_xp * pedigree_multiplier
            capped_model_xp = min(model_xp, ceiling_limit)

            gw_final_xp = round(max(0.0, capped_model_xp), 2)
            gw_xp_map[gw_key] = gw_final_xp

        immediate_xp = gw_xp_map.get(f"GW{start_gw}", 0.0)
        primary_fdr_mult = max(0.7, 1.15 - (float(row.get('fdr', 3.0)) - 2.0) * 0.10)

        return pd.Series([
            immediate_xp,
            gw_xp_map,
            round(base_xg_90 * primary_fdr_mult * (1.0 + (pedigree * 0.2)), 2),
            round(base_xa_90 * primary_fdr_mult * (1.0 + (pedigree * 0.2)), 2),
            round(raw_dc_per_90, 2),
            round(raw_dc_per_90 * (1.0 + (float(row.get('fdr', 3.0)) - 3.0) * 0.20), 2),
            round(raw_saves_per_90, 2)
        ])

    df[['predicted_xP', 'predicted_xp_by_gw', 'predicted_xg', 'predicted_xa', 'predicted_dc_per_90', 'predicted_xDC', 'predicted_saves_per_90']] = df.apply(calculate_horizon_metrics, axis=1)
    df['predicted_points'] = df['predicted_xP']

    predictions_df = df.sort_values(
        by=['predicted_xP', 'total_points', 'ict_index'],
        ascending=[False, False, False]
    )

    predictions_df.to_json("fpl_predictions_latest.json", orient="records", indent=2)
    print(f"[Success] Generated predictions for {len(predictions_df)} players across GWs {target_gws}.")
    return predictions_df

if __name__ == "__main__":
    generate_predictions(start_gw=None, max_horizon=5)