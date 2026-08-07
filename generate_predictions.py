import math
import json
import os
import pandas as pd
import numpy as np
from scipy.stats import poisson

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

def generate_predictions():
    print("[Phase 2] Executing Advanced Venue & FDR-Scaled DC/90 Expected Points Engine...")
    
    try:
        df = pd.read_json("fpl_features.json")
    except Exception as e:
        print(f"[Phase 2 CRITICAL FAILURE] Could not load fpl_features.json: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    fixture_df = pd.DataFrame()
    try:
        fixture_df = pd.read_json("fpl_fixture_predictions.json")
    except Exception:
        pass

    # 1. Load matches.json for H2H and recent match history
    all_matches = []
    try:
        with open("matches.json", "r") as f:
            all_matches = json.load(f)
    except Exception:
        pass

    # 2. Parse individual team JSON files for Home vs Away splits
    team_venue_stats = {}
    teams_list = df['team_name'].dropna().unique()
    
    league_all_goals = []

    for team in teams_list:
        safe_name = team.lower().replace(" ", "_").replace("&", "").replace("-", "_") + ".json"
        team_file_path = os.path.join("teams", safe_name)
        
        home_goals_scored = []
        home_goals_conceded = []
        away_goals_scored = []
        away_goals_conceded = []
        
        if os.path.exists(team_file_path):
            try:
                with open(team_file_path, "r") as tf:
                    t_matches = json.load(tf)
                    for m in t_matches:
                        is_home = str(m.get('venue', '')).lower() == 'home'
                        scored = float(m.get('goals_scored', 0) or 0)
                        conceded = float(m.get('goals_conceded', 0) or 0)
                        
                        league_all_goals.append(scored)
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
        
        team_venue_stats[team] = {
            "home_att": max(0.4, h_att),
            "home_def": max(0.4, h_def),
            "away_att": max(0.4, a_att),
            "away_def": max(0.4, a_def)
        }

    league_avg_goals = np.mean(league_all_goals) / 2.0 if league_all_goals else 1.35

    # 3. Build H2H Lookups from matches.json
    h2h_lookup = {}
    for m in all_matches:
        t1 = str(m.get('team_a', ''))
        t2 = str(m.get('team_b', ''))
        if t1 and t2:
            t1_score = float(m.get('team_a_goals', 0) or 0)
            t2_score = float(m.get('team_b_goals', 0) or 0)
            h2h_lookup[(t1, t2)] = {"t1_goals": t1_score, "t2_goals": t2_score}
            h2h_lookup[(t2, t1)] = {"t1_goals": t2_score, "t2_goals": t1_score}

    # 4. Generate Advanced Poisson Fixture Lookup with Venue & H2H Adjustments
    fixture_lookup = {}
    if not fixture_df.empty and 'home_team' in fixture_df.columns and 'away_team' in fixture_df.columns:
        for _, f in fixture_df.iterrows():
            h_team = str(f.get('home_team', ''))
            a_team = str(f.get('away_team', ''))
            
            h_stats = team_venue_stats.get(h_team, {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0})
            a_stats = team_venue_stats.get(a_team, {"home_att": 1.2, "home_def": 1.0, "away_att": 1.0, "away_def": 1.0})
            
            base_h_xg = (h_stats["home_att"] + a_stats["away_def"]) / 2.0
            base_a_xg = (a_stats["away_att"] + h_stats["home_def"]) / 2.0
            
            h2h_data = h2h_lookup.get((h_team, a_team))
            if h2h_data:
                h2h_h_factor = max(0.8, min(1.2, (h2h_data["t1_goals"] + 1.0) / (h2h_data["t2_goals"] + 1.0)))
                base_h_xg *= h2h_h_factor
                base_a_xg /= h2h_h_factor

            h_xg = max(0.2, float(f.get('predicted_home_xg', base_h_xg)))
            a_xg = max(0.2, float(f.get('predicted_away_xg', base_a_xg)))
            
            h_cs_prob = float(poisson.pmf(0, a_xg))
            a_cs_prob = float(poisson.pmf(0, h_xg))
            
            fixture_lookup[h_team] = {"cs_prob": h_cs_prob, "expected_xg": h_xg}
            fixture_lookup[a_team] = {"cs_prob": a_cs_prob, "expected_xg": a_xg}
    else:
        for team in teams_list:
            est_cs = float(poisson.pmf(0, league_avg_goals))
            fixture_lookup[team] = {"cs_prob": est_cs, "expected_xg": league_avg_goals}

    # Establish Pedigree & Baseline Quality Tier
    max_total_pts = max(float(df['total_points'].max()), 1.0)
    max_ict = max(float(df['ict_index'].max()), 1.0)
    max_xgi = max(float(df['expected_goal_involvements'].max()), 1.0)

    historical_scores = df['history_past'].apply(compute_historical_pedigree)

    df['pedigree_score'] = (
        0.35 * (df['total_points'] / max_total_pts) +
        0.30 * historical_scores +  
        0.25 * (df['ict_index'] / max_ict) +
        0.10 * (df['expected_goal_involvements'] / max_xgi)
    )

    def calculate_single_gw_metrics(row):
        pos = str(row.get('position', 'MID')).upper()
        team_name = str(row.get('team_name', ''))
        minutes = float(row.get('minutes', 0.0) or 0.0)
        total_points = float(row.get('total_points', 0.0) or 0.0)
        
        # 1. Robust Minutes Filter to avoid low-sample anomalies
        if minutes < 300 and total_points < 20:
            return pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # 2. Minutes Confidence Shrinkage Factor
        min_confidence = min(1.0, minutes / 1500.0)

        base_xg_90 = float(row.get('expected_goals_per_90', 0.15)) * min_confidence
        base_xa_90 = float(row.get('expected_assists_per_90', 0.10)) * min_confidence

        # 3. Position-Aware DEFCON/90 & Saves/90 Calculation
        position = str(row.get('position', '')).upper()
        starts = float(row.get('starts', 0.0) or 0.0)
        minutes = float(row.get('minutes', 0.0) or 0.0)
        
        defcon_total = float(row.get('defcon', 0.0) or 0.0)
        total_cbi = float(row.get('clearances_blocks_interceptions', 0.0) or 0.0)
        total_tackles = float(row.get('tackles', 0.0) or 0.0)
        total_recoveries = float(row.get('recoveries', 0.0) or 0.0)
        total_saves = float(row.get('saves', 0.0) or 0.0)

        if position == 'GKP':
            raw_dc_per_90 = 0.0
            # Goalkeeper Saves per 90 / Match logic matching starts threshold
            if starts < 28:
                raw_saves_per_90 = ((total_saves / minutes) * 90.0) if minutes > 0 else 0.0
                credibility_weight = min(1.0, starts / 15.0)
                raw_saves_per_90 = (raw_saves_per_90 * credibility_weight) + (3.0 * (1.0 - credibility_weight))
            else:
                raw_saves_per_90 = (total_saves / starts) if starts > 0 else 0.0
        elif position in ['MID', 'FWD']:
            raw_saves_per_90 = 0.0
            if starts < 28:
                derived_defcon = total_tackles + total_cbi + total_recoveries
                raw_dc_per_90 = ((derived_defcon / minutes) * 90.0) if minutes > 0 else 0.0
                credibility_weight = min(1.0, starts / 15.0)
                raw_dc_per_90 = (raw_dc_per_90 * credibility_weight) + (3.5 * (1.0 - credibility_weight))
            else:
                raw_dc_per_90 = ((total_cbi / starts) + (total_tackles / starts) + (total_recoveries / starts)) if starts > 0 else 0.0
        else: # DEF
            raw_saves_per_90 = 0.0
            if starts < 28:
                raw_dc_per_90 = ((defcon_total / minutes) * 90.0) if minutes > 0 else 0.0
                credibility_weight = min(1.0, starts / 15.0)
                raw_dc_per_90 = (raw_dc_per_90 * credibility_weight) + (3.5 * (1.0 - credibility_weight))
            else:
                raw_dc_per_90 = ((total_cbi / starts) + (total_tackles / starts)) if starts > 0 else 0.0

        # 4. FDR-Scaled xDC Logic
        fdr = float(row.get('fdr', 3.0))
        fdr_dc_multiplier = 1.0 + (fdr - 3.0) * 0.20
        fdr_dc_multiplier = max(0.90, min(1.45, fdr_dc_multiplier))

        predicted_xdc = raw_dc_per_90 * fdr_dc_multiplier
        predicted_saves_metric = raw_saves_per_90 * fdr_dc_multiplier

        fdr_multiplier = max(0.7, 1.15 - (fdr - 2.0) * 0.1)

        fix_ctx = fixture_lookup.get(team_name, {"cs_prob": 0.25, "expected_xg": 1.35})
        cs_prob = fix_ctx.get("cs_prob", 0.25)

        appearance_xp = 2.0 * min_confidence

        # 5. Position-Specific Logic Execution (Aligning to official FPL Rules)
        if pos == 'FWD':
            goal_xp = base_xg_90 * 4.0 * fdr_multiplier
            assist_xp = base_xa_90 * 3.0 * fdr_multiplier
            dc_xp = (raw_dc_per_90 / 12.0) * 2.0  # Rule: 12 DC = 2 pts
            match_event_xp = appearance_xp + goal_xp + assist_xp + dc_xp
            ceiling_limit = 10.5

        elif pos == 'MID':
            goal_xp = base_xg_90 * 5.0 * fdr_multiplier
            assist_xp = base_xa_90 * 3.0 * fdr_multiplier
            cs_xp = cs_prob * 1.0 * min_confidence # Rule: 1 pt
            dc_xp = (raw_dc_per_90 / 12.0) * 2.0  # Rule: 12 DC = 2 pts
            match_event_xp = appearance_xp + goal_xp + assist_xp + cs_xp + dc_xp
            ceiling_limit = 8.5

        elif pos == 'DEF':
            cs_xp = cs_prob * 4.0 * min_confidence * fdr_multiplier
            goal_xp = base_xg_90 * 6.0 * fdr_multiplier
            assist_xp = base_xa_90 * 3.0 * fdr_multiplier
            dc_xp = (raw_dc_per_90 / 10.0) * 2.0 # Rule: 10 DC = 2 pts
            conceded_penalty = -1.0 * ((1.0 - cs_prob) * 0.5) # Penalty for conceded
            
            match_event_xp = appearance_xp + cs_xp + goal_xp + assist_xp + dc_xp + conceded_penalty
            ceiling_limit = 8.0

        elif pos == 'GKP':
            cs_xp = cs_prob * 4.0 * min_confidence * fdr_multiplier
            save_xp = (predicted_saves_metric / 3.0) # Rule: 3 saves = 1 pt
            conceded_penalty = -1.0 * ((1.0 - cs_prob) * 0.5) # Rule: -1 pt per 2 goals
            
            match_event_xp = appearance_xp + cs_xp + save_xp + conceded_penalty
            ceiling_limit = 7.5

        # 6. Recalibrate Pedigree with Dampened Multiplier Curve
        pedigree = float(row.get('pedigree_score', 0.1))
        pedigree_multiplier = 0.85 + (pedigree * 0.30)

        # Apply multiplier to raw model output
        model_xp = match_event_xp * pedigree_multiplier

        # Apply the position-specific ceiling limit to the model output
        capped_model_xp = min(model_xp, ceiling_limit)

        # 7. Final Blend: Model Output (Fixture specific) + Historical Anchor (PPM)
        ppm = float(row.get('points_per_match', row.get('points_per_game', 0.0)) or 0.0)
        
        # We average them to get the final Predicted xP
        final_xp = (capped_model_xp + ppm) / 2.0

        # 8. Final Expected Volume Metrics
        pred_xg = round(base_xg_90 * fdr_multiplier * (1.0 + (pedigree * 0.2)), 2)
        pred_xa = round(base_xa_90 * fdr_multiplier * (1.0 + (pedigree * 0.2)), 2)
        final_dc_per_90 = round(raw_dc_per_90, 2)
        final_xdc = round(predicted_xdc, 2)
        final_saves_per_90 = round(raw_saves_per_90, 2)

        return pd.Series([
            round(max(0.0, final_xp), 2),
            pred_xg,
            pred_xa,
            final_dc_per_90,
            final_xdc,
            final_saves_per_90
        ])

    df[['predicted_xP', 'predicted_xg', 'predicted_xa', 'predicted_dc_per_90', 'predicted_xDC', 'predicted_saves_per_90']] = df.apply(calculate_single_gw_metrics, axis=1)
    
    predictions_df = df.sort_values(
        by=['predicted_xP', 'total_points', 'ict_index'], 
        ascending=[False, False, False]
    )
    
    predictions_df.to_json("fpl_predictions_latest.json", orient="records", indent=2)
    print(f"[Success] Generated true 25/26 DC/90, Saves/90, FDR-scaled xDC, and PPM-blended xP for {len(predictions_df)} players.")
    return predictions_df

if __name__ == "__main__":
    generate_predictions()