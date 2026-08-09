import pandas as pd
import json

def generate_features(df):
    """
    Processes the DataFrame loaded by fetch_fpl_data.py to calculate predictive features, 
    ensuring all original metrics are kept and enhanced with new derived values.
    """
    print("[Phase 1] Starting Feature Engineering...")

    if df.empty:
        print("[Phase 1 CRITICAL FAILURE] Input DataFrame is empty.")
        return pd.DataFrame()

    preserved_fields = [
        'web_name', 'team_name', 'position', 
        'now_cost', 'total_points', 'event_points',
        'form', 'selected_by_percent', 'ict_index', 
        'expected_goal_involvements'
    ]

    # Convert numeric fields that FPL returns as strings (ict_index, form, xG, xA)
    for col in ['ict_index', 'form', 'expected_goals', 'expected_assists', 'expected_goal_involvements']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Calculate Expected Goal Involvement (xGI) per 90 mins safely
    def calculate_xgi_per_90(row):
        minutes = row.get('minutes', 0)
        if pd.isna(minutes) or minutes <= 0:
            return 0.0
        
        xg = float(row.get('expected_goals', 0.0) or 0.0)
        xa = float(row.get('expected_assists', 0.0) or 0.0)
        
        xgi_total = xg + xa
        if xgi_total == 0.0 and 'expected_goal_involvements' in row:
            xgi_total = float(row.get('expected_goal_involvements', 0.0) or 0.0)
        elif xgi_total == 0.0 and 'xGI_per_90' in row:
            return float(row['xGI_per_90'])

        return (xgi_total / minutes) * 90.0

    df['xGI_per_90'] = df.apply(calculate_xgi_per_90, axis=1)

    if 'now_cost_m' not in df.columns and 'now_cost' in df.columns:
        df['now_cost_m'] = df['now_cost'] / 10.0

    def calculate_value_xgi(row):
        cost_m = float(row.get('now_cost_m', 0.0) or 0.0)
        if cost_m > 0:
            return float(row['xGI_per_90']) / cost_m
        return 0.0

    df['value_xGI'] = df.apply(calculate_value_xgi, axis=1)

    output_cols = preserved_fields + [
        'now_cost_m', 'minutes', 'expected_goals', 'expected_assists', 
        'xGI_per_90', 'value_xGI'
    ]
    
    final_output_cols = [col for col in output_cols if col in df.columns]

    if not final_output_cols:
        print("[Phase 1 CRITICAL FAILURE] No target columns found after feature processing.")
        return pd.DataFrame()

    output_df = df[final_output_cols].copy()
    output_df.to_json("fpl_features.json", orient="records", indent=2)
    print(f"\n[Phase 1 SUCCESS] Feature dataset saved ({len(output_df)} records): fpl_features.json")
    return output_df