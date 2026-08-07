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

    # Essential fields to preserve for dashboard rendering & scoring
    preserved_fields = [
        'web_name', 'team_name', 'position', 
        'now_cost', 'total_points', 'event_points',
        'form', 'selected_by_percent', 'ict_index', 
        'expected_goal_involvements'
    ]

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

    # Ensure 'now_cost_m' exists before calculating value
    if 'now_cost_m' not in df.columns and 'now_cost' in df.columns:
        df['now_cost_m'] = df['now_cost'] / 10.0

    # Value Metric (xGI per million cost)
    def calculate_value_xgi(row):
        cost_m = float(row.get('now_cost_m', 0.0) or 0.0)
        if cost_m > 0:
            return float(row['xGI_per_90']) / cost_m
        return 0.0

    df['value_xGI'] = df.apply(calculate_value_xgi, axis=1)

    # Output selection schema - including preserved metrics and calculated values
    output_cols = preserved_fields + [
        'now_cost_m', 'minutes', 'expected_goals', 'expected_assists', 
        'xGI_per_90', 'value_xGI'
    ]
    
    # Filter to only keep columns that actually exist in the DataFrame
    final_output_cols = [col for col in output_cols if col in df.columns]

    if not final_output_cols:
        print("[Phase 1 CRITICAL FAILURE] No target columns found after feature processing.")
        return pd.DataFrame()

    # Save output to clean JSON file
    output_df = df[final_output_cols].copy()
    output_df.to_json("fpl_features.json", orient="records", indent=2)
    print(f"\n[Phase 1 SUCCESS] Feature dataset saved ({len(output_df)} records): fpl_features.json")
    return output_df

if __name__ == "__main__":
    try:
        from fetch_fpl_data import fetch_fpl_data
        sample_df = fetch_fpl_data()
    except ImportError:
        sample_df = pd.DataFrame([{
            "web_name": "Haaland", "team_name": "MCI", "position": "FWD",
            "now_cost": 155, "total_points": 239, "event_points": 0,
            "form": 0.0, "selected_by_percent": 75.3, "ict_index": 302.3,
            "expected_goal_involvements": 28.17, "minutes": 2500, 
            "expected_goals": 22.0, "expected_assists": 6.17
        }])
    
    generate_features(sample_df)
