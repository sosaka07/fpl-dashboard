"""Create additive player features from the fetched FPL dataset.

Feature generation must preserve every upstream column and only append/normalize
derived fields. It must not silently drop newly fetched fields.

This stage does not calculate the final player xP."""

import pandas as pd
from utils.common import atomic_write_text

def generate_features(df,output_file='fpl_features.json'):
    """
    Processes the DataFrame loaded by fetch_fpl_data.py to calculate predictive features, 
    ensuring all original metrics are kept and enhanced with new derived values.
    """
    print("[Phase 1] Starting Feature Engineering...")

    if df.empty:
        print("[Phase 1 CRITICAL FAILURE] Input DataFrame is empty.")
        return pd.DataFrame()

    # Keep every upstream field from fetch_fpl_data.py.
    # Feature engineering should ADD derived values without stripping:
    # history, fixtures/FDR, defensive data, or live availability/injury fields.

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
    # Preserve every upstream field exactly as intended.
    #
    # Feature engineering is additive: keep the complete upstream dataframe and
    # only append/normalize the derived values calculated above.
    output_df = df.copy()
    # [KEYWORD: ATOMIC_FEATURE_PUBLICATION] Share the same Windows-safe writer
    # as fetching, calibration, prediction and archive publication.
    atomic_write_text(output_file,output_df.to_json(orient='records',indent=2))
    print(f"\n[Phase 1 SUCCESS] Feature dataset saved ({len(output_df)} records): {output_file}")
    return output_df

def main():
    """
    Run feature engineering as a standalone pipeline step.

    fetch_fpl_data.py already creates/refreshed `fpl_features.json`.
    This step reads that fresh upstream dataset, adds/normalizes the derived
    feature columns, and writes the enriched dataset back to the same file.

    This makes:
        python generate_features.py
    perform real work instead of exiting successfully without calling
    generate_features().
    """
    input_file = "fpl_features.json"

    try:
        df = pd.read_json(input_file)
    except FileNotFoundError:
        print(
            f"[Phase 1 CRITICAL FAILURE] {input_file} was not found. "
            "Run fetch_fpl_data.py first."
        )
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"[Phase 1 CRITICAL FAILURE] Could not read {input_file}: {exc}"
        )
        raise SystemExit(1)

    output_df = generate_features(df)

    if output_df.empty:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
