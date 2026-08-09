import pandas as pd

df = pd.read_json("fpl_fixture_predictions.json")
print("Columns:", df.columns.tolist())

# Check possible Gameweek columns
gw_col = next((c for c in ['event', 'gameweek', 'gw', 'Event', 'round'] if c in df.columns), None)
if gw_col:
    print(f"Detected GW Column: '{gw_col}'")
    print("Unique GW Values:", sorted(df[gw_col].dropna().unique().tolist()))
else:
    print("CRITICAL: No Gameweek column detected in fpl_fixture_predictions.json!")