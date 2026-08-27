# Weekly Runbook

## Normal run

```powershell
python run_pipeline.py
```

This refreshes data, calibration, odds, fixture predictions, player predictions,
the optimal team and then launches Streamlit.

## Reuse existing bookmaker odds

```powershell
python run_pipeline.py --skip-odds
```

Use this when a fresh Odds API request is unnecessary.

## Run without launching Streamlit

```powershell
python run_pipeline.py --no-app
```

Both options can be combined:

```powershell
python run_pipeline.py --skip-odds --no-app
```

## Odds API key

The pipeline expects the key in the Windows environment variable:

```text
ODDS_API_KEY
```

Once that environment variable has been saved permanently, no API key needs to
be pasted into source code on each run.

## What a successful run should produce

The pipeline should complete its required stages in order and refresh the
project's generated JSON outputs before Streamlit starts.

If a required stage fails, fix that error before trusting downstream predictions.
Do not continue with partially regenerated model outputs.
