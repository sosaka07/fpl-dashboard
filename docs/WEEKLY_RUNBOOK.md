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

## Offline calibration review and team exports

These commands reuse the existing local features, actuals and market cache.
They do not refresh the Odds API or fetch FPL data. Run from the project root:

```powershell
python -X utf8 update_model_calibration.py
python -X utf8 update_fixture_calibration.py --local-only --before-gw 11
python -X utf8 replay_model_validation.py
python -X utf8 predict_fixtures.py --local-only
python -X utf8 audit_fixture_model.py
python -X utf8 generate_predictions.py
python -X utf8 build_fdr_matrix.py
python -X utf8 export_optimal_horizons.py
python -X utf8 regression_pipeline_contracts.py
python -X utf8 -m unittest discover -s tests -v
```

`--before-gw` must match the upcoming target GW. The horizon exporter currently
implements the requested GW11, GW11–15 and GW11–19 review. Those exports represent
one fixed squad with weekly lineups and captaincy, without transfers or chips.
Cached inputs may become stale; offline regeneration does not refresh injury
news, prices or fixtures. Use the normal runner when fresh data is wanted.

## Two-season fixture model

The installed `fixture_strength_model.json` activates the learned fixture head.
The normal runner automatically refits strengths on completed prior matches;
the market blend and regularization recipe stay frozen. No extra paid data is
needed beyond whatever odds-refresh mode was already selected for the runner.

To reproduce selection and validation entirely offline:

```powershell
python -X utf8 train_fixture_strength.py
```

Add `--promote` to install a passing candidate. This selection script intentionally
reproduces the original GW2–7 development/GW8–10 validation experiment; it does
not silently move the holdout or retune against later results. The trained
prediction head itself can refit for later target GWs automatically. An inactive
model configuration restores the legacy fixture head without changing pages.

`smoke_test_model_pages.py` runs the dashboard and pages against temporary copies,
blocking HTTP calls and preserving real user/history files. Streamlit's test
runner requires permission to create local sockets in restricted environments.
