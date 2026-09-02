# FPL Predictor Architecture

## Data flow

`run_pipeline.py` is the authoritative weekly entry point.

```text
fetch_fpl_data.py
        ↓
update_model_calibration.py
        ↓
generate_features.py
        ↓
odds_calibration.py
        ↓
predict_fixtures.py
        ↓
update_fixture_calibration.py
        ↓
generate_predictions.py
        ↓
gen_team.py
        ↓
Streamlit
```

## Model boundaries

### Fixture model

`predict_fixtures.py` owns fixture expected goals, result probabilities and exact
score predictions. The fixture model combines:

- previous-season team baseline;
- FDR/team context;
- top-player xG/xA attacking quality;
- clean-sheet defensive context;
- meaningful H2H;
- live current-season team form;
- bookmaker 1X2, totals and Asian-spread signals.

Market information is intentionally the dominant anchor.

### Player model

`generate_predictions.py` owns player xP and supporting player projections.

Its main evidence streams are:

- historical player rates;
- preseason/current context;
- current-season role and minutes evidence;
- current fixture expected goals and clean-sheet context;
- expected DefCon value;
- availability and discipline.

The model is position-aware and produces separate display/raw/optimizer outputs
where required.

### Calibration

`update_model_calibration.py` and `update_fixture_calibration.py` evaluate archived
predictions against completed outcomes.

Calibration must remain anti-leakage:

- only completed prior Gameweeks may affect future predictions;
- pre-deadline prediction snapshots are the comparison baseline;
- perfect-hindsight teams are evaluation benchmarks only.

## UI boundaries

`predictions.py` and the files under `pages/` display or optimize already-generated model
outputs. They should not create a second independent football prediction model.

Shared helpers:

- `utils/common.py` — equivalent pure-Python helpers;
- `utils/text.py` — generic text/player matching normalization;
- `utils/ui.py` — shared Streamlit table/CSS rendering.

Page-specific styles:

- `styles/team.css`;
- `styles/transfers.css`.

## Safety rules for future changes

1. Keep player/team-specific aliases separate from prediction logic.
2. Do not hardcode scorelines, players, teams or fixtures to improve one result.
3. Keep fixture and player calibration based only on information available before
   the prediction target.
4. Do not change locked model weights simply to make predictions look more varied.
5. After structural refactors, run the complete pipeline before continuing.

## Dashboard decision diagnostics

The main player table exposes three UI diagnostics from already-generated model
outputs:

- `Expected Mins` — the model's expected playing time for the next fixture;
- `Decision xP` — the xP value consumed by optimization/transfer decisions;
- `xP Δ` — `Decision xP - Pred xP`, shown on position-specific views.

These fields are display-only in the dashboard. They do not alter player xP,
fixture predictions, optimizer formulas or transfer rules.
