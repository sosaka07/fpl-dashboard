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
dynamic_fdr.py / validate_recent_form.py
        ↓
update_fixture_calibration.py
        ↓
predict_fixtures.py / audit_fixture_model.py / archive_fixture_snapshots.py
        ↓
build_relative_fdr_inputs.py
        ↓
generate_predictions.py
        ↓
build_fdr_matrix.py / gen_team.py / regression_pipeline_contracts.py
        ↓
Streamlit
```

## Model boundaries

### Fixture model

`predict_fixtures.py` owns fixture expected goals, result probabilities and exact
score predictions. When `fixture_strength_model.json` is active, its final head
is implemented by `models/fixture_strength.py` and `models/fixture_production.py`:

- regularized team attack/defence and home advantage fitted to dated matches;
- 380 previous-season matches plus completed current-season matches before the target GW;
- half-life and regularization selected on last season's later rounds;
- a frozen 50/50 blend of learned and cached market goal rates;
- a frozen 50/50 blend of model and market H/D/A probabilities;
- one normalized joint score grid for H/D/A, goals, clean sheets, totals,
  concession penalties and conditional score selection.

Normal runs refit team strengths from prior completed matches without retuning
the recipe. Validation results and configuration are retained in the model JSON.
Player formulas and the optimizer are unchanged; player projections naturally
consume the refreshed fixture context.

The existing component engine remains available as explicit legacy diagnostics
and as the fallback when no active trained model is installed. It combines:

- previous-season team baseline;
- FDR/team context;
- top-player xG/xA attacking quality;
- clean-sheet defensive context;
- meaningful H2H;
- live current-season team form;
- bookmaker 1X2, totals and Asian-spread signals.

In that legacy fallback, market information anchors goal rates. Direct market authority
depends on the market/form regime: baseline 40% aligned, 20% neutral, 0% in
conflict. Bounded changes require chronological validation; zero direct outcome
weight does not remove market information already present in goal-rate inputs.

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

`utils/prediction_archive.py` rejects unknown, naive and post-cutoff timestamps.
Player snapshots use a recorded official deadline when available, otherwise the
first kickoff (that fallback does not prove compliance with the FPL deadline).
Fixture diagnostics can be recovered from timestamped full snapshots only when
the archived forecast identity matches. Recovery enriches evaluation without
rewriting historical predictions.

`utils/calibration_validation.py` separates fitting from later-gameweek evaluation
for lambda, source weights, market gates, totals dispersion and confidence.
Lambda factors are fitted against raw lambdas because production applies them
to raw lambdas. Failed candidates retain the documented neutral/default values.
`replay_model_validation.py` keeps experimental outcome blends, joint score
models, minutes/DefCon diagnostics and a feasible historical team baseline in
separate reports; it never promotes those experiments automatically.

`train_fixture_strength.py` selects a small model grid on previous-season GW29–38,
selects a market recipe on current GW2–7, and evaluates it separately on GW8–10.
`--promote` writes the model only after its probability, accuracy, score and goal
error checks pass. This historical validation window has been inspected before;
its modest gains do not establish statistical significance or future accuracy.
Legacy calibration factors are not applied a second time to the trained joint head.

Pipeline-generated team snapshots have an immutable content identity under
`team_prediction_snapshots/`. Their role is explicitly pipeline generation;
legacy `official`/`displayed_final` aliases do not prove which team a user viewed.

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
