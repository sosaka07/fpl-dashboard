# Two-season fixture model — implementation and evidence

The trained fixture head is installed and active. It learns from 380 completed
2025/26 league matches and 100 completed 2026/27 matches. The first production
target is GW11. It uses no new external data or paid API requests.

## What changed

`models/fixture_strength.py` estimates each team's attack and defence plus league
scoring level and home advantage using a penalized Poisson likelihood. Older
matches receive less weight. Sparse teams shrink toward the league prior;
unknown/promoted teams receive no hardcoded club adjustment.

Last-season rolling evaluation selected a 180-day half-life, regularization 24
and a bounded, shrunk low-score dependence correction. A current-season
development comparison selected a 50/50 blend of learned and cached market goal
rates, followed by a 50/50 combination of the resulting model and market outcome
probabilities. Outcome masses reweight one joint score grid; goals, clean sheets,
totals, concession penalties and representative scores are all derived from it.

This replaces the production fixture head's layered score heuristics and avoids
independently adjusting outputs that should describe the same match. The legacy
component estimates remain explicitly nested under `legacy_fixture_forecast`.
An inactive model configuration restores the legacy head. The public prediction
keys used by the pages remain available.

## Historical comparison

Model settings were selected on previous-season GW29–38 using fits that excluded
each predicted round. The market recipe was selected on current GW2–7, requiring
no loss of outcome accuracy and better Brier/log loss before selecting score
likelihood. GW8–10 was evaluated separately. Every current-season forecast used
all previous-season matches and only earlier current-season GWs.

| Metric, same 90 GW2–10 fixtures | Archived forecast | New chronological replay |
|---|---:|---:|
| Exact-score hits | 5/90 | 10/90 |
| Correct H/D/A picks | 43/90 | 43/90 |
| Multiclass Brier, lower is better | 0.613354 | 0.609759 |
| Outcome log loss, lower is better | 1.021583 | 1.017292 |
| Mean absolute goals error per team | 0.958389 | 0.945281 |
| Clean-sheet Brier | 0.195343 | 0.195882 |

Goal error improves approximately 1.4%. Probability improvements are modest.
Clean-sheet Brier worsens slightly, by 0.000539, within the declared 0.003 guard.
No increase in outcome hit rate is claimed.

On the later GW8–10 segment, exact hits increase from 1/30 to 3/30, outcome picks
remain 15/30, Brier changes from 0.620118 to 0.619340, and goal error changes from
0.886950 to 0.877366. On development, exact hits increase from 4/60 to 7/60.

The historical baseline is the actual archived pre-match forecast, which spans
several earlier model versions. Its full original joint grids were not stored;
the score-likelihood baseline is explicitly a Poisson reconstruction from its
archived lambdas, rather than a claim about its missing original grid. Exact
hits, H/D/A, Brier, log loss and goal error use the original archived outputs.

The GW8–10 historical window has been inspected in earlier work. It is a
chronological validation segment, not a pristine prospective test. The
gameweek-clustered 95% bootstrap interval for the overall Brier change is about
[-0.0141, +0.0046], which includes zero. The historical improvements justify a
measured deployment, not a statistically established claim of future gains.
All tried candidates and their split results remain in the validation JSON.

## GW11 changes

| Fixture | Immediately previous headline | New headline |
|---|---|---|
| Aston Villa–Sunderland | 2–1 | 1–0 |
| Bournemouth–Nott'm Forest | 1–0 | 1–0 |
| Brentford–Everton | 2–1 | 1–0 |
| Chelsea–Leeds | 2–1 | 1–0 |
| Coventry City–Crystal Palace | 2–1 | 2–1 |
| Hull City–Brighton | 0–2 | 0–1 |
| Liverpool–Man Utd | 2–1 | 2–1 |
| Man City–Fulham | 2–1 | 2–0 |
| Newcastle–Arsenal | 0–1 | 0–1 |
| Spurs–Ipswich Town | 2–1 | 2–1 |

Average predicted total goals fall from 2.9804 to 2.8668 across these ten fixtures.
None of the GW11 outcome favourites changes; their probabilities do change.

## Production, verification and maintenance

- `fixture_strength_model.json` stores the active model, frozen recipe and
  complete validation record.
- `train_fixture_strength.py` reproduces the offline experiment. `--promote`
  installs only a passing candidate; it does not silently move the validation
  window as more current-season results arrive.
- `models/fixture_production.py` refits strengths on completed prior matches for
  each normal target GW. It rejects targets used to validate the deployment.
- `audit_fixture_model.py` independently reconstructs the production grid and
  checks its means, H/D/A, score selection, clean sheets and concession penalties.
- `update_fixture_calibration.py` uses archived joint grids when available,
  preserving their learned dependence in future diagnostics.
- Player scoring formulas and optimizer logic are unchanged. Their outputs
  refresh using the learned fixture context. Player JSON publication now uses a
  complete temporary file plus replacement before advancing its archive; this
  also resolved an existing-file write failure during regeneration.
- Comments use searchable `KEYWORD` markers for data loading, fitting, joint
  distribution, activation, output contracts and audit responsibilities.

Evidence files: `review/fixture_strength/validation.json`,
`paired_predictions.json`, `tests.log`, `fixture_audit.json`, `pipeline.log`,
`page_smoke.log` and `verification.json`. Refreshed teams for GW11, GW11–15 and
GW11–19 remain in `review/model_improvement/optimal_horizons.json`.

Rollback copies of pre-change generated JSON are retained in the Git-ignored
`review/fixture_strength/before/` directory. Completed historical predictions are
never rewritten to substitute the new retrospective forecasts.
