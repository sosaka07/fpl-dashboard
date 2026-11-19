# Model improvements and verification — 18 November 2026

The archive and calibration repairs are implemented. The generated prediction
interfaces, player scoring formulas, optimizer and page source files remain
compatible. All four Streamlit pages passed an isolated, HTTP-blocked smoke test.
This verifies loading and default page execution, not every widget interaction
or visual layout.

## Changes and where to find them

| Area | Implementation / searchable comment |
|---|---|
| Complete fixture forecasts and probability-only reruns | `predict_fixtures.py`, `COMPLETE_FIXTURE_ARCHIVE_CONTRACT` |
| Timestamp selection and diagnostic recovery | `utils/prediction_archive.py`, `CAUSAL_ARCHIVE_SELECTION`, `VERIFIED_SNAPSHOT_RECOVERY` |
| Chronological calibration promotion | `utils/calibration_validation.py`, `HELD_OUT_CALIBRATION_PROMOTION` |
| Correct holdout accuracy denominator and local-only results | `update_fixture_calibration.py`, `CHRONOLOGICAL_CALIBRATION_GATES` |
| Safe player residual memory | `generate_predictions.py`, `RESIDUAL_MEMORY_CAUSALITY` |
| Immutable pipeline team identity | `run_pipeline.py`, `IMMUTABLE_PIPELINE_TEAM_IDENTITY` |
| Explicit cached fixture inputs | `utils/local_model_inputs.py`, `OFFLINE_FIXTURE_INPUTS` |
| Outcome/score experiments | `replay_model_validation.py`, `WALK_FORWARD_FIXTURE_EXPERIMENTS` |
| Minutes/DefCon and legal baseline diagnostics | `replay_model_validation.py`, `PLAYER_MINUTES_DEFCON_DIAGNOSTICS`, `FEASIBLE_HISTORICAL_TEAM_BASELINE` |
| Requested optimal teams | `export_optimal_horizons.py`, `OFFLINE_OPTIMAL_HORIZON_EXPORT` |
| Isolated page verification | `smoke_test_model_pages.py`, `ISOLATED_PAGE_SMOKE_TEST` |

Completed GW1–10 entries are unchanged in `fixture_prediction_history.json`,
`player_prediction_history.json` and `fpl_prediction_history.json`. Calibration
reports were regenerated using the safer eligibility policy; the three histories
received current-GW11 updates only. Local rollback copies are kept under the
Git-ignored `review/model_improvement/before/` directory. The odds cache, feature
inputs and dynamic team ratings were reused without refresh.

## What the evidence allowed

The evaluator recovered 60 analytical/Monte Carlo source pairs and market-gate
samples, plus 70 selected-outcome confidence samples. Five post-kickoff GW1
fixture forecasts and unsafe GW1 player snapshots are excluded. Fixture summary
coverage is consequently 95 fixtures, with 90 full-probability forecasts; do not
compare its aggregate hit rate directly with the old 100-fixture summary.

The aligned-market outcome weight is 0.4609 after its bounded chronological gate.
Neutral/conflict direct weights stay at 0.20/0.00. Held-out validation remains
small, and repeated use of the same holdout is a limitation; future GWs are
needed to judge improvement. Lambda, analytical/MC, totals-dispersion, outcome,
clean-sheet and confidence challengers did not earn promotion. Unsupported
automatic corrections use their neutral/default values. Lambda fitting now
uses raw forecasts, matching the production factor's actual application point,
rather than fitting a residual correction on already-calibrated lambdas.

On 60 paired expanding-window fixture evaluations, the saved final probabilities
have Brier 0.596387 versus cached market 0.586943. Fixed market-blend alternatives
are reported separately; no new fixed blend was promoted. The experimental
low-score correction raises exact-score rate from 11.67% to 13.33%, but worsens
joint score log loss from 2.932849 to 2.937719. It remains a shadow experiment.

Minutes/DefCon diagnostics confirm there is work to do. For players forecast
for at least 75 minutes in GW10, DefCon points averaged 0.203 predicted versus
0.373 actual. Their minutes MAE was 13.68, versus 10.63 for a simple previous-three
GW minutes baseline. These are diagnostic observations, not permission to
replace the role or DefCon model without a controlled prospective comparison.

The feasible points-only baseline uses previous-three-GW actual points, archived
pre-match prices and positions, a £100m legal squad, legal XI and a captain.
Over GW5–10 the archived model teams score 359 versus 317 for that baseline;
over GW7–10, 271 versus 206. This supports the current selection approach against
one naive benchmark; it is not proof against all alternatives. Both are scored
as a fixed XI plus captain without automatic substitutions.

## Verification and outputs

- Nine focused tests pass, including late-rerun rejection, forecast-identity
  recovery, probability-only archiving, holdout reversals and market-weight audits.
- Current fixture audit: zero structural errors or warnings.
- Pipeline contract regression passes for GW11, including fixture/FDR matrix
  consistency, normalized probabilities and legal squad/captaincy.
- Dashboard, Team, Transfers and History pages execute without exceptions on
  isolated copies. Existing deprecation/session-state warnings remain outside
  this model change's scope.
- All requested horizons have legal £100m squads and legal weekly XIs/captains.
  Their exported totals equal the sum of the weekly captain-adjusted forecasts.

Detailed evidence is in `review/model_improvement/walk_forward_validation.json`,
`verification.json`, `page_smoke.json`, and `fixture_audit.json`. Requested squads
and every weekly XI/captain are in `optimal_horizons.json` and `optimal_teams.md`
in the same directory. The horizon squads are fixed squads with weekly selection,
without transfers, hits or chip assumptions. No paid API refresh was used.
