# Local model review — 18 November 2026

The player model and team selection show encouraging results, but the recent team scores do not establish that player calibration has improved. Fixture calibration has delivered a small reduction in goal error; there is not yet convincing evidence of better outcome probabilities or exact scores. Fix the evaluation and archival gaps before increasing model complexity or changing production weights.

Scope: existing local JSON, calibration code, snapshot files, pipeline code and Git history. No network calls, paid odds refresh, model regeneration, or production changes. GW11 has no completed results and is excluded. The existing fixture structural audit passes with zero errors and warnings.

## Player model and Free Hit results

Using `fpl_prediction_history.json` → `latest`, joined by player ID to `fpl_actual_history_26_27.json`, the starting XI plus one extra captain score gives:

| GW | Predicted with captain | Actual with captain | Actual minus prediction |
|---|---:|---:|---:|
| 7 | 62.84 | 67 | +4.16 |
| 8 | 61.33 | 67 | +5.67 |
| 9 | 58.08 | 67 | +8.92 |
| 10 | 62.93 | 70 | +7.07 |
| Total | 245.18 | 271 | +25.82 |

These are fixed-XI scores, without automatic substitutions or vice-captain replacement. They support the reported four-week run for the latest archive. They do not prove superiority to another selection strategy, nor does consistently beating the mean prediction imply good calibration: it can also indicate conservative forecasts.

Archive identity matters. GW7's `official` team scores 76 against 62.86 predicted. GW8's `official` team scores 51 against 60.74, and its `displayed_final` team scores 58 against 61.17. The four-week streak does not hold for every saved version. Future evaluation should identify exactly the team shown to the user before the deadline and retain its forecast and selection IDs immutably.

The player calibration diagnostics are more mixed:

- All-player xP MAE falls from 1.7148 in GW1 to 1.0239 in GW10; however, GW1 is an unsafe pre-match baseline: its player snapshot was saved after the first kickoff. Restricting to GW2 onward, MAE is 1.1933 in GW2 and 1.0239 in GW10. Changing player populations and week difficulty also affect this comparison.
- Among players who actually played, xP MAE is 1.8783 in GW2 and 1.9881 in GW10. There is no clear monotonic improvement in this group.
- Among players forecast for 75–90 minutes, mean xP bias is +0.0867, -0.0782, -0.3716 and -0.2625 over GW7–10. Recent forecasts for this useful decision cohort have been somewhat low.
- Played-player minutes MAE rises from 15.2793 in GW7 to 20.0105 in GW10. GW10 mean minutes for actual participants are underpredicted by 9.0188 minutes. That deserves investigation before increasing attacking-rate factors.
- Archived raw-versus-calibrated player xP MAE is 1.1604 versus 1.1630; RMSE is 2.1041 versus 2.1034. Calibration reduces absolute aggregate bias by 0.0091 points but does not materially improve individual predictions. These are mixed-era diagnostics, not a controlled experiment.
- Predicted DefCon points average 0.0407 versus 0.1041 actual in GW9 and 0.0446 versus 0.1258 in GW10. Check minutes, the distribution around the points threshold, and component accounting. These population averages do not establish the same bias for the selected XI.

Priority for players: preserve the successful selection logic, investigate minutes and DefCon, and measure player ranking and team selection against a frozen, feasible baseline using the same budget, formation and captain rules. Include the decision xP actually consumed by the optimizer, rather than assuming display xP is its objective. Evaluate predicted starters as well as all players; filtering on actual participation conditions on an outcome unavailable at prediction time and can make unconditional forecasts appear systematically too low. Do not raise every player's xP because selected teams exceeded predictions.

## Fixture performance

The saved calibration file reports 100 completed fixtures: 49 correct outcomes and six exact scores. Ninety fixtures, GW2–10, have archived lambdas and probabilities. Independent recomputation from final pre-match snapshots, checked against archived kickoff timestamps, gives:

| Metric, same 90 fixtures | Final model | Archived market |
|---|---:|---:|
| Correct probability-leading outcomes | 43/90 (47.8%) | 41/90 (45.6%) |
| Multiclass Brier, lower is better | 0.61335 | 0.60791 |
| Outcome log loss, lower is better | 1.02158 | 1.01346 |
| GW9–10 correct outcomes | 11/20 | 10/20 |
| GW9–10 Brier | 0.58598 | 0.58294 |

The blend wins two more outcome picks overall, but market probabilities have slightly better Brier and log loss. Neither small difference justifies declaring a winner. There are three outcomes: 50% accuracy is not equivalent to a binary coin toss. Always-home would get 35/90 (38.9%) here; this is only a descriptive baseline, not a fitted forecast.

Weekly model outcome accuracy for GW2–10 is 50%, 30%, 40%, 40%, 50%, 70%, 40%, 50%, 60%. Brier is 0.5913, 0.6496, 0.7010, 0.6243, 0.6134, 0.4803, 0.6884, 0.6163, 0.5557. Recent results are better than several early weeks, but fluctuate substantially and do not establish sustained improvement.

Archived raw-versus-calibrated fixture totals MAE improves from 1.4251 to 1.4088 on 80 comparable fixtures: about 1.1%. Goal-difference MAE improves only 0.0026. The calibration is helping a little, rather than solving outcome prediction.

The final model's mean total goals exceed realized goals by 0.2058 on the 90-fixture sample. Its reconstructed over-2.5 probability averages 54.74%, versus 44.44% realized. These diagnostics compare expected goals against actual goals, despite the JSON section being called `xg`; they are not errors against observed chance-quality xG.

Draw probability averages 25.44%, versus 28.89% actual draws. The leading H/D/A probability is never draw on these 90 fixtures; the market also never leads with draw. This need not be a defect: draw can be reasonably probable without being the single most likely outcome. The reconstructed goal-distribution draw rate is lower still, 23.39%, showing that the goal distribution and final blended H/D/A probabilities warrant a coherence check.

## Why scoreline changes have not helped much

The existing strict pre-match scoreline report has five exact hits in 90 fixtures, versus eight for a conditional Poisson alternative. But on its GW9–10 holdout both get only one in 20. Retaining the existing selector is justified; the development gain did not generalize.

The selector first chooses an outcome family, then a score within it. If the outcome is wrong, changing the within-family score cannot rescue the exact score. The existing alternative deliberately retains the original outcome, so it cannot improve outcome accuracy. Assess it separately from a full joint score-distribution model.

The report's top-three scores are conditional on the chosen outcome. They are not necessarily the three most probable scores across all outcomes. Scoreline probabilities, mean expected goals, and the representative headline score are different objects; a modal score can be below mean goals without implying that the lambdas should be inflated.

## Concrete implementation and evaluation gaps

1. **Several calibration layers cannot learn from the main history.** `predict_fixtures.py:3942` writes a restricted field list. It omits analytical and Monte Carlo probability vectors, football-model probabilities, market/form regime, selected-outcome confidence, pre-outcome-calibration probabilities, and raw dispersion fields consumed by `update_fixture_calibration.py`. The resulting source-weight, market-gate and confidence calibrators each report zero usable samples. The live output includes these fields, so waiting for more weeks alone will not fix this.

   Fuller `latest_pre_kickoff` snapshots for GW4–10 retain analytical probabilities and regime labels in all 70 fixtures; Monte Carlo and football-model probabilities are present in 60. Their timestamps precede the relevant kickoffs in this review. Recover into a separately versioned evaluation dataset with provenance and exact forecast identity checks; do not overwrite old canonical history or substitute today's probabilities for missing historical values. Future archives should retain the complete calibration input contract. Rerun identity should also include probabilities/diagnostics: the current writer decides whether to append a rerun using only score and two lambdas, and compares against canonical rather than the latest rerun.

2. **The calibration reader does not enforce prediction time.** `update_fixture_calibration.py:290` chooses the last rerun without checking kickoff. Five GW1 fixture forecasts are post-kickoff. GW1 player `latest` is also later than the opening kickoff, and the player calibration reader does not perform an equivalent deadline check. The strict scoreline validator already rejects unsafe timestamps. Apply one consistent pre-deadline/pre-kickoff policy across calibration and reporting. Date checks alone cannot establish that a historical input was available then; retain source timestamps too.

3. **Held-out accuracy has the wrong denominator.** In `update_fixture_calibration.py:1277`, held-out correct counts are divided by all 90 probability rows instead of the 20 holdout rows. The reported 0.1222 and 0.1111 should be 0.55 and 0.50. The Brier calculations use the actual holdout and the current promotion gate uses Brier, so this reporting bug does not explain why the candidate remains disabled.

4. **Not every promotion gate is out-of-sample.** Outcome and clean-sheet factors have chronological validation. Lambda calibration, analytical/MC weight search, and totals-dispersion search use historical replay on their fitting/evaluation sample. For example, the active dispersion change improves its reported Brier by only 0.0001. Shrinkage limits movement but does not demonstrate generalization. Require chronological fitting and evaluation for every learned adjustment.

5. **The market policy needs a measured ablation.** Code at `predict_fixtures.py:6066` allows 40% outcome-market weight when results form agrees, 20% when neutral, and zero direct outcome-market weight when it conflicts. This is not an unconditional dominant market anchor as the architecture document suggests. Market influence can still enter the underlying lambdas, so a zero direct outcome blend is not a wholly market-independent model. Test the current gate against fixed blends using paired archived probability vectors. Do not remove the gate just because it looks complex: the available regime samples are small and composition differs.

6. **Documentation and headline summaries obscure model versions.** The architecture document's stage order and dominant-market description do not fully match current code. Calibration-history checkpoints mix different completed counts and candidate diagnostics; they are not a fixed-cohort performance curve. Use immutable forecast/model versions and the same eligible fixtures when comparing changes.

## Recommended order of work

1. Repair the archive contract, timestamp filtering, holdout denominator, and team-snapshot identity. These are measurement prerequisites; they do not require odds API credits or changing prediction formulas.
2. Build a local chronological replay: fit on earlier completed GWs, predict the next GW, and repeat. Keep a future untouched evaluation window. Record candidate comparisons, uncertainty, and sample sizes; repeatedly tuning against GW9–10 would turn that holdout into development data.
3. Compare a small predefined set: cached market baseline, current blend, fixed market blends, and analytical/MC sources on identical fixtures. Optimize Brier/log loss for H/D/A and score-distribution log loss for scorelines; retain outcome accuracy, exact hits, totals and clean-sheet calibration as supporting measures. Test components one at a time before combining them.
4. Test a simpler coherent goal-distribution candidate with a bounded low-score dependence correction against current Poisson/NB machinery. Fit any correction only on earlier matches. Assess draw/low-total calibration and joint score likelihood; do not force extra draws or 1–0 scores to match this sample.
5. For players, prioritize minutes/availability and DefCon component checks while tracking frozen Free Hit decisions against a feasible baseline. Revisit position calibration only after separating minutes errors, participation selection effects, and football-rate errors.

No production weights, calibration files, historical JSON, or current predictions were changed by this review. Further complexity is justified only if the local replay improves future-week performance consistently; the current evidence supports better measurement and a few controlled experiments first.
