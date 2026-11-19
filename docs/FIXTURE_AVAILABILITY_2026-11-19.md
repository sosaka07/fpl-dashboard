# Fixture availability integration — 19 November 2026

The active two-season fixture head now consumes the existing role- and
xGI-weighted team availability factors. Previously those factors affected the
legacy engine but were discarded when the active head rebuilt its score grid.
There are no player-, club- or fixture-specific prediction overrides.

## Scope and bounds

- `models/fixture_availability.py` owns snapshot scope and bounds. Attack factors
  stay in 0.95–1.00 and defensive conceding factors in 1.00–1.05. They reuse the
  existing likely-contributor weights; no new player scoring formula is fitted.
- The home independent goal rate is multiplied by home attack availability and
  away defensive availability; the away rate uses the opposite pair. This occurs
  before the unchanged market-rate blend and market-outcome blend. The market
  inputs themselves receive no penalty. These blends attenuate the residual;
  they cannot prove that all overlap with public team news has been removed.
- Current FPL flags apply only when the target GW equals the FPL next GW. They
  are not extrapolated to historical or later gameweeks, and free-text return
  dates are not guessed. Fixture-specific future availability needs dated data.
- All published probabilities, expected goals, clean sheets, goals-conceded
  penalties and scores still derive from one normalized joint grid.
- Each forecast archives its availability factors, unavailable-player context,
  input timestamp, and a simultaneous no-availability forecast with its full grid
  (`PROSPECTIVE_AVAILABILITY_BASELINE`) for future paired evaluation.

## GW11 effect

No headline score or favourite changes. For Brentford–Everton:

| Quantity | Without availability | With availability |
| --- | ---: | ---: |
| Brentford expected goals | 1.568 | 1.557 |
| Everton expected goals | 1.159 | 1.158 |
| Brentford win | 46.26% | 46.07% |
| Draw | 25.93% | 25.99% |
| Everton win | 27.81% | 27.94% |
| Headline score | 1–0 | 1–0 |

Thiago's suspension is present in the saved input snapshot. Its bounded effect
does not outweigh the model's other evidence. No parameters were enlarged to
force an Everton win or another subjective scoreline.

## Evidence and limits

35 unit tests passed, including neutral-input equivalence, next-GW scoping,
missing-attacker direction, market-only invariance, bounds, source immutability
and independent grid reconstruction. The production fixture audit reports zero
errors/warnings. A disposable offline run of the normal fixture entry point
generated/audited all ten forecasts. Isolated app checks passed for Predictions,
Captaincy, Team, Transfers, market categories/search and History.

Historical GW2–10 archives contain no availability factors. Therefore there is
no honest historical accuracy improvement claim for this addition. The existing
team-strength fit, decay, regularization and market weights remain unchanged.
Evaluate the saved paired forecasts prospectively over multiple gameweeks before
increasing the adjustment or fitting new weights.

## Refresh and rollback

`python -X utf8 refresh_fixture_availability.py` previews the next-GW change using
cached files with HTTP blocked. `--apply` stages and audits it, backs up the prior
files and updates only `fpl_fixture_predictions.json` plus target-GW reruns in
`fixture_prediction_history.json`. Completed GWs and original canonical opinions
are checked unchanged. Player predictions, features, calibration and trained
model files are protected by hashes.

`python -X utf8 refresh_fixture_availability.py --disable --apply` restores the
current live no-availability baseline. Direct callers can pass
`availability_context=None` to `apply_model` to reproduce that baseline exactly.
Normal fixture runs also accept `--no-availability` (or
`availability_enabled=False` for Python callers). Without that switch, subsequent
normal runs enable the bounded residual again.

Comparison, backups and audit evidence live in `review/fixture_availability/`.
Normal pipeline integration is marked `ACTIVE_FIXTURE_AVAILABILITY`; the branch
placement is marked `AVAILABILITY_BEFORE_MARKET`. Keep those boundaries intact.
