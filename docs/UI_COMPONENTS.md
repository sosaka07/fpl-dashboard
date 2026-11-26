# Shared UI components

The Team and History pitch use History's field design as the common reference.
These changes affect presentation only. Prediction, optimizer, captain scoring,
history auditing, transfer calculations and stored production data remain owned
by their existing modules.

## Where to make future changes

| Concern | Owner | Search marker |
| --- | --- | --- |
| Player card and three-part summary markup | `utils/components.py` | `player_card_html`, `pitch_summary_html` |
| Pitch, cards, panels, table surfaces and mobile breakpoints | `styles/components.css` | `SHARED_COMPONENT_VISUAL_CONTRACT` |
| Shared table HTML, mobile records and full-table disclosure | `utils/ui.py` | `SHARED_TABLE_SORTING` |
| Loading the common stylesheet on every page | `utils/ui.py` | `COMPONENT_STYLESHEET_OWNER` |
| Live Streamlit theme variables and shared table keyboard sorting | `utils/theme.py` | `SHARED_TABLE_KEYBOARD_SORTING` |
| Theme-aware captions | `styles/components.css` | `SHARED_CAPTION_CONTRAST` |

## Contracts to preserve

- Keep player point calculation in the calling page. The shared renderer formats
  the supplied value; a captain marker never doubles it.
- Team retains native Streamlit buttons, existing keys and callbacks. History
  displays frozen audit values. Shared appearance does not make archived cards
  editable.
- Keep the `player-card`/`player-card-bench` aliases and Team's `oldlook_*` keys:
  existing capture and action code depends on them.
- Pass escaped display markup through the common renderer rather than copying
  player-card HTML into another page.
- Change common appearance in the CSS contract, not another page override. The
  `fpl-components` cascade layer intentionally lets important shared declarations
  win over legacy unlayered important rules. Do not remove it casually.
- Use live `--fpl-*` tokens and `data-fpl-color-mode`; do not infer the app theme
  solely from the OS preference. Existing advanced iframes copy both tokens and
  mode from their parent page.
- Advanced prediction/transfer tables retain their existing search/sort code.
  Shared delegated sorting applies only to `data-fpl-shared-table` tables and
  supports click, Enter and Space (descending, ascending, original order).
  CCv2 listeners bind to `parentElement.ownerDocument` because the component's
  document event API is scoped to the component.
- Desktop tables scroll within their wrapper. Mobile record cards retain access
  to every column through the full-table disclosure. Sorting changes DOM order
  only, never Python data or archived records.

## Verification

Run `python -X utf8 -m unittest discover -s tests -v` and
`python -X utf8 -u smoke_test_model_pages.py` from the project root.
The smoke test uses isolated copies and blocks external HTTP requests.

For browser checks, `python -X utf8 review/ui_preview_server.py` serves an
isolated, offline copy on localhost port 8502. Use `--sync-only` to refresh that
copy. Never use the production app to exercise destructive test actions.

Verified on 2026-11-18: 20 unit tests passed; Predictions, fixture view, Team,
Transfers and History (including a completed GW10) had no AppTest exceptions.
Browser checks covered shared pitches in light/dark, 320px and 390px mobile Team
layouts, 390px History, 1280px desktop, captain/vice-captain callbacks, shared
table click/Enter sorting, advanced prediction search, and transfer table/theme
rendering. Tested layouts had no document-level horizontal overflow. Wide tables
retain their intentional internal horizontal scrolling.

Evidence is in `review/ui_consistency/`, including test/page logs and screenshots.
This is focused regression coverage, not a guarantee for every browser/device.

## Fixture confidence (2026-11-19)

`utils/fixture_confidence.py` owns the display interpretation shared by Predictions
and History (`FIXTURE_CONFIDENCE_DISPLAY`). It reads saved percentages, never
changes forecasts, and keeps missing legacy splits unavailable. The most-likely
outcome is the maximum individual home/draw/away probability, not a combined
double-chance probability or the outcome implied by one representative score.
Ties are labelled jointly; unique-outcome accuracy excludes ties.

Predictions presents the outcome and its probability separately from the score
and exact-score probability. History shows the same opinion, the actual outcome,
whether the 1X2 choice was correct, and the saved probability of what happened.
Weekly Brier score uses all three probabilities and the same mean-over-three
convention as the existing season audit. Scoreline accuracy remains separate.
Completed fixtures use the archived opinion even when their Gameweek is partly
finished. No archive files are rewritten by these display helpers.

The confidence panels reuse the existing component surfaces, font, responsive
grid and light/dark tokens. Shared tables and advanced table controls are retained.

## Captaincy and market board (2026-11-19)

Captaincy uses `render_neo_table` (`CAPTAINCY_SHARED_TABLE`) for live theme tokens,
responsive mobile records and shared sorting. It no longer maintains a hard-coded
light-coloured iframe. Captain scoring, strategy selection and player lookup remain
in their existing functions.

The market board uses one full-width category table (`MARKET_CATEGORY_TABLE`).
The wrapping Buy/Monitor/Sell/Avoid selector switches categories directly, and
player search selects the matching category once. Search can pin a row while
preserving its rank, without preventing subsequent manual category changes.
The viewport has room for ten names (`MARKET_TABLE_VIEWPORT`); every qualifying
player and detailed column remains available through scrolling. The preview cards
and their View all buttons have been removed.

`_ranked_market_rows` copies source rows before display changes. The existing
classifier, position/horizon filters, xP ordering and detailed table renderer remain
authoritative. The native category selector wraps on mobile, and wide statistics
scroll inside the table rather than expanding the page.

## Chance review and optional risk comparison — 23 November 2026

History's collapsed chance-quality review uses the shared responsive table for
player xP/minutes/xG/xA versus actuals and team xG versus goals. It excludes
pending fixtures rather than evaluating their placeholder zeroes. Raw-xP captain
order is selected from the archive before attaching results; it is labelled
separately from the Balanced decision score. Missing chance data stays missing.

Captaincy explanations add strictly prior-GW venue and recent team records via
`MATCHUP_CONTEXT_NOT_DOUBLE_COUNTED`; these never alter ranks or xP. The optional
record button stores published, raw-xP and entered alternative orders without
overwriting an earlier GW/strategy record. History grades recorded captains only
when their timestamps can be checked against first kickoff; unknown/late timing
is explicitly excluded. This is pre-kickoff verification, not a claim that the
official FPL deadline has been independently verified.

The defensive-diversification comparison was removed from Team at the user's
request. The standard squad, budget, imports and captaincy flows are unchanged.
The optional optimizer research constraint remains internal and is not enabled
by Team or Transfers. Minutes logic is unchanged.

`evaluate_fixture_venue.py` is an offline research replay, with output under
`review/venue_review/validation.json`. The ridge-60 bounded home/away attack and
concession candidate uses last season plus strictly earlier current GWs. Across
GW2–10 it did not pass the score-distribution gate, so it has no production
activation path. Current fixture and player predictions remain unchanged.

`evaluate_joint_venue.py` tests `JOINT_CENTRED_VENUE_FIT`: jointly estimated
opponent-adjusted team strength and centered home/away attack/concession
contrasts. It uses the baseline's date decay, bounded contrasts and strong ridge.
Shrinkage is selected only on last-season GW21–30; last-season GW31–38 and
this-season GW2–10 are checks, not retuning sets. Locally observed GW11 fixtures
without an archived kickoff date are exploratory and excluded from promotion.
Results and football-rate previews are in `review/venue_review/joint_validation.json`.
The candidate again failed the promotion gates; production is unchanged.

Further fixture learning work — 23 November 2026:

`CHANCES_BEFORE_FINISHING` tests a fixed 50/50 goals/xG training target using
completed prior-GW player chance totals. Last-season goals retain the historical
prior; incomplete chance coverage and double-GW aggregates fall back to goals.
Dixon-Coles rho is still fitted on integer scores, not fractional targets.
`evaluate_chance_venue.py` reports both the chance-only arm and its venue extension
so chance improvements cannot be misattributed to venue. Results remain too small
and inconsistent for promotion.

`DATED_COMPLETED_RESULT_HANDOFF` preserves official kickoff time, fixture ID and
completion provenance in dynamic updates. `PARTIAL_GW_TRAINING_HANDOFF` lets the
strength fit consume those dated local results before the end-of-GW archive is
complete. It excludes the target/future GW, deduplicates overlaps and rejects
conflicting scores. Old undated updates are not assigned guessed dates. Existing
live files are unchanged; the next normal pipeline run supplies the timestamps.

`VENUE_PROSPECTIVE_SHADOW` and `SHADOW_DOES_NOT_SET_PREDICTIONS` attach a research
chance/venue grid to each future fixture forecast, using identical market and
availability inputs. Published scores, xG and downstream player forecasts still
use the production grid. Research failures are recorded without breaking the
production forecast. The existing full-row archiver preserves the paired grids.
`evaluate_prospective_venue.py` evaluates only genuinely issued pre-kickoff pairs;
it does not rebuild historical candidates after results or promote automatically.
No new network calls, odds requests or minutes-model changes were introduced.

Experimental fixture outcome refinement — 25 November 2026:

`DIRECT_OUTCOME_LEARNING` fits a regularized Davidson H/D/A learner, with recipe
selection on last-season GW21–30. The unrestricted 25% blend failed the full
probability-score promotion criteria and remains rejected. Its restricted
`BOUNDED_OUTCOME_TIEBREAKER` is explicitly experimental: only inside a five-point
gap between the leading outcome probabilities, at up to 25% weight and an
absolute three-percentage-point probability-shift cap. It preserves within-outcome
conditional score probabilities and recomputes all xG/CS/concession marginals from
the same final grid.

Examined GW2–11 results: 48/100 to 50/100 outcome hits, 10/100 exact scores
unchanged; pooled Brier about 0.61664 to 0.61558. Later GW8–11 outcome hits remain
20/40; Brier is about 0.000036 worse, within the explicit 0.0001 experimental
non-inferiority tolerance. The gate was formulated after inspecting earlier
errors; these are exploratory results, not pristine holdout or proven future
gains. No claim of 75% outcomes or 50% exact scores is supported.

Activation is controlled by `fixture_outcome_tiebreaker.json`, after its validation
GW only. `MODEL_PREDICTION_CACHE_SIGNATURE` refreshes the default Team squad after
same-GW prediction-file updates while retaining owned squad identities. Offline
staging, publication manifest and backups are under `review/outcome_activation`.
Past histories and canonical snapshots are protected. To roll back, set `active`
false and rebuild fixture/player/team outputs, or restore the publication backup.
`evaluate_prospective_outcomes.py` grades only issued forecasts against the control
grid archived at the same time; it never reconstructs a better past forecast.
