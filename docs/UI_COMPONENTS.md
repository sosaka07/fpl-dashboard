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
