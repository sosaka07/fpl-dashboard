# Optimizer points protection and captaincy — 19 November 2026

Scope: consistency/budget behaviour and captaincy only. Player xP, expected
minutes, Saliba/Konsa forecasts, fixture predictions, scoring calibration and
UI styling are unchanged. No club/player is forced into a model squad.

## Policy v35

- Multiweek Stage 1 now maximizes the displayed weekly XI plus captain xP,
  including a full goalkeeper slot in each selected week. It uses the existing
  horizon weights, candidate pool and squad/lineup constraints.
- Future keeper planning, matchup/correlation risk and form/role utility remain
  secondary. Previously some of these terms also changed the primary objective.
- The consistency allowance is 0.10 weighted points per selected week, replacing
  1.15 for five-week horizons and 1.35 for long horizons. Stage 3 preserves the
  same primary floor rather than accumulating another allowed points loss.
- Multiweek captain constraints ensure the captain has at least as much raw xP
  as every selected starter through all three solver stages. Published captains
  use that same highest-xP rule. Triple Captain retains its extra copies.
- Single-week Free Hit squad selection keeps its established objective and
  0.30 close-call allowance; its published captain follows the highest-xP rule.
- Budget is a ceiling, not a spending target. Leaving money is legitimate when
  spending it does not improve the protected objective. No compulsory cheapest
  second goalkeeper or artificial £100m spending rule was added.

Source markers in `utils/shared_team_optimizer.py`:
`SELECTED_HORIZON_XP_AUTHORITY`, `BOUNDED_CONSISTENCY_TIEBREAK`,
`CAPTAIN_MATCHES_DISPLAYED_XP`. `optimization_audit` exposes the Stage-1 score,
final protected score, allowed sacrifice and objective basis.

## Same cached forecasts, £100m budget, no chips/transfers

| Horizon | Before cost | After cost | Before captain-adjusted xP | After xP |
| --- | ---: | ---: | ---: | ---: |
| GW11 | £98.6m | £98.6m | 61.13 | 61.13 |
| GW11–15 | £90.1m | £99.4m | 294.96 | 297.31 |
| GW11–19 | £99.1m | £99.8m | 533.02 | 541.00 |

GW11's squad and starting XI are unchanged. Haaland returns to the five-week
squad; he captains GW11 and GW13 in both multiweek plans. Other weeks still pick
different captains when their cached xP is higher.

### GW11–15 squad

- GK: Trafford, A.Becker
- DEF: De Cuyper, Van Hecke, Gabriel, Vuskovic, Calafiori
- MID: Groß, Tavernier, McGinn, E.Le Fée, Manzambi
- FWD: Haaland, N.Jackson, Barry

### GW11–19 squad

- GK: Trafford, A.Becker
- DEF: De Cuyper, Van Hecke, Gabriel, Vuskovic, Calafiori
- MID: Groß, Tavernier, McGinn, Wirtz, E.Le Fée
- FWD: Haaland, Evanilson, Barry

These are improvements against the supplied projections, not proven future
scoring gains. Returning-player and congestion uncertainty identified in the
earlier review remains deliberately outside this change.

## Compatibility and verification

The public result structure is retained. Model-mode Team state and the shared
Team/Transfers target registry now include the optimizer policy version, so
unchanged prediction timestamps cannot keep v34 model defaults alive. User-owned
squad IDs and manual workflows remain separate from model-target invalidation.
The published GW11 default and £100m target caches for all three horizons are
refreshed from cached forecasts.

39 unit tests passed, including squad/weekly legality, highest-xP captaincy,
primary-objective reconciliation, bounded consistency loss, Triple Captain /
Bench Boost accounting and stale-policy cache rejection. Isolated offline page
checks passed for Predictions, Team, Transfers/search/categories and History.
Protected player/model JSON hashes are checked separately from generated squad
outputs. No paid data calls are used.

Before-policy code and horizon reports are in `review/optimizer_policy/`.
Updated squad/weekly plans are in `review/model_improvement/optimal_horizons.json`.
