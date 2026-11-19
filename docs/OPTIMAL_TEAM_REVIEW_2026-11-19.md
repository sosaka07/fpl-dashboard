# Optimal squad review — GW11, GW11–15 and GW11–19

Read-only audit of the current cached player forecasts using the unchanged shared
Team optimizer. All runs have a £100m budget, no chips, no transfers, one fixed
15-player squad and legal weekly lineups. Only review scripts/reports are written;
no production forecasts, saved squads, optimizer settings or pages are modified.

## Current model choices

| Horizon | Spend | Displayed XI + captain xP total |
| --- | ---: | ---: |
| GW11 | £98.6m | 61.13 |
| GW11–15 | £90.1m | 294.96 |
| GW11–19 | £99.1m | 533.02 |

### GW11

- GK: Raya, Dubravka
- DEF: De Cuyper, Van Hecke, Gabriel, Vuskovic, Calafiori
- MID: Groß, Tavernier, Rudoni, McGinn, E.Le Fée
- FWD: Haaland, N.Jackson, Evanilson

XI: Raya; De Cuyper, Van Hecke, Gabriel, Calafiori; Groß, Tavernier, McGinn;
Haaland (C), N.Jackson, Evanilson. Bench: Dubravka, Vuskovic, Rudoni, E.Le Fée.

### GW11–15

- GK: Trafford, A.Becker
- DEF: De Cuyper, Van Hecke, Gabriel, Vuskovic, Konsa
- MID: Groß, Tavernier, McGinn, Wirtz, E.Le Fée
- FWD: N.Jackson, Evanilson, Barry

Planned keeper starts: A.Becker 3, Trafford 2. Gabriel, Groß, McGinn and N.Jackson
start all five weeks. De Cuyper captains three weeks, Van Hecke one, Evanilson one.

### GW11–19

- GK: Trafford, Penders
- DEF: De Cuyper, Van Hecke, Gabriel, Vuskovic, Konsa
- MID: Groß, Tavernier, McGinn, Wirtz, E.Le Fée
- FWD: Haaland, N.Jackson, Evanilson

Planned keeper starts: Trafford 7, Penders 2. Haaland and Groß start all nine
weeks. De Cuyper captains six weeks, Evanilson two, Haaland one.

## Why the popular alternatives differ

| Player | Price | GW11 xP | GW11–15 xP | GW11–19 xP |
| --- | ---: | ---: | ---: | ---: |
| Isak | £9.3m | 4.74 | 22.31 | 40.52 |
| N.Jackson | £7.1m | 5.07 | 26.34 | 42.61 |
| Evanilson | £6.5m | 4.89 | 24.03 | 45.44 |
| Barry | £5.7m | 4.43 | 23.67 | 44.59 |
| Rogers | £8.2m | 4.49 | 20.48 | 37.89 |
| McGinn | £5.5m | 4.76 | 24.01 | 39.21 |
| Haaland | £15.8m | 5.98 | 24.43 | 46.45 |
| De Cuyper | £5.5m | 5.67 | 27.06 | 49.42 |

These are sums of the saved forecasts, not realized results. Isak and Rogers
lose to cheaper alternatives under the current projections; that is internally
consistent and does not establish which forecast is more accurate.

## Counterfactual squads

The cheap-backup experiment locks Dubravka (£4.0m), while retaining all other
optimizer choices. The popular-core experiment locks Raya, Gabriel, Konsa,
De Cuyper, Tavernier, Rogers, McGinn, Groß, Haaland, Isak and Dubravka, then lets
the solver fill four remaining slots. This is ONE concrete version of the user's
shortlist, not a claim about every possible community-style squad.

| Horizon | Default policy xP | Cheap-backup policy xP | Popular-core policy xP |
| --- | ---: | ---: | ---: |
| GW11 | 61.13 | 60.79 | 60.42 |
| GW11–15 | 294.96 | 290.41 | 283.80 |
| GW11–19 | 533.02 | 531.45 | 520.86 |

The published policy is a staged, evidence-adjusted optimizer rather than a
strict maximizer of displayed xP. Even a redundant lock can change a near-tie
choice; the default one-week squad already contains Dubravka. These comparisons
should be interpreted as policy outputs, not proof of a unique global xP optimum.

## Concerns worth addressing next

1. Returning-player minutes: Saliba has only 3.3 expected minutes and 0.08 GW11 xP,
   with just 0.68 total xP through GW19. Konsa remains at 82.6 expected minutes.
   This is not a credible representation of the uncertainty created by a returning
   competitor across nine weeks. Calafiori also has congestion/rotation risk.
   Official context: https://www.premierleague.com/en/news/4763564/rotation-incoming-what-to-do-with-the-arsenal-defence-in-fpl
2. The five-week squad leaves £9.9m unused even with a £100m budget. Stage 1's
   squad includes Haaland; Stage 2 removes him in favour of its consistency/role
   evidence. The permitted close-call sacrifice is 1.15 weighted points per GW
   over five weeks and 1.35 over nine weeks. This is a policy choice requiring
   evidence, not a budget-loading failure.
3. Captaincy can depart from displayed xP: in the nine-week squad GW11 captain is
   De Cuyper (5.67 xP), despite owning Haaland (5.98). Holding the same 15 fixed
   and exhaustively choosing legal weekly XIs with at least three midfielders
   and the highest raw-xP captain yields 536.05 vs 533.02 over nine weeks; five
   weeks yields 296.63 vs 294.96. These are alternative selection objectives,
   not a demonstrated performance improvement.
4. Expensive bench/keeper rotation is intentional. Over five weeks both keepers
   actually start; over nine weeks the second keeper starts twice. A compulsory
   cheapest backup is a reasonable preference but is not the optimizer's policy.

Recommendation: preserve the current player scoring model while separately
reviewing return-from-injury minutes and the size of optimizer tie-break/captaincy
adjustments. Do not hard-code popular players or retune based on one recent week.
Outscoring expected points is encouraging but is not, by itself, proof of calibration.

Machine-readable squads, per-week plans and optimizer-stage evidence:
`review/model_improvement/current_optimal_audit.json` and `optimal_alternatives.json`.
