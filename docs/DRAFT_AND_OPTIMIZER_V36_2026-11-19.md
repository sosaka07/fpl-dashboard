# Draft comparison and optimizer v36

The tested keeper-screen/opposition changes are enabled. Keepers now compete in
the joint squad solve under the normal three-per-club rule. Starting opposing
players is allowed; the bounded secondary correlation preference remains.
Player forecasts, minutes, scoring/calibration and owned squad persistence are
unchanged. The general model budget stays £100m. The supplied owned draft has
£100.6m available and is evaluated separately, without overwriting a saved team.

## Supplied draft

Raya, Verbruggen; De Cuyper, Calafiori, Konsa, Van Hecke, Muharemović;
Tavernier, Groß, Rogers, McGinn, Rudoni; Haaland, Isak, Evanilson.

Cached purchase-price total: £100.6m. Position counts and club limits are legal.
Its raw best-legal-XI/captain projections are 60.53 for GW11, 289.76 for GW11–15,
and 528.05 for GW11–19. These comparisons exhaust legal weekly formations,
including two-midfielder formations, with the highest-xP captain and no transfers
or chips. They are an audit basis; balanced UI selections can differ slightly.

## Whole-package changes to the supplied draft

| Package | Cost | GW11 xP | GW11–15 xP | GW11–19 xP |
| --- | ---: | ---: | ---: | ---: |
| Supplied draft | £100.6m | 60.53 | 289.76 | 528.05 |
| Konsa → Gabriel; Isak → Barry | £100.2m | 60.65 | 293.57 | 537.34 |
| Konsa → Gabriel; Rogers → E.Le Fée; Verbruggen → Dubravka | £100.6m | 60.81 | 292.17 | 534.14 |
| Calafiori → Gabriel; Isak → N.Jackson | £100.6m | 60.95 | 294.93 | 531.49 |

The second package keeps Isak and Evanilson. The third keeps Konsa and therefore
retains his acknowledged return/rotation uncertainty; no minutes assumptions
were changed. Package results describe the current model's projections, not
proof that popular/premium players will underperform.

## Manzambi, McGinn and funding a forward

Manzambi costs £6.2m, compared with Rudoni £4.9m and E.Le Fée £5.7m. The nine-week
model uses Manzambi in only one starting XI. Excluding him gives a £98.2m squad
with Rudoni and 542.53 projected captain-adjusted points, against £99.5m / 542.55
for the default. The 0.02-point difference does not provide a compelling reason
to override a preference for Rudoni and extra bank flexibility.

Being McGinn's teammate does not automatically make Manzambi a bad pick: the
correct comparison is marginal starting points, minutes/rotation, club slots,
captaincy and what the price difference buys elsewhere.

Additional £100m model solves (same staged policy):

| Constraint | GW11–15 xP | GW11–19 xP |
| --- | ---: | ---: |
| No Manzambi | 298.34 | 542.53 |
| No Manzambi; Haaland/Evanilson/N.Jackson front three | 297.76 | 538.81 |
| No Manzambi; Haaland and Isak required | 294.78 | 536.89 |

Jackson is projected above Barry over five weeks (26.35 vs 23.67), but below him
over nine (42.62 vs 44.59). Isak projects 40.54 over nine at £9.3m, compared with
Barry's 44.59 at £5.7m. Spending more does not automatically improve this model's
outlook; weekly usage and the rest of the squad must be compared too.

## Verification and outputs

41 unit tests and the isolated page checks pass. The added regression explicitly
permits a goalkeeper and opposing forward to start when their forecast supports
it. General defaults and model-target caches are published at £100m. No owned
draft is persisted by these audit scripts. No paid data/API calls are used.

Evidence: `review/optimizer_policy/user_draft_comparison.json`,
`review/model_improvement/optimal_horizons.json`, and the unit/page logs.
