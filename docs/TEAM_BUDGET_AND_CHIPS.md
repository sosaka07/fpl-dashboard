Team budget and unlimited-transfer previews
==========================================

Team's sidebar extra budget is added to £100m in integer £0.1m units. It
scopes the model-mode session cache. Selected players remain mandatory locks;
reset to Model-Optimal to release an owned squad and rebuild all 15. An already
owned complete squad can still be evaluated above its original purchase budget.
Custom-budget outputs never replace canonical £100m history or target registry.

Transfers has Normal transfers, Free Hit and Wildcard modes. Both chips use
`utils/chip_transfer_plan.py` and the same shared solver as Team. The editable
total chip budget includes selling proceeds and money in the bank; the initial
market-value estimate may differ from official selling value. No FT limits or
hit penalties are applied to chip previews. All recommended changes happen in
the start Gameweek. Free Hit targets only that week and never replaces the
saved owned squad. Wildcard buys one permanent squad and optimizes its weekly
XI/captain over the selected horizon, without assuming later transfers.

Chip results show outgoing/incoming players, all 15 players, weekly XI and
captains. Preview signatures include squad, horizon, budget and prediction mtime
so changing an input hides an outdated result. Normal transfer routes remain
separate. Native controls and the existing shared responsive table preserve the
current theme. No paid data or prediction regeneration is needed.

Maintenance comments: TEAM_BUILD_BUDGET, TRANSFER_CHIP_MODE,
CHIP_PURCHASE_POWER, UNLIMITED_CHIP_TARGET, BUDGET_CHIP_SMOKE.
