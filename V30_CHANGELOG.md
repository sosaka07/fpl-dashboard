# v30: Season-core selection and balanced-XI correction

- Model-generated optimizer squad now contains at least 1 of the two leading eligible GKs, 3 of five leading eligible defenders, 3 of five leading eligible midfielders, and 2 of three leading eligible forwards. Ranking uses total season points, points per match and form (in that order), subject to minimum sample and projected-minute eligibility. This is not a list of fixed players.
- Model-generated weekly optimizer now requires at least three midfielders, including the XI chosen for the Team page display. User-owned/locked squads retain all official legal formations.
- Existing GW3+ comparable-window reliability evidence, Dynamic FDR, upstream forecast components, 15-player budget rules, transfers integration, and v29 page divider are preserved.
- Not claimed fixed: underlying displayed xP calibration for Konsa, defender/forward opposing-player correlation, and retrospective forecast accuracy. These need separate model validation, not arbitrary point boosts.
- The core quota is imposed on the pruned eligible model candidate pool, which is larger than the final 15, but may not include every available player in the raw data. Prior-season and recent returns can be reconsidered in later calibration.
- Offline regression verified GW8, GW8-12 and GW8-19 legality, quotas, and no 5-2-3 model-generated XI.
