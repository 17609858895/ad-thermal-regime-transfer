# Amendment v1.1 (declared 2026-12-09, before any country/continent result was seen)

## Reason
The label table shows strong geography–regime confounding: 94 of 116 Danish samples are thermophilic, 2 of 110
Chinese samples are. A study-level holdout cannot rule out that the thermometer partly recognises country.

## Added secondary stress tests (protocol v1 rules otherwise unchanged)
| Run | Outer unit | Inner calibration unit | Purpose |
|---|---|---|---|
| A | country (9 labelled countries) | study | does study-level calibration still cover under a country shift? |
| B | country | country (GroupKFold ≤ 5) | does matching the calibration unit to the shift unit restore coverage? |
| C | continent (Europe, Asia, Americas) | country | strongest shift; Europe-out trains on 8 thermophilic samples only |

- Same candidate menu, point-model grid, selection rule, α grid and seed as protocol v1.
- Reported for every run: point R² / RMSE, regime accuracy, coverage and size for SEL and each variant at α = 0.10,
  per-unit coverage. Americas (16 samples, no thermophilic) is reported but not interpreted.
- Pre-stated reading: if A under-covers and B restores coverage, the paper states the rule
  "calibrate at the unit of deployment"; if B also fails, the country-shift boundary is reported as a limitation.

## Code change
`scripts/11_locked_nested_loso.py` gained env vars `OUTER` and `INNER` (defaults `study`, which reproduce v1
exactly) and writes to `results/locked_v1_<FSET>_out-<OUTER>_in-<INNER>/`. Hashes appended to `protocol/LOCK.txt`.

## Disclosure
One smoke-test fold (outer = Italy, 5 samples, inner = country) was run to check the code before this file was
written. Nothing in the amendment was changed after that check.
