# Amendment v1.3: internal replication of k-shot shift recalibration on held-out countries (declared 2026-12-10, before running)

Motivation: exploratory E1 on MiDAS 5 found that one location shift plus a conformal threshold, both estimated from k labelled
local digesters, restored the internal cross-study level. E1 was not pre-registered. This amendment tests the same rule in a
second, independent shift setting before it is used as a method claim.

Inspected before this declaration: per-country and per-study mean residuals of the saved leave-one-country-out predictions
(Denmark +4.7 °C, China −5.1 °C, Germany +0.7 °C). No recalibration had been computed on these data.

Data (no refitting): `results/locked_v1_AGG_out-country_in-country/loso_predictions.csv`, column `point_sel` = prediction from
the model trained without the held-out country (amendment v1.1, run B).

Design
- Countries with ≥ 3 studies and ≥ 15 temperature-labelled samples: China, Denmark, Germany.
- For each held-out country and each of its studies s (test study): the local calibration pool is the labelled samples of the
  other studies of the same country. k ∈ {5, 10, 20} samples are drawn at random from the pool (skipped when the pool has
  fewer than k + 1 samples), 200 draws, seed 20261209.
- R0: conformal threshold from the k local absolute residuals (interval = prediction ± threshold).
- R1: shift b = mean(y − prediction) of the k samples added to the prediction; calibration scores use leave-one-out b; the
  threshold is the conformal quantile of those scores (same finite-sample rule `qhat`, α = 0.10).
- Reference k = 0: the locked INT set calibrated on training countries (`per_sample_sets_alpha010.csv`, variant INT).
- Metrics on the test-study samples: coverage, interval width on the 0.25 °C grid (0-70 °C), absolute error of the centre.
  Pooled over all test samples of the three countries (each draw), and per country.

Endpoint (fixed): at k = 10, R1 pooled coverage ≥ 0.85 and R1 mean width < R0 mean width. Secondary: MAE of the R1 centre
versus the uncalibrated prediction; per-country results; k = 5 and 20.
Interpretation: if the endpoint fails, the shift rule is reported as MiDAS-specific (exploratory) and not as a method claim.
