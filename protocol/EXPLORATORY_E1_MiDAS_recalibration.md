# Exploratory analysis E1: k-shot recalibration on MiDAS 5 (written 2026-12-09, after the locked v1.2 results, before running)

Status: NOT pre-registered. Motivated by the locked v1.2 result (regime AUC 0.92, but a cold bias of about 6 °C and
thermophilic coverage of 0.4-0.7 after threshold-only recalibration). Reported in the paper as exploratory.

Fixed parts: the Centurion-trained ARC16S model and MiDAS features of `scripts/14_external_midas.py` (no refitting of any
learner on MiDAS data). Only quantities estimated from k labelled MiDAS digesters change.

Recalibration methods (each applied to the INT interval and to the MIX2-H mixture density):
- R0 threshold only: the locked secondary endpoint 3 (reference).
- R1 shift: add b = mean(y - centre) of the k digesters to the centre (mixture: every component mean); conformal scores
  of the k digesters use leave-one-out b (jackknife), the test sets use b from all k.
- R2 linear: y ≈ a + c·centre by least squares on the k digesters (mixture: means a + c·M, scales c·S); slope clipped
  to [0.25, 4]; leave-one-out (a, c) for the calibration scores.
  Centre = point prediction for INT, mixture mean for MIX2-H.

Calibration designs:
- proportional: max(1, round(k x thermophilic prevalence)) thermophilic digesters (as in the locked endpoint);
- enriched: min(5, max(2, round(k / 4))) thermophilic digesters, i.e. a deliberately regime-balanced labelling effort.

k = 10, 20, 40; 200 draws each; seed 20261209; α = 0.10. Pool: labelled digesters with numeric temperature.
Metrics on the remaining digesters: coverage (all, mesophilic, thermophilic), mean set size, MAE of the recalibrated centre.

Regime cut (secondary): the P(thermophilic) cut that maximises balanced accuracy on the k digesters (pool: all regime-
labelled digesters; midpoint of the best interval); sensitivity and specificity on the rest, versus the fixed 0.5 cut.
