# Locked evaluation protocol v1 (frozen 2026-12-09, before the run)

## Why a nested protocol, not a lockbox
Round 0 (exploratory, 2026-12-08) evaluated every study under leave-one-study-out (LOSO). A lockbox chosen now
would contain studies whose results have already been seen, so it would not be blind. The protocol therefore
freezes the candidate menu and the selection rules below, and evaluates the **whole procedure** (including every
selection step) by nested LOSO. Only the held-out study's predictions enter the reported numbers.
Disclosure for the paper: the candidate menu was informed by round 0 on the same 37 studies. No new external
studies with the same profiling pipeline are available; external replication remains future work.

## Data (fixed)
- `data_processed/` as built by `scripts/01_build_dataset.py`; SHA-256 hashes in `protocol/LOCK.txt`.
- Target: operating temperature (°C), 288 labelled samples, 37 studies.
- Main feature set `AGG` = ARC + ARCRAW + FUN + DIV + FAM (121 features). Sensitivity `THERMO` = AGG + MAG.

## Splits (fixed)
- Outer: LOSO over the 37 studies.
- Inner (training studies only): `GroupKFold(5)` by study. Reference sample-level calibration: `KFold(5, shuffle, seed 20261209)`.

## Regimes (fixed from the label distribution, not from model results)
- 2-regime: low ≤ 45 °C, thermophilic > 45 °C.
- 3-regime: low ≤ 25 °C (psychrophilic/ambient; 34 samples, 3 studies), mesophilic 25–45 °C, thermophilic > 45 °C.
  A regime with < 5 training samples is dropped from the gate in that fold; an expert with < 15 samples is its training mean.

## Point model (selected inside each outer fold)
LightGBM grid, chosen by lowest inner study-grouped RMSE:
- C0 default: 400 trees, lr 0.03, 15 leaves, min_child 8, colsample 0.7 (round-0 setting)
- C1 regularised: 7 leaves, min_child 20, λ = 5, colsample 0.5
- C2 strong: 600 trees, 4 leaves, min_child 30, λ = 10, colsample 0.5
- C3 extra-trees: 15 leaves, min_child 15, λ = 2, colsample 0.5, extra_trees
Reported for every config: training R², inner study-CV R², outer LOSO R² (train–test gap).

## Prediction-set menu (all calibrated on inner study-grouped out-of-fold scores)
| Variant | Score |
|---|---|
| INT | \|y − μ̂(x)\|, μ̂ = selected point model |
| INT-H | \|y − μ̂(x)\| / ŝ(x), ŝ = cross-fitted residual-scale model |
| MIX2 | −f(y\|x), 2-regime Gaussian mixture, regime-constant σ |
| MIX2-H | as MIX2, σ_r(x) from a cross-fitted residual-scale model per regime |
| MIX3 | 3-regime mixture, regime-constant σ |
| MIX3-H | 3-regime mixture, heteroscedastic σ_r(x) |

Mixture density: f(y|x) = Σ_r p_r(x) N(y; μ_r(x), σ_r(x)²); p_r = LightGBM gate, μ_r = regime expert.
Gate recalibration (Platt) is **dropped** (round 0 showed no effect).
Reference (not selectable): INT-rnd and MIX2-rnd (sample-level calibration).

## Selection rule (frozen)
Inside each outer fold, for each α: inner 5-fold cross-validation of the conformal step itself (threshold from
4 inner folds' scores, coverage and size on the 5th). Choose the variant with the smallest mean set size among
those with inner coverage ≥ 1 − α − 0.02; if none qualifies, the one with the highest inner coverage. This is `SEL`.

## Primary and secondary endpoints
- Primary: outer coverage and mean set size of `SEL` at α = 0.10; success = coverage ≥ 0.85 and smaller mean size than INT at α = 0.10.
- Secondary: per-variant coverage–size curves (α = 0.05–0.30), study-mean coverage, share of studies with coverage < 0.8,
  share of two-segment sets, coverage for y ≤ 25 °C and y > 25 °C, point-model gap table, selection frequencies.
- Failure would be reported as such: if SEL does not beat INT, the mixture is not claimed as a method contribution.

## Execution
`python scripts/11_locked_nested_loso.py AGG` (then `THERMO` as sensitivity). Outputs: `results/locked_v1_<FSET>/`.
