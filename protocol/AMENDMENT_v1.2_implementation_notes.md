# Amendment v1.2 implementation notes (fixed 2026-12-09 after download and file inspection, before any model prediction on MiDAS)

What was inspected before these notes: file list of `data.zip`, column headers, label counts, read depth and archaeal genus
totals. No Centurion model had been applied to MiDAS data.

- Archive: `external/MiDAS5/raw/data.zip`, 200,784,388 bytes,
  SHA-256 1a8c86d35ee977f80511c7df22e97386362d2551f1d93228272a9fa2eb350d70. Only the metadata, V3-V5 and V4 tables were
  extracted to `external/MiDAS5/extracted/`.
- Digester id: `SampleID` without its last `-A`/`-B` suffix (285 digesters, two samples each). Labels: 245 Mesophilic,
  17 Thermophilic, 23 unreported; numeric temperature for 224 mesophilic and 13 thermophilic digesters.
- Genus assignment: the cut-off taxonomy column (4th column) of the MiDAS 5.2 SINTAX file; unassigned ASVs dropped.
- Read filter: reads summed over the 12 genera per sample; samples with < 1,000 such reads excluded before averaging.
  The V4 primers are not archaea-specific (median about 960 archaeal reads per sample), so the V4 replicate will lose many
  samples; this is expected and does not change the endpoints.
- Feature construction: genus percentages of the 12-genus sum are rounded to 2 decimals (the precision of the Centurion
  training table, whose smallest non-zero value is 0.01 %), then CLR (pseudo-count 0.01) and log1p(%) exactly as in
  `common.load`. Replicates are averaged after the transform.
- Model: `scripts/14_external_midas.py` imports `scripts/11_locked_nested_loso.py` unchanged (FSET ARC16S) and reruns
  steps 1-3 of its fold procedure with all 288 labelled Centurion samples as training data and five study-grouped inner
  folds; one model serves both regions.
- k-shot recalibration: digesters with a regime label and a numeric temperature; each draw takes
  max(1, round(k x thermophilic prevalence)) thermophilic digesters and the rest mesophilic, recomputes the conformal
  quantile on those k digesters (same finite-sample rule `qhat`), and scores the remaining digesters. Seed 20261209.
- Bootstrap: digesters resampled with replacement, 2,000 times; resamples with a single class skipped; percentile CI.
- Additional descriptive outputs (not endpoints): sensitivity/specificity, bias and R² of the point prediction,
  coverage split by regime, predictions for the 23 digesters with unreported regime.
- Run command: `python -E -P scripts/14_external_midas.py external/MiDAS5/extracted` (LightGBM is in the user
  site-packages, so `-I` cannot be used; `-P` keeps the data folder off the import path). A dry check of feature
  construction only (no prediction) gave 284 V3-V5 digesters (562 of 570 samples kept) and 136 V4 digesters (209 kept).
