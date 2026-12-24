# Amendment v1.2: external cross-platform test on MiDAS 5 (declared 2026-12-09, before any MiDAS data were downloaded)

## Data (to be downloaded only after the user's approval)
- Source: Figshare 10.6084/m9.figshare.24219199.v2, file `data.zip` (200.8 MB), the authors' data for the MiDAS 5 R scripts
  (Dueholm et al. 2024, Nat Commun, doi 10.1038/s41467-024-49641-y; code github.com/msdueholm/MiDAS5).
- Files used: `DataS1_AD_metadata_231220.txt` (Temperature, Temperature_range, Country, Continent, SampleID),
  `V35_reverse_250bp_ASVtab.txt` + `V35_ASV_vs_MiDAS_5.2.sintax` (archaea-specific primers, primary),
  `V4_ASVtab.txt` + `V4_ASV_vs_MiDAS_5.2.sintax` (bacteria + archaea primers, replicate platform check).

## Model (fixed; trained once on all 288 temperature-labelled Centurion samples)
- Feature set `ARC16S`: the 12 archaeal genera only (CLR with pseudo-count 0.01, plus log1p %), i.e. the ARC and ARCRAW views
  without the KEGG-module features (M00357, M00567, H2_share), which 16S data cannot provide.
- Same components and inner rules as protocol v1: LightGBM point grid chosen by inner study-grouped RMSE; 2-regime gate and
  experts; set variants INT and MIX2-H calibrated on inner study-grouped out-of-fold scores, α = 0.10.
- In-domain reference: the same feature set evaluated by nested LOSO on Centurion (`11_locked_nested_loso.py ARC16S`).

## MiDAS processing (fixed)
- Sum ASV reads to genus with the MiDAS 5.2 SINTAX taxonomy; map synonyms (Methanosaeta → Methanothrix).
- Keep the 12 Centurion genera, renormalise to 100% of their sum. Exclude samples with < 1,000 reads on these genera.
- Unit of analysis: digester (AD_id); the two biological replicates are averaged after CLR.
- Labels: `Temperature_range` ∈ {Mesophilic, Thermophilic}; numeric `Temperature` where reported. Other classes excluded.

## Endpoints (fixed)
- Primary: digester-level AUC of P(thermophilic), V3-V5 data. Reported with a digester bootstrap CI (2,000 resamples).
  Reading: AUC ≥ 0.80 = the regime signal transfers across platform; < 0.70 = it does not.
- Secondary:
  1. regime accuracy at the 0.5 cut; temperature MAE against numeric temperature;
  2. coverage and size of Centurion-calibrated sets (expected to under-cover if the platform shifts the scale);
  3. deployment-unit recalibration: conformal threshold re-estimated from k labelled MiDAS digesters
     (k = 10, 20, 40; 200 random draws stratified by regime), coverage and size on the remaining digesters;
  4. the same endpoints on V4 data; per-continent breakdown.
- No model refitting on MiDAS labels except the threshold recalibration in secondary endpoint 3.

## Disclosure
The MiDAS paper reports about 86% mesophilic, 6% thermophilic and 8% unreported digesters (about 17 thermophilic),
so the primary AUC will have a wide interval. The figshare record states no data licence; the article is CC BY 4.0.
