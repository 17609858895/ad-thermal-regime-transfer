# Deployment v1: recovery of unreported temperatures with the locked procedure (declared 2026-12-10, before running)

Replaces the exploratory recovery (`scripts/06_recover_unreported.py`, v1 round), which used an earlier model and an
unlocked calibration.

Procedure (no new choices): `scripts/11_locked_nested_loso.py` (AGG feature set) is imported unchanged and its fold
procedure `one_fold` is run once with all 288 temperature-labelled samples as training data and the 26 samples without a
numeric temperature as the held-out unit. Each unreported study is a new study for the model, which matches study-level
calibration. Inside the fold everything follows protocol v1: point-model grid chosen by inner study-grouped RMSE,
2- and 3-regime gates and experts, six set variants calibrated on inner study-grouped out-of-fold scores, and the variant
selection rule (SEL) at α = 0.10.

Reported outputs
- Primary set: MIX2-H (fixed variant). Reason: in the locked nested evaluation the per-fold selection (SEL) failed its
  pre-registered endpoint (coverage 0.844), while the fixed MIX2-H reached 0.903 at 20.9 °C mean width.
- Also reported: the variant SEL picks, its set, and the INT interval; P(thermophilic) from the 2-regime gate; the
  selected point prediction.
- Independent check (as in the exploratory round): Calusinska_2016 (original paper: mesophilic full-scale digesters) and
  Ruiz-Sanchez_2018 (compendium text: mesophilic). A sample counts as correct when P(thermophilic) < 0.5; set-level
  agreement (set confined to ≤ 45 °C) is reported as well.
- Labelled samples outside their locked leave-one-study-out MIX2-H set (`results/locked_v1_AGG/per_sample_sets_alpha010.csv`)
  are listed by study as candidate annotation inconsistencies or transitional states.
