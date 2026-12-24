# Thermal regime of anaerobic digesters from microbiome data

Core code and summary results for the study "Two methanogen genera reveal the thermal regime, but not the temperature, of anaerobic digesters across studies and sequencing platforms".

The analysis asks which operating conditions can be inferred from the microbiome of an anaerobic digester when entire studies, countries, continents and a sequencing platform are withheld. It covers the leave-one-study-out screening of eight process variables, the nested evaluation of temperature models and prediction sets, regime classifiers and genus ratios, adjusted effects of thermophilic operation, and the external test on the MiDAS 5 survey.

## Data

The input data are not redistributed here.

1. Metagenomes: supplementary files of Centurion et al. (2024), https://doi.org/10.1186/s40793-023-00545-2. Place the workbooks in `source_data/`.
2. External survey: MiDAS 5 release of Dueholm et al. (2024), https://doi.org/10.6084/m9.figshare.24219199. Extract the release to `external/MiDAS5/extracted/` and pass this folder as the argument of `scripts/14_external_midas.py`.

## Running the analysis

Python 3.12; install `requirements.txt` and run the scripts from the repository root.

| Step | Scripts |
|---|---|
| Data preparation | `00`, `01` |
| Screening of eight process variables | `02`, `02b`, `31`, `32` |
| Benchmark of 25 temperature learners and 20 classifiers | `03`, `04`, `08` |
| Adjusted effects and placebo test | `05`, `23` |
| Thermal optima and SHAP values | `07`, `12` |
| Exploratory prediction sets | `09`, `10` |
| Nested evaluation (studies, countries, continents) | `11`, `run_locked_chain.sh`, `run_amendment_chain.sh` |
| External test and recalibration | `14`, `15`, `16`, `19`, `22` |
| Samples without a reported temperature | `06`, `17`, `28` |
| Regime classifiers, genus ratios, single genera and two-value rule | `20`, `21`, `24`, `25`, `26`, `29`, `30`, `33` |
| Supplementary tables | `18`, `27` |
| Figures | `figs/run_all_figures.sh`, `figs/run_si_figures.sh` |

`protocol/` contains the written protocol and its amendments, dated before the corresponding runs, with the file hashes recorded at that time. File paths in the scripts were adapted for this repository, so their hashes differ from the recorded ones. `results/` contains the summary tables and model predictions behind the figures. Values reported by the original authors for single samples or digesters were removed from these files and Tables S1, S11 and S14 from the workbook, because they belong to the source data. The scripts regenerate the complete files, which the figure scripts need, together with the random draws and the SHAP values by sample.

## Names used in the code

| Code | Paper |
|---|---|
| `AGG`, `THERMO`, `ARC16S` | 121 features; 121 features and 395 MAGs; 12 genera |
| `INT`, `MIX2-H` | interval; two-regime set |
| `gate`, `expert` | regime classifier; temperature model within a regime |
| `R0`, `R1` | threshold only; shift and threshold |

## Licence

Code: MIT. The source data remain under the licences of their authors.
