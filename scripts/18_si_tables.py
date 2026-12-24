"""Supplementary Tables S1–S8 from existing results (no model fitting).

Writes tables/SI/TableS*.csv and one workbook tables/SI/SI_Tables_S1-S8.xlsx (one sheet per table).
Run: python scripts/18_si_tables.py
"""
import os
import re
import sys
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "tables", "SI")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)


def rnd(d, n=3):
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(n)
    return d


def sig(d, cols, n=3):
    """Small probabilities and p values: keep significant digits instead of fixed decimals."""
    d = d.copy()
    for c in cols:
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{n}g}")
    return d


# ---------------------------------------------------------------- S1 protocol, amendments and hashes
def table_s1():
    rows, step, when, cond = [], None, None, None
    for line in open(os.path.join(ROOT, "protocol", "LOCK.txt"), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if not re.match(r"^[0-9a-f]{64} \*", line):          # header line of one locking step
            m = re.match(r"^(.*?)\s*\b(locked|declared|re-hashed)\b (\S+) (.*)$", line, re.I)
            step, when, cond = (m.group(1) or "Protocol v1"), m.group(3), f"{m.group(2).lower()} {m.group(4)}"
            continue
        h, f = line.split(" *", 1)
        rows.append(dict(step=step, timestamp=when, condition=cond, file=f, sha256=h))
    d = pd.DataFrame(rows)
    status = {"Protocol v1": "pre-registered", "Amendment v1.1": "pre-registered", "Amendment v1.2": "pre-registered",
              "Amendment v1.2 implementation": "pre-registered (implementation details)",
              "Exploratory E1 (not pre-registered)": "exploratory, declared before running",
              "Amendment v1.3": "pre-registered", "Deployment v1 (recovery)": "declared before running"}
    d["status"] = d.step.map(status).fillna("pre-registered")
    return d[["step", "status", "timestamp", "condition", "file", "sha256"]]


# ---------------------------------------------------------------- S2 learner settings
def _changed(est):
    from sklearn.utils._pprint import _changed_params
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    steps = []
    if isinstance(est, Pipeline):
        pre = [type(s).__name__ for _, s in est.steps[:-1]]
        steps.append("preprocessing: " + " + ".join(pre))
        est = est.steps[-1][1]
    if isinstance(est, TransformedTargetRegressor):
        steps.append("target standardised")
        est = est.regressor
    try:
        ch = _changed_params(est)
    except Exception:                             # non-sklearn estimators (CatBoost)
        ch = {k: v for k, v in est.get_params().items() if v is not None}
    drop = {"random_state", "random_seed", "n_jobs", "thread_count", "verbose", "verbosity"}
    txt = "; ".join(f"{k}={v}" for k, v in ch.items() if k not in drop)
    txt = re.sub(r"\s+", " ", txt)
    return type(est).__name__, "; ".join(steps + [txt]) if txt else "; ".join(steps)


def table_s2():
    from common import regressors, classifiers
    rows = []
    for task, zoo in [("Temperature regression (25-learner benchmark)", regressors()),
                      ("Regime classification (20-learner benchmark)", classifiers())]:
        for name, est in zoo.items():
            cls, par = _changed(est)
            par = re.sub(r"alphas=\[[^\]]*\]", "alphas=10^-2 to 10^3 (11 log-spaced values)", par)
            rows.append(dict(task=task, learner=name, estimator=cls, settings=par))
        if task.startswith("Temperature"):          # transfer-function and mixture learners (scripts/tf_learners.py)
            extra = {
                "WA": ("WA", "weighted averaging of taxon optima; columns: MAG families, MAGs and archaeal genera (%)"),
                "WA-Tol": ("WA", "as WA, taxa weighted by inverse tolerance (tol=True)"),
                "WA-Arch": ("WA", "archaeal genera (%) only; min_occ=2"),
                "MAT": ("MAT", "modern analogue technique, k=5 nearest samples on the WA columns"),
                "RegimeMoE": ("RegimeMoE", "gate: StandardScaler + LogisticRegression(C=0.3, max_iter=5000); experts: "
                              "ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5) per regime"),
            }
            for name, (cls, par) in extra.items():
                rows.append(dict(task=task, learner=name, estimator=cls, settings=par))
    spec = importlib.util.spec_from_file_location("lk", os.path.join(HERE, "11_locked_nested_loso.py"))
    src = open(os.path.join(HERE, "11_locked_nested_loso.py"), encoding="utf-8").read()
    base = re.search(r"BASE = dict\((.*?)\)\n", src, re.S).group(1)
    grid = re.search(r"POINT_GRID = \{(.*?)\n\}", src, re.S).group(1)
    for name, body in re.findall(r'"(C\d_\w+)": dict\((.*?)\),?\n(?=\s*"C|\s*$)', grid + "\n", re.S):
        rows.append(dict(task="Locked thermometer, point-model grid (inner selection)", learner=name,
                         estimator="LGBMRegressor", settings=re.sub(r"\s+", " ", body + "; " + base)))
    for fn, est in [("gate", "LGBMClassifier"), ("expert", "LGBMRegressor")]:
        body = re.search(rf"def {fn}\(\):\n\s+return lgb\.\w+\((.*?)\)\n", src, re.S).group(1)
        rows.append(dict(task="Locked thermometer, regime gate and experts",
                         learner={"gate": "Regime gate", "expert": "Regime expert (each regime)"}[fn],
                         estimator=est, settings=re.sub(r"\s+", " ", body.replace("**BASE", base))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S3 set variants, every locked run
RUNS = [("locked_v1_AGG", "study", "study", "121 features"),
        ("locked_v1_THERMO", "study", "study", "121 features + 395 MAGs"),
        ("locked_v1_ARC16S", "study", "study", "12 archaeal genera"),
        ("locked_v1_AGG_out-country_in-study", "country", "study", "121 features"),
        ("locked_v1_AGG_out-country_in-country", "country", "country", "121 features"),
        ("locked_v1_AGG_out-continent_in-country", "continent", "country", "121 features")]


def table_s3():
    out = []
    for run, outer, inner, feats in RUNS:
        d = pd.read_csv(os.path.join(RES, run, "coverage_size_curve.csv"))
        d.insert(0, "feature_set", feats)
        d.insert(0, "calibration_unit", inner)
        d.insert(0, "held_out_unit", outer)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    return rnd(d)


# ---------------------------------------------------------------- S4 recovered temperatures + labelled outside sets
def table_s4():
    a = pd.read_csv(os.path.join(RES, "recovery_locked", "recovered_temperatures_locked.csv"))
    a = a.rename(columns={"point_sel": "point_estimate_C", "config_sel": "point_model", "p_thermo_2": "P_thermophilic"})
    b = pd.read_csv(os.path.join(RES, "recovery_locked", "labelled_outside_MIX2H_set.csv"))
    b = b.rename(columns={"y": "reported_C", "set_str": "MIX2H_set_90", "size": "set_width_C"})
    return rnd(sig(a, ["P_thermophilic"]), 3), rnd(b, 2)


# ---------------------------------------------------------------- S5 thermal niches
def table_s5():
    d = pd.read_csv(os.path.join(RES, "thermal_markers", "thermal_niches.csv"))
    d = d.rename(columns={"opt_lo": "optimum_CI_lo", "opt_hi": "optimum_CI_hi"})
    return rnd(d, 3).sort_values(["level", "optimum_C"], ascending=[True, False])


# ---------------------------------------------------------------- S6 DML
def table_s6():
    d = pd.read_csv(os.path.join(RES, "dml_temperature", "dml_ate.csv"))
    d = d.rename(columns={"ATE_PLR": "ATE_PLR_SD", "ATE_IRM": "ATE_AIPW_SD", "SE_IRM": "SE_AIPW",
                          "boot_lo": "study_bootstrap_lo", "boot_hi": "study_bootstrap_hi",
                          "random_cc_ATE": "ATE_random_cross_fitting", "drop_Ma2021_ATE": "ATE_without_Ma_2021"})
    d = d.sort_values("ATE_PLR_SD", key=np.abs, ascending=False)
    return rnd(sig(d, ["p", "q_BH", "placebo_p"], 2), 4)


# ---------------------------------------------------------------- S7 MiDAS per digester
def table_s7():
    d = pd.read_csv(os.path.join(RES, "external_MiDAS5", "external_digester_predictions.csv"))
    d = d.rename(columns={"AD": "digester", "Temperature_range": "reported_regime",
                          "Temperature": "reported_C", "p_thermo": "P_thermophilic", "point": "point_estimate_C",
                          "mix_mean": "mixture_mean_C", "region": "primer_region"})
    d["primer_region"] = d.primer_region.replace({"V35": "V3–V5", "V4": "V4"})
    return rnd(sig(d, ["P_thermophilic"]), 3)


# ---------------------------------------------------------------- S8 amendment v1.3
def table_s8():
    a = pd.read_csv(os.path.join(RES, "kshot_internal_v1_3", "kshot_per_country.csv"))
    a = a.rename(columns={"cov_p05": "coverage_p05", "cov_p95": "coverage_p95", "width": "width_C", "MAE": "MAE_C"})
    r = pd.read_csv(os.path.join(RES, "kshot_internal_v1_3", "kshot_draw_study_rows.csv"))
    g = r.groupby(["country", "study", "k", "method"])
    b = pd.DataFrame({"n_test": g.n_test.first(), "draws": g.draw.nunique(),
                      "coverage": g.cov_sum.sum() / g.n_test.sum(),
                      "width_C": g.width_sum.sum() / g.n_test.sum(),
                      "MAE_C": g.abserr_sum.sum() / g.n_test.sum()}).reset_index()
    return rnd(a, 3), rnd(b, 3)


def main():
    s4a, s4b = table_s4()
    s8a, s8b = table_s8()
    tabs = [("S1", "TableS1_protocol_hashes", table_s1()), ("S2", "TableS2_learner_settings", table_s2()),
            ("S3", "TableS3_set_variants", table_s3()), ("S4a", "TableS4a_recovered_temperatures", s4a),
            ("S4b", "TableS4b_labelled_outside_sets", s4b), ("S5", "TableS5_thermal_niches", table_s5()),
            ("S6", "TableS6_DML", table_s6()), ("S7", "TableS7_MiDAS_digesters", table_s7()),
            ("S8a", "TableS8a_kshot_by_country", s8a), ("S8b", "TableS8b_kshot_by_study", s8b)]
    with pd.ExcelWriter(os.path.join(OUT, "SI_Tables_S1-S8.xlsx"), engine="openpyxl") as xw:
        for sheet, stem, d in tabs:
            d.to_csv(os.path.join(OUT, stem + ".csv"), index=False, encoding="utf-8-sig")
            d.to_excel(xw, sheet_name="Table " + sheet, index=False)
            ws = xw.sheets["Table " + sheet]
            for j, c in enumerate(d.columns, start=1):
                w = max(len(str(c)), *(len(str(v)) for v in d[c].head(200))) if len(d) else len(str(c))
                ws.column_dimensions[ws.cell(1, j).column_letter].width = min(60, max(9, w + 2))
            ws.freeze_panes = "A2"
            print(f"Table {sheet}: {d.shape[0]} rows x {d.shape[1]} columns -> {stem}.csv")


if __name__ == "__main__":
    main()
