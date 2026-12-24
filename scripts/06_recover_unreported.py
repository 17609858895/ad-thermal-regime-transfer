"""Deploy the microbial thermometer on samples whose temperature is unreported (or text-only) in the compendium.

Thermometer = regime gate P(thermophilic | microbiome) + regime-specific regressors + LightGBM point estimate,
with regime-mixture conformal sets calibrated on study-held-out (GroupKFold) predictions of all labelled data.
Independent check: Calusinska_2016 (original paper: all digesters mesophilic) and Ruiz-Sanchez_2018
(compendium text "mesophilic"). Also lists labelled samples whose reported temperature falls outside their
LOSO conformal set (candidate annotation inconsistencies / transitional states).
Usage: python scripts/06_recover_unreported.py
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from common import load, concat, RES

OUT = RES / "recovery"
OUT.mkdir(parents=True, exist_ok=True)
THR, ALPHA = 45.0, 0.10
GRID = np.arange(0.0, 70.01, 0.25)

meta, views = load()
X_all = concat(views, ["ARC", "ARCRAW", "FUN", "DIV", "FAM"])
lab = meta["temp_C"].notna().values
X, y, g = X_all.values[lab], meta.loc[lab, "temp_C"].values, meta.loc[lab, "study"].values
Xu = X_all.values[~lab]


def gate():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1, random_state=0)


def expert():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=5, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1, random_state=0)


def point():
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1, random_state=0)


def parts(Xa, ya, Xb):
    z = (ya > THR).astype(int)
    return (gate().fit(Xa, z).predict_proba(Xb)[:, 1], expert().fit(Xa[z == 1], ya[z == 1]).predict(Xb),
            expert().fit(Xa[z == 0], ya[z == 0]).predict(Xb))


def dens(yv, p, mh, ml, sh, sl, grid=False):
    n = lambda v, m, s: np.exp(-0.5 * ((v - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    if grid:
        return p[:, None] * n(GRID[None, :], mh[:, None], sh) + (1 - p[:, None]) * n(GRID[None, :], ml[:, None], sl)
    return p * n(yv, mh, sh) + (1 - p) * n(yv, ml, sl)


# study-held-out calibration on all labelled data
P = np.zeros((len(y), 3))
for tr, va in GroupKFold(5).split(X, y, g):
    P[va] = np.column_stack(parts(X[tr], y[tr], X[va]))
z = y > THR
sh = np.sqrt(np.mean((y[z] - P[z, 1]) ** 2))
sl = np.sqrt(np.mean((y[~z] - P[~z, 2]) ** 2))
sc = np.sort(-dens(y, P[:, 0], P[:, 1], P[:, 2], sh, sl))
t = sc[min(int(np.ceil((len(sc) + 1) * (1 - ALPHA))) - 1, len(sc) - 1)]

pu = np.column_stack(parts(X, y, Xu))
S = dens(None, pu[:, 0], pu[:, 1], pu[:, 2], sh, sl, grid=True) >= -t
pt = point().fit(X, y).predict(Xu)


def segs(r):
    on = np.where(np.diff(np.r_[0, r.astype(int)]) == 1)[0]
    off = np.where(np.diff(np.r_[r.astype(int), 0]) == -1)[0]
    return "; ".join(f"{GRID[a]:.0f}-{GRID[b]:.0f}" for a, b in zip(on, off))


out = meta.loc[~lab, ["sample", "study", "reactor", "country", "arc_temp", "temp_regime"]].copy()
out = out.rename(columns={"temp_regime": "reported_text_regime"})
out["P_thermophilic"] = pu[:, 0]
out["T_point_LightGBM"] = pt
out["T_if_meso"] = pu[:, 2]
out["T_if_thermo"] = pu[:, 1]
out["set90"] = [segs(r) for r in S]
out["set_regime"] = ["Thermophilic" if not r[GRID <= THR].any() else "Mesophilic/psychrophilic" if not r[GRID > THR].any()
                     else "Both regimes" for r in S]
lit = {"Calusinska_2016": "Mesophilic (original paper: 20 mesophilic full-scale digesters)",
       "Ruiz-Sanchez_2018": "Mesophilic (compendium text)"}
out["independent_label"] = out["study"].map(lit).fillna("none available")
out.to_csv(OUT / "recovered_temperatures.csv", index=False)
chk = out[out["study"].isin(lit)]
agree = (chk["set_regime"] == "Mesophilic/psychrophilic").mean()
agree_p = (chk["P_thermophilic"] < 0.5).mean()
print(f"calibration: s_hi={sh:.2f} s_lo={sl:.2f} t={t:.4f}")
print(f"independent check (n={len(chk)}): set confined to meso = {agree:.2f}; gate says meso = {agree_p:.2f}")
pd.set_option("display.width", 250)
print(out.drop(columns=["country"]).round(2).to_string(index=False))

# labelled samples outside their LOSO set (from 10_regime_mixture_conformal.py output)
f = RES / "regime_mixture_conformal" / "loso_mixture_predictions.csv"
if f.exists():
    L = pd.read_csv(f)
    flag = L[~L["covered_grp_cal"].astype(bool)][["sample", "study", "y", "p_thermo_cal_grp", "set_grp_cal"]]
    flag = flag.merge(meta[["sample", "arc_temp", "reactor", "feed_text"]], on="sample", how="left")
    flag.to_csv(OUT / "loso_outside_set.csv", index=False)
    print("\nLabelled samples outside their 90% LOSO set:", len(flag), "of", len(L))
    print(flag.groupby("study").size().sort_values(ascending=False).to_string())
