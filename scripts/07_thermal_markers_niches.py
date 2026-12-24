"""Interpretation layer for the microbial thermometer.
(1) SHAP (TreeExplainer, LightGBM) on all labelled samples + marker stability across 10 study-grouped folds
(2) Thermal niches: abundance-weighted optimum and tolerance of each MAG / family / archaeal genus,
    with study-bootstrap 95% intervals and the number of studies in which the taxon occurs.
SHAP and niches describe learned associations; they are not causal effects.
"""
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from common import load, concat, RES, D

OUT = RES / "thermal_markers"
OUT.mkdir(parents=True, exist_ok=True)
meta, views = load()
VIEWS = ["ARC", "FUN", "DIV", "FAM"]
X = concat(views, VIEWS)
view_of = {c: v for v in VIEWS for c in views[v].columns}
ok = meta["temp_C"].notna().values
Xv, y, g = X[ok], meta.loc[ok, "temp_C"].values, meta.loc[ok, "study"].values


def model():
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=0)


# ---- (1) SHAP on full data
m = model().fit(Xv, y)
sv = shap.TreeExplainer(m).shap_values(Xv)
imp = pd.DataFrame({"feature": X.columns, "view": [view_of[c] for c in X.columns], "mean_abs_shap": np.abs(sv).mean(0)})
imp = imp.sort_values("mean_abs_shap", ascending=False)
pd.DataFrame(sv, columns=X.columns, index=meta.loc[ok, "sample"]).to_csv(OUT / "shap_values_full.csv")
imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()


# ---- marker stability across study-grouped folds
def fold_rank(tr):
    mm = model().fit(Xv.iloc[tr], y[tr])
    s = np.abs(shap.TreeExplainer(mm).shap_values(Xv.iloc[tr])).mean(0)
    return pd.Series(s, index=X.columns).rank(ascending=False)


ranks = Parallel(n_jobs=4)(delayed(fold_rank)(tr) for tr, _ in GroupKFold(10).split(Xv, y, g))
R = pd.concat(ranks, axis=1)
imp = imp.set_index("feature")
imp["top20_freq"] = (R <= 20).mean(1)
imp["median_rank"] = R.median(1)
imp.reset_index().to_csv(OUT / "shap_importance_stability.csv", index=False)
print(imp.head(25).round(3).to_string())
print(imp.groupby("view")["share"].sum().round(3))

# ---- (2) thermal niches
tax = pd.read_csv(D / "mag_taxonomy.csv", index_col=0)
A_mag = np.expm1(views["MAG"][ok]).clip(lower=0)
A_mag.columns = [c[4:] for c in A_mag.columns]
A_fam = np.expm1(views["FAM"][ok]).clip(lower=0)
A_arc = np.expm1(views["ARCRAW"][ok]).clip(lower=0)


def niche(A, yv):
    w = A.sum(0) + 1e-12
    opt = (A.mul(yv, axis=0)).sum(0) / w
    tol = np.sqrt((A.mul((yv[:, None] - opt.values[None, :]) ** 2, axis=0)).sum(0) / w)
    return opt, tol


rows = []
rng = np.random.default_rng(0)
us = np.unique(g)
for name, A in [("MAG", A_mag), ("family", A_fam), ("archaeal_genus", A_arc)]:
    opt, tol = niche(A, y)
    boots = []
    for b in range(300):
        pick = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(g == s)[0] for s in pick])
        Ab = A.iloc[idx]
        keep = Ab.sum(0) > 0
        o, _ = niche(Ab.loc[:, keep], y[idx])
        boots.append(o.reindex(A.columns))
    Bt = pd.concat(boots, axis=1)
    nstud = (A > 0).groupby(g).any().sum(0)
    df = pd.DataFrame({"level": name, "taxon": A.columns, "optimum_C": opt.values, "tolerance_C": tol.values,
                       "opt_lo": Bt.quantile(0.025, axis=1).values, "opt_hi": Bt.quantile(0.975, axis=1).values,
                       "n_studies": nstud.reindex(A.columns).values, "prevalence": (A > 0).mean(0).values,
                       "mean_abund": A.mean(0).values})
    if name == "MAG":
        df = df.join(tax[["phylum", "family", "genus", "species"]], on="taxon")
    rows.append(df)
niches = pd.concat(rows, ignore_index=True)
niches.to_csv(OUT / "thermal_niches.csv", index=False)
print(niches[niches.level == "archaeal_genus"].round(2).to_string(index=False))
print(niches[niches.level == "family"].sort_values("optimum_C").round(2).to_string(index=False))
