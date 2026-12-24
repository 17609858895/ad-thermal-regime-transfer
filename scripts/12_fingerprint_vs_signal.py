"""Study fingerprint versus thermal signal, per feature (explains the resolution-transfer relation).

For every feature x_j (all views, 288 temperature-labelled samples, 37 studies):
  R2_study  : share of variance explained by study identity (one-way ANOVA)
  R2_temp   : share explained by temperature (cubic polynomial in temperature)
  excess    : R2_study - R2_temp, variance tied to study identity beyond temperature ("study fingerprint")
  rnd_R2 / loso_R2 : univariate temperature prediction (cubic in x_j), random 5-fold vs leave-one-study-out
  gap       : rnd_R2 - loso_R2
Outputs: results/fingerprint/feature_fingerprint.csv, view_summary.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from common import load, RES

OUT = RES / "fingerprint"
OUT.mkdir(parents=True, exist_ok=True)
meta, views = load()
ok = meta["temp_C"].notna().values
t = meta.loc[ok, "temp_C"].values.astype(float)
g = meta.loc[ok, "study"].values


def poly(v, d=3):
    z = (v - v.mean()) / (v.std() + 1e-12)
    return np.column_stack([z ** k for k in range(d + 1)])


def r2(yv, pv):
    return 1 - np.sum((yv - pv) ** 2) / np.sum((yv - yv.mean()) ** 2)


def fit_pred(xa, ya, xb):
    mu, sd = xa.mean(), xa.std() + 1e-12
    A = np.column_stack([((xa - mu) / sd) ** k for k in range(4)])
    B = np.column_stack([((xb - mu) / sd) ** k for k in range(4)])
    coef, *_ = np.linalg.lstsq(A, ya, rcond=None)
    return np.clip(B @ coef, t.min() - 5, t.max() + 5)


rows = []
kf = list(KFold(5, shuffle=True, random_state=0).split(t))
studies = np.unique(g)
for vname, df in views.items():
    Xv = df.values[ok].astype(float)
    for j, col in enumerate(df.columns):
        x = Xv[:, j]
        if np.nanstd(x) < 1e-9 or np.isnan(x).any():
            continue
        sst = np.sum((x - x.mean()) ** 2)
        ssw = sum(np.sum((x[g == s] - x[g == s].mean()) ** 2) for s in studies)
        R2s = 1 - ssw / sst
        P = poly(t)
        coef, *_ = np.linalg.lstsq(P, x, rcond=None)
        R2t = r2(x, P @ coef)
        pr = np.zeros(len(t))
        for tr, va in kf:
            pr[va] = fit_pred(x[tr], t[tr], x[va])
        pl = np.zeros(len(t))
        for s in studies:
            te = g == s
            pl[te] = fit_pred(x[~te], t[~te], x[te])
        rows.append(dict(view=vname, feature=col, R2_study=R2s, R2_temp=R2t, excess=R2s - R2t,
                         rnd_R2=r2(t, pr), loso_R2=r2(t, pl)))
F = pd.DataFrame(rows)
F["gap"] = F["rnd_R2"] - F["loso_R2"]
F.to_csv(OUT / "feature_fingerprint.csv", index=False)
V = F.groupby("view").agg(n=("feature", "size"), median_R2_study=("R2_study", "median"),
                          median_R2_temp=("R2_temp", "median"), median_excess=("excess", "median"),
                          median_gap=("gap", "median"), median_loso=("loso_R2", "median")).reset_index()
V.to_csv(OUT / "view_summary.csv", index=False)
rho, p = spearmanr(F["excess"], F["gap"])
rho2, p2 = spearmanr(F["excess"], F["loso_R2"])
pd.set_option("display.width", 200)
print(V.round(3).to_string(index=False))
print(f"Spearman excess vs gap: rho={rho:.3f} p={p:.2e}; excess vs LOSO R2: rho={rho2:.3f} p={p2:.2e}; n={len(F)}")
print(F.sort_values("loso_R2", ascending=False).head(12)[["view", "feature", "R2_study", "R2_temp", "excess", "rnd_R2", "loso_R2"]].round(3).to_string(index=False))
