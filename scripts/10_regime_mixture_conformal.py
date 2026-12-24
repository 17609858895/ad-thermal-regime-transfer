"""Regime-mixture conformal prediction sets for a bimodal process variable (operating temperature).

Predictive density for sample x (two thermal regimes, threshold 45 C):
    f(y|x) = p(x) N(y; mu_hi(x), s_hi^2) + (1 - p(x)) N(y; mu_lo(x), s_lo^2)
p(x)      : gate classifier P(thermophilic | microbiome)
mu_r(x)   : regime-specific regressors trained only on samples of regime r
s_r       : within-regime residual SD estimated from inner out-of-fold residuals
Conformal : score = -f(y|x); threshold from inner OOF scores of the TRAINING studies only;
            set = {y : f(y|x) >= t}, which is one interval when the regime is clear and two disjoint
            intervals when the gate is uncertain.
Calibration variants: grp (study-grouped inner folds -> study exchangeability), rnd (random inner folds),
            grp_w (each calibration study weighted equally).
Outer validation: leave-one-study-out. Baselines (interval methods) come from 09_conformal_sets.py.
Usage: python scripts/10_regime_mixture_conformal.py
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from common import load, concat, RES

ALPHA = 0.10
THR = 45.0
GRID = np.arange(0.0, 70.01, 0.25)
OUT = RES / "regime_mixture_conformal"
OUT.mkdir(parents=True, exist_ok=True)
meta, views = load()
X_all = concat(views, ["ARC", "ARCRAW", "FUN", "DIV", "FAM"])
ok = meta["temp_C"].notna().values
X, y, g = X_all.values[ok], meta.loc[ok, "temp_C"].values, meta.loc[ok, "study"].values
samples = meta.loc[ok, "sample"].values


def gate():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=0)


def expert():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=5, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=0)


def fit_parts(Xa, ya, Xb):
    z = (ya > THR).astype(int)
    if z.min() == z.max():
        p = np.full(len(Xb), z.mean())
    else:
        p = gate().fit(Xa, z).predict_proba(Xb)[:, 1]
    mu_hi = expert().fit(Xa[z == 1], ya[z == 1]).predict(Xb) if z.sum() > 5 else np.full(len(Xb), ya[z == 1].mean())
    mu_lo = expert().fit(Xa[z == 0], ya[z == 0]).predict(Xb) if (1 - z).sum() > 5 else np.full(len(Xb), ya[z == 0].mean())
    return p, mu_hi, mu_lo


def oof_parts(Xa, ya, splits):
    P = np.zeros((len(ya), 3))
    for tr, va in splits:
        P[va] = np.column_stack(fit_parts(Xa[tr], ya[tr], Xa[va]))
    return P


def sig_from(P, ya):
    z = ya > THR
    s_hi = np.sqrt(np.mean((ya[z] - P[z, 1]) ** 2)) if z.any() else 2.0
    s_lo = np.sqrt(np.mean((ya[~z] - P[~z, 2]) ** 2)) if (~z).any() else 2.0
    return max(s_hi, 0.5), max(s_lo, 0.5)


def dens(y_, P, s_hi, s_lo):
    p, mh, ml = P[:, 0], P[:, 1], P[:, 2]
    n = lambda v, m, s: np.exp(-0.5 * ((v - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    if np.ndim(y_) == 1 and len(y_) == len(p):
        return p * n(y_, mh, s_hi) + (1 - p) * n(y_, ml, s_lo)
    return p[:, None] * n(GRID[None, :], mh[:, None], s_hi) + (1 - p[:, None]) * n(GRID[None, :], ml[:, None], s_lo)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(p_cal, z_cal, groups_cal, p_apply):
    """Study-calibrated Platt scaling of the gate: fitted on study-held-out gate outputs (cross-fitted by
    halves of studies for the calibration scores, full fit for the test set)."""
    z_cal = z_cal.astype(int)
    if z_cal.min() == z_cal.max():
        return p_cal, p_apply
    full = LogisticRegression(C=1.0).fit(logit(p_cal)[:, None], z_cal)
    out_cal = np.zeros_like(p_cal)
    us = np.unique(groups_cal)
    half = set(np.random.default_rng(0).choice(us, len(us) // 2, replace=False))
    a = np.array([u in half for u in groups_cal])
    for fit_m, app_m in [(a, ~a), (~a, a)]:
        if z_cal[fit_m].min() == z_cal[fit_m].max():
            out_cal[app_m] = full.predict_proba(logit(p_cal[app_m])[:, None])[:, 1]
        else:
            lr = LogisticRegression(C=1.0).fit(logit(p_cal[fit_m])[:, None], z_cal[fit_m])
            out_cal[app_m] = lr.predict_proba(logit(p_cal[app_m])[:, None])[:, 1]
    return out_cal, full.predict_proba(logit(p_apply)[:, None])[:, 1]


def wq(scores, w, level):
    o = np.argsort(scores)
    s, ww = np.append(scores[o], np.inf), np.append(w[o], w.mean())
    return s[np.searchsorted(np.cumsum(ww) / ww.sum(), level)]


def one_fold(s):
    te = g == s
    Xa, ya, ga, Xb = X[~te], y[~te], g[~te], X[te]
    sp_grp = list(GroupKFold(min(5, len(np.unique(ga)))).split(Xa, ya, ga))
    sp_rnd = list(KFold(5, shuffle=True, random_state=0).split(Xa))
    Pt = np.column_stack(fit_parts(Xa, ya, Xb))
    res = {"sample": samples[te], "study": s, "y": y[te], "p_thermo": Pt[:, 0], "mu_hi": Pt[:, 1], "mu_lo": Pt[:, 2],
           "mix_mean": Pt[:, 0] * Pt[:, 1] + (1 - Pt[:, 0]) * Pt[:, 2],
           "map_pred": np.where(Pt[:, 0] >= 0.5, Pt[:, 1], Pt[:, 2])}
    sets, sweep = {}, {}
    w_st = 1.0 / pd.Series(ga).map(pd.Series(ga).value_counts()).values
    for tag, sp in [("rnd", sp_rnd), ("grp", sp_grp)]:
        Pc = oof_parts(Xa, ya, sp)
        s_hi, s_lo = sig_from(Pc, ya)
        sc = -dens(ya, Pc, s_hi, s_lo)
        variants = {tag: np.ones(len(ya))}
        if tag == "grp":
            variants["grp_w"] = w_st
        for v, w in variants.items():
            t = wq(sc, w, 1 - ALPHA)
            sets[v] = dens(None, Pt, s_hi, s_lo) >= -t
        # study-calibrated gate (Platt scaling on the inner OOF gate outputs) -> recalibrated mixture
        pc_cal, pt_cal = platt(Pc[:, 0], ya > THR, ga if tag == "grp" else np.arange(len(ya)) % 5, Pt[:, 0])
        Pc2, Pt2 = Pc.copy(), Pt.copy()
        Pc2[:, 0], Pt2[:, 0] = pc_cal, pt_cal
        sc2 = -dens(ya, Pc2, s_hi, s_lo)
        t2 = wq(sc2, np.ones(len(ya)), 1 - ALPHA)
        sets[f"{tag}_cal"] = dens(None, Pt2, s_hi, s_lo) >= -t2
        res[f"p_thermo_cal_{tag}"] = pt_cal
        sweep[f"MIX-{tag}"] = (sc, dens(None, Pt, s_hi, s_lo))
        sweep[f"MIX-{tag}_cal"] = (sc2, dens(None, Pt2, s_hi, s_lo))
        mu_c = Pc[:, 0] * Pc[:, 1] + (1 - Pc[:, 0]) * Pc[:, 2]
        mu_t = Pt[:, 0] * Pt[:, 1] + (1 - Pt[:, 0]) * Pt[:, 2]
        sweep[f"INT-{tag}"] = (np.abs(ya - mu_c), mu_t)
        res[f"s_hi_{tag}"], res[f"s_lo_{tag}"] = s_hi, s_lo
    return pd.DataFrame(res), sets, sweep


outs = Parallel(n_jobs=int(os.environ.get("NJOBS", 10)), verbose=5)(delayed(one_fold)(s) for s in np.unique(g))
pred = pd.concat([o[0] for o in outs], ignore_index=True)
step = GRID[1] - GRID[0]
rows = []
for v in ["rnd", "grp", "grp_w", "rnd_cal", "grp_cal"]:
    S = np.vstack([o[1][v] for o in outs])
    yy = pred["y"].values
    idx = np.clip(np.round(yy / step).astype(int), 0, len(GRID) - 1)
    cov = S[np.arange(len(yy)), idx]
    size = S.sum(1) * step
    ncomp = (np.diff(S.astype(int), axis=1) == 1).sum(1) + S[:, 0]
    resolved = (~S[:, GRID > THR].any(1) | ~S[:, GRID <= THR].any(1)) & S.any(1)
    pred[f"covered_{v}"], pred[f"size_{v}"], pred[f"ncomp_{v}"] = cov, size, ncomp
    pred[f"set_{v}"] = ["; ".join(f"{GRID[a]:.1f}-{GRID[b]:.1f}" for a, b in
                                  zip(np.where(np.diff(np.r_[0, r.astype(int)]) == 1)[0],
                                      np.where(np.diff(np.r_[r.astype(int), 0]) == -1)[0])) for r in S]
    st = pd.Series(cov).groupby(pred["study"].values).mean()
    ex = yy >= 20
    rows.append(dict(method=f"MIX-{v}", coverage=cov.mean(), study_mean_coverage=st.mean(),
                     frac_studies_below_80=(st < 0.8).mean(), mean_size_C=size.mean(), median_size_C=np.median(size),
                     two_component=np.mean(ncomp >= 2), regime_resolved=resolved.mean(),
                     coverage_excl_psychro=cov[ex].mean(), size_excl_psychro=size[ex].mean()))
summ = pd.DataFrame(rows)
# ---- coverage-size trade-off across alpha (identical calibration data for every method)
step = GRID[1] - GRID[0]
yy = pred["y"].values
gi = np.clip(np.round(yy / step).astype(int), 0, len(GRID) - 1)
curve = []
for a in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    for meth in outs[0][2].keys():
        S_all = []
        for o in outs:
            sc, obj = o[2][meth]
            o_ = np.sort(sc)
            k = min(int(np.ceil((len(sc) + 1) * (1 - a))) - 1, len(sc) - 1)
            t = o_[k]
            if meth.startswith("INT"):
                S_all.append((GRID[None, :] >= (obj - t)[:, None]) & (GRID[None, :] <= (obj + t)[:, None]))
            else:
                S_all.append(obj >= -t)
        S = np.vstack(S_all)
        cov = S[np.arange(len(yy)), gi]
        nc = (np.diff(S.astype(int), axis=1) == 1).sum(1) + S[:, 0]
        res_ = (~S[:, GRID > THR].any(1) | ~S[:, GRID <= THR].any(1)) & S.any(1)
        curve.append(dict(alpha=a, method=meth, coverage=cov.mean(), mean_size_C=S.sum(1).mean() * step,
                          median_size_C=np.median(S.sum(1)) * step, two_component=np.mean(nc >= 2),
                          regime_resolved=res_.mean(),
                          study_mean_coverage=pd.Series(cov).groupby(pred["study"].values).mean().mean()))
curve = pd.DataFrame(curve)
curve.to_csv(OUT / "coverage_size_curve.csv", index=False)
print(curve.pivot_table(index="alpha", columns="method", values=["coverage", "mean_size_C"]).round(3).to_string())
print(curve.pivot_table(index="alpha", columns="method", values=["regime_resolved"]).round(3).to_string())
pred.to_csv(OUT / "loso_mixture_predictions.csv", index=False)
summ.to_csv(OUT / "mixture_conformal_summary.csv", index=False)
z = (pred["y"] > THR).astype(int)
pt = dict(AUC_gate=roc_auc_score(z, pred["p_thermo"]), regime_acc=np.mean((pred["p_thermo"] >= .5) == z),
          R2_mix_mean=r2_score(pred["y"], pred["mix_mean"]), RMSE_mix_mean=np.sqrt(np.mean((pred["y"] - pred["mix_mean"]) ** 2)),
          R2_map=r2_score(pred["y"], pred["map_pred"]), MAE_map=np.mean(np.abs(pred["y"] - pred["map_pred"])),
          MAE_map_correct_regime=np.mean(np.abs(pred["y"] - pred["map_pred"])[((pred["p_thermo"] >= .5) == z) & (pred["y"] >= 20)]))
pd.Series(pt).to_csv(OUT / "mixture_point_metrics.csv")
pd.set_option("display.width", 250)
print(pd.Series(pt).round(3).to_string())
print(summ.round(3).to_string(index=False))
