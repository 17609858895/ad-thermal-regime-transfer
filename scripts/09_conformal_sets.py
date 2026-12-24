"""Conformal uncertainty for a bimodal target (operating temperature), evaluated on never-seen studies.

Re-uses the saved LOSO fold matrices: for every outer test study we only use the training studies'
inner out-of-fold predictions (P_grp: study-grouped folds; P_rnd: random folds) for calibration.

Compared methods (alpha = 0.10):
  INT-rnd / INT-grp   absolute-residual interval around the ensemble mean, calibrated on random / study OOF
  KDE-rnd / KDE-grp   ensemble-density HPD set: f(y|x) = mean_b N(y; yhat_b(x), h^2) over the K learners
                      with the lowest inner study-OOF RMSE; score = -f(y|x); the set {y: f(y|x) >= t} can be a
                      union of disjoint intervals (meso / thermo). K and h are chosen inside the training studies
                      only (inner split by study), minimising set size subject to inner coverage >= 1 - alpha.
  KDE-grp-w           as KDE-grp with each calibration study weighted equally (two-layer hierarchical conformal)
Outputs: coverage (pooled, per-study mean), mean set size (deg C), share of two-component sets, and
         regime-resolved sets (set entirely <=45 C or entirely >45 C).
Usage: python scripts/09_conformal_sets.py reg_temp_C_AGG_tf
"""
import sys, pickle
import numpy as np
import pandas as pd
from common import RES

RUN = sys.argv[1] if len(sys.argv) > 1 else "reg_temp_C_AGG_tf"
DIR = RES / RUN
ALPHA = 0.10
GRID = np.arange(0.0, 70.01, 0.25)
folds = {p.stem: pickle.load(open(p, "rb")) for p in sorted((DIR / "folds").glob("*.pkl"))}
pred = pd.read_csv(DIR / "loso_predictions.csv")


def density(P, h):
    """rows: samples, cols: learners -> density on GRID (n x G)."""
    z = (GRID[None, None, :] - P[:, :, None]) / h
    return np.exp(-0.5 * z ** 2).mean(1) / (h * np.sqrt(2 * np.pi))


def dens_at(P, y, h):
    z = (y[:, None] - P) / h
    return np.exp(-0.5 * z ** 2).mean(1) / (h * np.sqrt(2 * np.pi))


def wq(scores, w, level):
    o = np.argsort(scores)
    s, ww = np.append(scores[o], np.inf), np.append(w[o], w.mean())
    return s[np.searchsorted(np.cumsum(ww) / ww.sum(), level)]


def kde_sets(Pc, yc, wc, Pt, h):
    sc = -dens_at(Pc, yc, h)
    t = wq(sc, wc, 1 - ALPHA)
    return density(Pt, h) >= -t           # boolean n_test x G


def set_stats(S, y):
    step = GRID[1] - GRID[0]
    size = S.sum(1) * step
    cov = S[np.arange(len(y)), np.clip(np.round((y - GRID[0]) / step).astype(int), 0, len(GRID) - 1)]
    ncomp = (np.diff(S.astype(int), axis=1) == 1).sum(1) + S[:, 0]
    lo_only = ~S[:, GRID > 45].any(1) & S.any(1)
    hi_only = ~S[:, GRID <= 45].any(1) & S.any(1)
    return cov, size, ncomp, lo_only | hi_only


def choose_K_h(F, order, ks=(3, 5, 8, 12, 25), hs=(1.0, 2.0, 3.0, 4.0, 6.0)):
    """Inner selection using the training studies only: half of training studies calibrate, half evaluate."""
    ga, ya, P = F["ga"], F["ya"], F["P_grp"]
    us = np.unique(ga)
    rng = np.random.default_rng(0)
    best, best_size = (5, 3.0), np.inf
    for rep in range(3):
        a = set(rng.choice(us, len(us) // 2, replace=False))
        ca = np.array([g in a for g in ga])
        for K in ks:
            cols = order[:K]
            for h in hs:
                S = kde_sets(P[ca][:, cols], ya[ca], np.ones(ca.sum()), P[~ca][:, cols], h)
                cov, size, _, _ = set_stats(S, ya[~ca])
                key = (K, h)
                if rep == 0:
                    choose_K_h.acc[key] = []
                choose_K_h.acc[key].append((cov.mean(), size.mean()))
    for key, vals in choose_K_h.acc.items():
        c, s = np.mean(vals, 0)
        if c >= 1 - ALPHA - 0.02 and s < best_size:
            best, best_size = key, s
    return best


choose_K_h.acc = {}
rows, per = [], []
for s, F in folds.items():
    y = pred.loc[pred["study"] == s, "y"].values
    ga = F["ga"]
    w_eq = np.ones(len(ga))
    w_st = 1.0 / pd.Series(ga).map(pd.Series(ga).value_counts()).values
    order = np.argsort(np.sqrt(((F["P_grp"] - F["ya"][:, None]) ** 2).mean(0)))
    choose_K_h.acc = {}
    K, h = choose_K_h(F, order)
    cols = order[:K]
    out = {}
    for tag, P in [("rnd", F["P_rnd"]), ("grp", F["P_grp"])]:
        mu_c, mu_t = P.mean(1), F["P_te"].mean(1)
        q = wq(np.abs(F["ya"] - mu_c), w_eq, 1 - ALPHA)
        S = (GRID[None, :] >= (mu_t - q)[:, None]) & (GRID[None, :] <= (mu_t + q)[:, None])
        out[f"INT-{tag}"] = S
        out[f"KDE-{tag}"] = kde_sets(P[:, cols], F["ya"], w_eq, F["P_te"][:, cols], h)
    out["KDE-grp-w"] = kde_sets(F["P_grp"][:, cols], F["ya"], w_st, F["P_te"][:, cols], h)
    for name, S in out.items():
        cov, size, ncomp, resolved = set_stats(S, y)
        for i in range(len(y)):
            per.append(dict(study=s, method=name, y=y[i], covered=cov[i], size=size[i], ncomp=ncomp[i],
                            regime_resolved=resolved[i], K=K, h=h))
per = pd.DataFrame(per)
per.to_csv(DIR / "conformal_sets_per_sample.csv", index=False)
summ = per.groupby("method").agg(coverage=("covered", "mean"), mean_size_C=("size", "mean"),
                                 median_size_C=("size", "median"), two_component=("ncomp", lambda x: np.mean(x >= 2)),
                                 regime_resolved=("regime_resolved", "mean"))
st = per.groupby(["method", "study"])["covered"].mean().groupby("method")
summ["study_mean_coverage"] = st.mean()
summ["frac_studies_below_80"] = st.apply(lambda x: np.mean(x < 0.8))
# coverage excluding the out-of-support psychrophilic samples (< 20 C)
summ["coverage_excl_psychro"] = per[per["y"] >= 20].groupby("method")["covered"].mean()
summ["size_excl_psychro"] = per[per["y"] >= 20].groupby("method")["size"].mean()
summ.to_csv(DIR / "conformal_sets_summary.csv")
pd.set_option("display.width", 250)
print(summ.round(3).to_string())
print(per.groupby("study")[["K", "h"]].first().value_counts().head(10))
