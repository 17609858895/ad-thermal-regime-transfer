"""20-learner benchmark, study-aware stacking and study-level conformal intervals (regression targets).

Outer loop  : leave-one-study-out (LOSO) -> every prediction is for a study never seen in training.
Inner loop  : out-of-fold (OOF) predictions of the 20 base learners on the training studies, generated
              either by random K-fold (conventional stacking) or by study-grouped K-fold (proposed).
Meta-learner: non-negative least squares, weights normalised to a convex combination (super learner).
Conformal   : split-free CV+ style calibration on inner OOF residuals of the stacked model.
              rnd   - residuals from random-fold OOF (sample exchangeability)
              grp   - residuals from study-fold OOF (study exchangeability)
              grp_w - as grp, each calibration study weighted equally (hierarchical / two-layer conformal)
              *_n   - normalised by ensemble disagreement sigma(x) (std of base-learner predictions)
Usage: python scripts/03_stack_conformal_reg.py temp_C ALL
"""
import os, sys, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import clone
from common import load, concat, regressors, RES
from tf_learners import extra_learners

TARGET = sys.argv[1] if len(sys.argv) > 1 else "temp_C"
FSET = sys.argv[2] if len(sys.argv) > 2 else "ALL"
ALPHA = 0.10
VIEWSETS = {"ALL": ["ARC", "FUN", "DIV", "FAM"], "ARC": ["ARC"], "ARCFUN": ["ARC", "FUN", "DIV"],
            "ALLMAG": ["ARC", "FUN", "DIV", "FAM", "MAG"],
            "THERMO": ["ARC", "ARCRAW", "FUN", "DIV", "FAM", "MAG"],
            "AGG": ["ARC", "ARCRAW", "FUN", "DIV", "FAM"]}
USE_TF = len(sys.argv) > 3 and sys.argv[3] == "tf"

meta, views = load()
X_all = concat(views, VIEWSETS[FSET])
ok = meta[TARGET].notna().values
X = X_all.values[ok].astype(float)
y = meta.loc[ok, TARGET].values.astype(float)
g = meta.loc[ok, "study"].values
samples = meta.loc[ok, "sample"].values
COLS = list(X_all.columns)


def make_zoo(seed=0):
    z = regressors(seed)
    if USE_TF:
        z.update(extra_learners(COLS))
    return z


NAMES = list(make_zoo().keys())
OUT = RES / f"reg_{TARGET}_{FSET}{'_tf' if USE_TF else ''}"
OUT.mkdir(parents=True, exist_ok=True)
print(TARGET, FSET, X.shape, "studies", len(np.unique(g)), flush=True)


def fit_pred(m, Xa, ya, Xb):
    m = clone(m)
    m.fit(Xa, ya)
    return np.asarray(m.predict(Xb)).ravel()


def oof(Xa, ya, splits, zoo):
    P = np.zeros((len(ya), len(zoo)))
    for tr, va in splits:
        for j, m in enumerate(zoo.values()):
            P[va, j] = fit_pred(m, Xa[tr], ya[tr], Xa[va])
    return P


def nnls_w(P, ya):
    w, _ = nnls(P, ya)
    if w.sum() == 0:
        w = np.ones(P.shape[1])
    return w / w.sum()


def wquantile(scores, weights, level):
    """Conformal quantile with weights; adds the test point's +inf mass (weight = mean weight)."""
    o = np.argsort(scores)
    s, w = scores[o], weights[o]
    w = np.append(w, w.mean())
    s = np.append(s, np.inf)
    cw = np.cumsum(w) / w.sum()
    return s[np.searchsorted(cw, level)]


def one_fold(test_study):
    te = g == test_study
    tr = ~te
    Xa, ya, ga, Xb = X[tr], y[tr], g[tr], X[te]
    zoo = make_zoo(seed=0)
    ngr = min(5, len(np.unique(ga)))
    sp_grp = list(GroupKFold(ngr).split(Xa, ya, ga))
    sp_rnd = list(KFold(5, shuffle=True, random_state=0).split(Xa))
    P_grp = oof(Xa, ya, sp_grp, zoo)
    P_rnd = oof(Xa, ya, sp_rnd, zoo)
    P_te, P_trfit = [], []
    for m in zoo.values():
        mm = clone(m).fit(Xa, ya)
        P_te.append(np.asarray(mm.predict(Xb)).ravel())
        P_trfit.append(np.asarray(mm.predict(Xa)).ravel())
    P_te, P_trfit = np.column_stack(P_te), np.column_stack(P_trfit)
    w_grp, w_rnd = nnls_w(P_grp, ya), nnls_w(P_rnd, ya)
    rm_grp = np.sqrt(((P_grp - ya[:, None]) ** 2).mean(0))
    rm_rnd = np.sqrt(((P_rnd - ya[:, None]) ** 2).mean(0))
    out = pd.DataFrame({"sample": samples[te], "study": test_study, "y": y[te]})
    for j, n in enumerate(NAMES):
        out[f"base_{n}"] = P_te[:, j]
    out["avg_all"] = P_te.mean(1)
    out["sel_rnd"] = P_te[:, rm_rnd.argmin()]
    out["sel_grp"] = P_te[:, rm_grp.argmin()]
    out["stack_rnd"] = P_te @ w_rnd
    out["stack_grp"] = P_te @ w_grp
    out["sel_rnd_name"] = NAMES[rm_rnd.argmin()]
    out["sel_grp_name"] = NAMES[rm_grp.argmin()]
    # ---- conformal calibration on inner OOF residuals of each stacked model
    sig_te = P_te.std(1) + 1e-6
    for tag, P, w in [("rnd", P_rnd, w_rnd), ("grp", P_grp, w_grp)]:
        yhat = P @ w
        r = np.abs(ya - yhat)
        sig = P.std(1) + 1e-6
        mu = out[f"stack_{tag}"].values
        ws_eq = np.ones_like(r)
        ws_st = 1.0 / pd.Series(ga).map(pd.Series(ga).value_counts()).values
        variants = {tag: (r, ws_eq, False), tag + "_n": (r / sig, ws_eq, True)}
        if tag == "grp":
            variants["grp_w"] = (r, ws_st, False)
            variants["grp_wn"] = (r / sig, ws_st, True)
        for vname, (sc, ww, norm) in variants.items():
            q = wquantile(sc, ww, 1 - ALPHA)
            half = q * sig_te if norm else np.full(te.sum(), q)
            out[f"lo_{vname}"] = mu - half
            out[f"hi_{vname}"] = mu + half
    wt = pd.DataFrame({"study": test_study, "learner": NAMES, "w_grp": w_grp, "w_rnd": w_rnd,
                       "inner_rmse_grp": rm_grp, "inner_rmse_rnd": rm_rnd})
    import pickle
    (OUT / "folds").mkdir(exist_ok=True)
    with open(OUT / "folds" / f"{test_study}.pkl", "wb") as fh:
        pickle.dump(dict(P_grp=P_grp, P_rnd=P_rnd, P_te=P_te, P_trfit=P_trfit, ya=ya, ga=ga, te_idx=np.where(te)[0],
                         names=NAMES), fh)
    return out, wt


t0 = time.time()
studies = np.unique(g)
res = Parallel(n_jobs=int(os.environ.get("NJOBS", 12)), verbose=10)(delayed(one_fold)(s) for s in studies)
pred = pd.concat([r[0] for r in res], ignore_index=True)
wts = pd.concat([r[1] for r in res], ignore_index=True)
pred.to_csv(OUT / "loso_predictions.csv", index=False)
wts.to_csv(OUT / "stack_weights_by_fold.csv", index=False)

# ---------------------------------------------------------------- summaries
rows = []
cols = [c for c in pred.columns if c.startswith("base_")] + ["avg_all", "sel_rnd", "sel_grp", "stack_rnd", "stack_grp"]
for c in cols:
    p = pred[c].values
    per = pred.assign(e=(pred["y"] - p) ** 2).groupby("study")["e"].mean() ** 0.5
    rows.append(dict(model=c.replace("base_", ""), R2=r2_score(pred["y"], p), RMSE=mean_squared_error(pred["y"], p) ** 0.5,
                     MAE=mean_absolute_error(pred["y"], p), study_RMSE_median=per.median()))
perf = pd.DataFrame(rows).sort_values("RMSE")
perf.to_csv(OUT / "loso_performance.csv", index=False)

crow = []
for v in ["rnd", "rnd_n", "grp", "grp_n", "grp_w", "grp_wn"]:
    cov = (pred["y"] >= pred[f"lo_{v}"]) & (pred["y"] <= pred[f"hi_{v}"])
    wid = pred[f"hi_{v}"] - pred[f"lo_{v}"]
    st = pred.assign(c=cov).groupby("study")["c"].mean()
    crow.append(dict(method=v, coverage=cov.mean(), study_mean_coverage=st.mean(),
                     frac_studies_below_80=(st < 0.8).mean(), width_mean=wid.mean(), width_median=wid.median()))
cp = pd.DataFrame(crow)
cp.to_csv(OUT / "conformal_coverage.csv", index=False)
pd.set_option("display.width", 200)
print(perf.round(3).to_string(index=False))
print(cp.round(3).to_string(index=False))
print(wts.groupby("learner")[["w_grp", "w_rnd"]].mean().round(3).sort_values("w_grp", ascending=False).to_string())
print("time %.1f min" % ((time.time() - t0) / 60))
