"""20-learner benchmark, study-aware stacking and study-level conformal prediction sets (categorical targets).

Same design as 03_stack_conformal_reg.py. Meta-learner: convex weights over base-learner probability
vectors minimising inner OOF log-loss (softmax-parametrised simplex). Conformal score: 1 - p(true class)
(LAC); rnd / grp / grp_w calibrations as in the regression script.
Usage: python scripts/04_stack_conformal_clf.py reactor ALL
"""
import os, sys, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, accuracy_score, roc_auc_score
from sklearn.base import clone
from common import load, concat, classifiers, RES

TARGET = sys.argv[1] if len(sys.argv) > 1 else "reactor"
FSET = sys.argv[2] if len(sys.argv) > 2 else "ALL"
ALPHA = 0.10
VIEWSETS = {"ALL": ["ARC", "FUN", "DIV", "FAM"], "ARC": ["ARC"], "ARCFUN": ["ARC", "FUN", "DIV"],
            "ALLMAG": ["ARC", "FUN", "DIV", "FAM", "MAG"],
            "THERMO": ["ARC", "ARCRAW", "FUN", "DIV", "FAM", "MAG"],
            "AGG": ["ARC", "ARCRAW", "FUN", "DIV", "FAM"]}
OUT = RES / f"clf_{TARGET}_{FSET}"
OUT.mkdir(parents=True, exist_ok=True)

meta, views = load()
X_all = concat(views, VIEWSETS[FSET])
ok = meta[TARGET].notna().values
X = X_all.values[ok].astype(float)
labels = np.array(sorted(meta.loc[ok, TARGET].unique()))
y = np.searchsorted(labels, meta.loc[ok, TARGET].values)
K = len(labels)
g = meta.loc[ok, "study"].values
samples = meta.loc[ok, "sample"].values
NAMES = list(classifiers().keys())
print(TARGET, FSET, X.shape, "classes", dict(zip(labels, np.bincount(y))), "studies", len(np.unique(g)), flush=True)


def fit_proba(m, Xa, ya, Xb):
    m = clone(m)
    m.fit(Xa, ya)
    P = np.zeros((len(Xb), K))
    P[:, m.classes_] = m.predict_proba(Xb)
    return P


def oof(Xa, ya, splits, zoo):
    P = np.zeros((len(ya), len(zoo), K))
    for tr, va in splits:
        for j, m in enumerate(zoo.values()):
            P[va, j] = fit_proba(m, Xa[tr], ya[tr], Xa[va])
    return P


def simplex_w(P, ya):
    B = P.shape[1]

    def f(z):
        w = np.exp(z - z.max()); w /= w.sum()
        p = np.einsum("nbk,b->nk", P, w)
        return -np.mean(np.log(np.clip(p[np.arange(len(ya)), ya], 1e-6, 1)))
    r = minimize(f, np.zeros(B), method="L-BFGS-B")
    w = np.exp(r.x - r.x.max())
    return w / w.sum()


def wquantile(scores, weights, level):
    o = np.argsort(scores)
    s, w = np.append(scores[o], np.inf), np.append(weights[o], weights.mean())
    cw = np.cumsum(w) / w.sum()
    return s[np.searchsorted(cw, level)]


def one_fold(test_study):
    te = g == test_study
    tr = ~te
    Xa, ya, ga, Xb = X[tr], y[tr], g[tr], X[te]
    zoo = classifiers(seed=0)
    ngr = min(5, len(np.unique(ga)))
    sp_grp = list(GroupKFold(ngr).split(Xa, ya, ga))
    sp_rnd = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, ya))
    P_grp = oof(Xa, ya, sp_grp, zoo)
    P_rnd = oof(Xa, ya, sp_rnd, zoo)
    P_te = np.stack([fit_proba(m, Xa, ya, Xb) for m in zoo.values()], axis=1)
    w_grp, w_rnd = simplex_w(P_grp, ya), simplex_w(P_rnd, ya)
    ll = lambda P: np.array([-np.mean(np.log(np.clip(P[np.arange(len(ya)), j, ya], 1e-6, 1))) for j in range(P.shape[1])])
    ll_grp, ll_rnd = ll(P_grp), ll(P_rnd)
    res = {"base_" + n: P_te[:, j] for j, n in enumerate(NAMES)}
    res["avg_all"] = P_te.mean(1)
    res["sel_rnd"] = P_te[:, ll_rnd.argmin()]
    res["sel_grp"] = P_te[:, ll_grp.argmin()]
    res["stack_rnd"] = np.einsum("nbk,b->nk", P_te, w_rnd)
    res["stack_grp"] = np.einsum("nbk,b->nk", P_te, w_grp)
    sets = {}
    for tag, P, w in [("rnd", P_rnd, w_rnd), ("grp", P_grp, w_grp)]:
        p_in = np.einsum("nbk,b->nk", P, w)
        sc = 1 - p_in[np.arange(len(ya)), ya]
        ws_eq = np.ones_like(sc)
        ws_st = 1.0 / pd.Series(ga).map(pd.Series(ga).value_counts()).values
        cands = {tag: ws_eq}
        if tag == "grp":
            cands["grp_w"] = ws_st
        for v, ww in cands.items():
            q = wquantile(sc, ww, 1 - ALPHA)
            sets[v] = (1 - res[f"stack_{tag}"]) <= q
    return dict(idx=np.where(te)[0], res=res, sets=sets,
                w=pd.DataFrame({"study": test_study, "learner": NAMES, "w_grp": w_grp, "w_rnd": w_rnd,
                                "inner_ll_grp": ll_grp, "inner_ll_rnd": ll_rnd}))


t0 = time.time()
studies = np.unique(g)
outs = Parallel(n_jobs=int(os.environ.get("NJOBS", 12)), verbose=10)(delayed(one_fold)(s) for s in studies)
idx = np.concatenate([o["idx"] for o in outs])
order = np.argsort(idx)
keys = list(outs[0]["res"].keys())
PR = {k: np.concatenate([o["res"][k] for o in outs])[order] for k in keys}
SETS = {k: np.concatenate([o["sets"][k] for o in outs])[order] for k in outs[0]["sets"]}
wts = pd.concat([o["w"] for o in outs], ignore_index=True)
wts.to_csv(OUT / "stack_weights_by_fold.csv", index=False)

rows = []
for k, P in PR.items():
    pred = P.argmax(1)
    try:
        auc = roc_auc_score(y, P, multi_class="ovr", average="macro") if K > 2 else roc_auc_score(y, P[:, 1])
    except ValueError:
        auc = np.nan
    rows.append(dict(model=k.replace("base_", ""), BAcc=balanced_accuracy_score(y, pred), Acc=accuracy_score(y, pred),
                     F1_macro=f1_score(y, pred, average="macro"), AUC=auc,
                     LogLoss=log_loss(y, np.clip(P, 1e-6, 1), labels=range(K))))
perf = pd.DataFrame(rows).sort_values("LogLoss")
perf.to_csv(OUT / "loso_performance.csv", index=False)

df = pd.DataFrame({"sample": samples, "study": g, "y": labels[y]})
for k in ["stack_grp", "stack_rnd", "avg_all"]:
    for c in range(K):
        df[f"{k}_p_{labels[c]}"] = PR[k][:, c]
    df[f"{k}_pred"] = labels[PR[k].argmax(1)]
crow = []
for v, S in SETS.items():
    cov = S[np.arange(len(y)), y]
    st = pd.Series(cov).groupby(g).mean()
    crow.append(dict(method=v, coverage=cov.mean(), study_mean_coverage=st.mean(), frac_studies_below_80=(st < .8).mean(),
                     mean_set_size=S.sum(1).mean(), singleton_rate=(S.sum(1) == 1).mean(),
                     singleton_acc=cov[S.sum(1) == 1].mean()))
    df[f"set_{v}"] = ["|".join(labels[r]) for r in S]
df.to_csv(OUT / "loso_predictions.csv", index=False)
cp = pd.DataFrame(crow)
cp.to_csv(OUT / "conformal_coverage.csv", index=False)
pd.set_option("display.width", 200)
print(perf.round(3).to_string(index=False))
print(cp.round(3).to_string(index=False))
print(wts.groupby("learner")[["w_grp", "w_rnd"]].mean().round(3).sort_values("w_grp", ascending=False).head(10).to_string())
print("time %.1f min" % ((time.time() - t0) / 60))
