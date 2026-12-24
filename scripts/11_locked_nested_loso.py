"""Locked protocol v1 (protocol/PROTOCOL_v1.md): nested leave-one-study-out evaluation of the microbial thermometer.

Inside every outer fold, using the training studies only:
  1. choose the LightGBM point-model regularisation by inner study-grouped RMSE;
  2. build six prediction-set variants (INT, INT-H, MIX2, MIX2-H, MIX3, MIX3-H) calibrated on inner study-grouped
     out-of-fold scores, plus two sample-calibrated references (INT-rnd, MIX2-rnd);
  3. choose the set variant (SEL) by inner cross-validation of the conformal step (smallest size subject to coverage).
The held-out study is used once, for prediction.
Usage: python scripts/11_locked_nested_loso.py [AGG|THERMO]     (env NJOBS, default 4)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, roc_auc_score
from common import load, concat, RES

FSET = sys.argv[1] if len(sys.argv) > 1 else "AGG"
VIEWSETS = {"AGG": ["ARC", "ARCRAW", "FUN", "DIV", "FAM"], "THERMO": ["ARC", "ARCRAW", "FUN", "DIV", "FAM", "MAG"]}
ALPHA, ALPHAS, COV_TOL = 0.10, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], 0.02
T_HI, T_LO = 45.0, 25.0
STEP = 0.25
GRID = np.arange(0.0, 70.0 + STEP / 2, STEP)
SEED = 20261209
MENU = ["INT", "INT-H", "MIX2", "MIX2-H", "MIX3", "MIX3-H"]
REFS = ["INT-rnd", "MIX2-rnd"]
# Amendment v1.1 (protocol/AMENDMENT_v1.1.md): outer/inner grouping units; defaults reproduce protocol v1 exactly.
OUTER = os.environ.get("OUTER", "study")
INNER = os.environ.get("INNER", "study")
CONTINENT = {"Denmark": "Europe", "Germany": "Europe", "Italy": "Europe", "Poland": "Europe", "Sweden": "Europe",
             "Spain": "Europe", "Luxembourg": "Europe", "China": "Asia", "Japan": "Asia", "Canada": "Americas",
             "Brazil": "Americas"}
OUT = RES / (f"locked_v1_{FSET}" if (OUTER, INNER) == ("study", "study") else f"locked_v1_{FSET}_out-{OUTER}_in-{INNER}")
OUT.mkdir(parents=True, exist_ok=True)

meta, views = load()
if FSET == "ARC16S":   # amendment v1.2: 12 archaeal genera only (16S-compatible), no KEGG-module features
    X_all = concat(views, ["ARC", "ARCRAW"])
    X_all = X_all[[c for c in X_all.columns if c.startswith(("clr_", "raw_"))]]
else:
    X_all = concat(views, VIEWSETS[FSET])
ok = meta["temp_C"].notna().values
X = X_all.values[ok].astype(float)
y = meta.loc[ok, "temp_C"].values.astype(float)
g = meta.loc[ok, "study"].values
samples = meta.loc[ok, "sample"].values
UNITS = {"study": g, "country": meta.loc[ok, "country"].values,
         "continent": meta.loc[ok, "country"].map(CONTINENT).values}
g_out, g_in = UNITS[OUTER], UNITS[INNER]

BASE = dict(learning_rate=0.03, subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1, random_state=0)
POINT_GRID = {
    "C0_default": dict(n_estimators=400, num_leaves=15, min_child_samples=8, colsample_bytree=0.7),
    "C1_reg": dict(n_estimators=400, num_leaves=7, min_child_samples=20, reg_lambda=5.0, colsample_bytree=0.5),
    "C2_strong": dict(n_estimators=600, num_leaves=4, min_child_samples=30, reg_lambda=10.0, colsample_bytree=0.5),
    "C3_extra": dict(n_estimators=400, num_leaves=15, min_child_samples=15, reg_lambda=2.0, colsample_bytree=0.5,
                     extra_trees=True),
}


def point(name):
    return lgb.LGBMRegressor(**BASE, **POINT_GRID[name])


def gate():
    return lgb.LGBMClassifier(n_estimators=300, num_leaves=15, min_child_samples=8, colsample_bytree=0.7, **BASE)


def expert():
    return lgb.LGBMRegressor(n_estimators=300, num_leaves=7, min_child_samples=5, colsample_bytree=0.7, **BASE)


def scaler():
    return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=15, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.5, n_jobs=1, verbose=-1, random_state=0)


def regime(v, k):
    v = np.asarray(v)
    if k == 2:
        return (v > T_HI).astype(int)
    return np.where(v > T_HI, 2, np.where(v > T_LO, 1, 0))


# ---------------------------------------------------------------- mixture components
def fit_mix(Xa, ya, Xb, k, hi_expert=None):
    """Gate probabilities P (n_b x k) and regime-expert means M (n_b x k). hi_expert: reuse thermophilic predictions."""
    z = regime(ya, k)
    present = [r for r in range(k) if (z == r).sum() >= 5]
    P = np.zeros((len(Xb), k))
    M = np.full((len(Xb), k), 20.0)
    if len(present) == 1:
        P[:, present[0]] = 1.0
    else:
        m = np.isin(z, present)
        clf = gate().fit(Xa[m], z[m])
        pr = clf.predict_proba(Xb)
        for j, r in enumerate(clf.classes_):
            P[:, int(r)] = pr[:, j]
    for r in range(k):
        m = z == r
        if r == k - 1 and hi_expert is not None:
            M[:, r] = hi_expert
        elif m.sum() >= 15:
            M[:, r] = expert().fit(Xa[m], ya[m]).predict(Xb)
        elif m.sum() > 0:
            M[:, r] = ya[m].mean()
    return P, M


def hi_pred(Xa, ya, Xb):
    m = ya > T_HI
    return expert().fit(Xa[m], ya[m]).predict(Xb) if m.sum() >= 15 else np.full(len(Xb), ya[m].mean())


def oof(Xa, ya, folds, fn):
    out = None
    for tr, va in folds:
        r = fn(Xa[tr], ya[tr], Xa[va])
        if out is None:
            out = [np.zeros((len(ya),) + np.shape(a)[1:]) for a in (r if isinstance(r, tuple) else (r,))]
        for o, a in zip(out, r if isinstance(r, tuple) else (r,)):
            o[va] = a
    return out if len(out) > 1 else out[0]


def homo_sigma(ya, M, k):
    z = regime(ya, k)
    S = np.zeros(k)
    for r in range(k):
        m = z == r
        S[r] = np.sqrt(np.mean((ya[m] - M[m, r]) ** 2)) if m.sum() >= 5 else (np.std(ya[m]) if m.sum() > 1 else 3.0)
    return np.clip(S, 0.5, 20.0)


def scale_fit(Xa, e, folds, Xb, mask=None):
    """Cross-fitted residual scale: s_hat for the calibration samples (out-of-fold) and for Xb (full fit).
    mask: samples whose residual e defines the scale model (e.g. one regime). Returns (s_cal, s_test, c)."""
    mask = np.ones(len(e), bool) if mask is None else mask
    t = np.log(np.abs(e) + 0.25)
    s_cal = np.zeros(len(e))
    for tr, va in folds:
        trm = np.intersect1d(tr, np.where(mask)[0])
        s_cal[va] = np.exp(scaler().fit(Xa[trm], t[trm]).predict(Xa[va])) if len(trm) >= 20 else np.exp(t[trm].mean())
    s_te = np.exp(scaler().fit(Xa[mask], t[mask]).predict(Xb))
    c = np.sqrt(np.mean((e[mask] / s_cal[mask]) ** 2))
    return c * s_cal, c * s_te


def phi(v, m, s):
    return np.exp(-0.5 * ((v - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def dens_at(v, P, M, S):
    return (P * phi(v[:, None], M, S)).sum(1)


def dens_grid(P, M, S):
    return (P[:, None, :] * phi(GRID[None, :, None], M[:, None, :], S[:, None, :])).sum(2)


def qhat(sc, a):
    s = np.sort(sc)
    k = int(np.ceil((len(s) + 1) * (1 - a))) - 1
    return s[min(k, len(s) - 1)]


def int_set(center, scale, t):
    return (GRID[None, :] >= (center - t * scale)[:, None]) & (GRID[None, :] <= (center + t * scale)[:, None])


def n_segments(S):
    return (np.diff(S.astype(int), axis=1) == 1).sum(1) + S[:, 0]


# ---------------------------------------------------------------- one outer fold
def one_fold(s):
    t0 = time.time()
    te = g_out == s
    Xa, ya, ga, Xb, yb = X[~te], y[~te], g_in[~te], X[te], y[te]
    folds = list(GroupKFold(min(5, len(np.unique(ga)))).split(Xa, ya, ga))
    folds_r = list(KFold(5, shuffle=True, random_state=SEED).split(Xa))
    fold_id = np.zeros(len(ya), int)
    for j, (_, va) in enumerate(folds):
        fold_id[va] = j

    # 1. point model: grid, inner study-CV, train R2, outer prediction
    rec, oof_pt, te_pt = {}, {}, {}
    for c in POINT_GRID:
        oo = oof(Xa, ya, folds, lambda A, b, B: point(c).fit(A, b).predict(B))
        mdl = point(c).fit(Xa, ya)
        oof_pt[c], te_pt[c] = oo, mdl.predict(Xb)
        rec[c] = dict(inner_rmse=np.sqrt(np.mean((ya - oo) ** 2)), inner_r2=r2_score(ya, oo),
                      train_r2=r2_score(ya, mdl.predict(Xa)))
    c_sel = min(rec, key=lambda c: rec[c]["inner_rmse"])
    mu_cal, mu_te = oof_pt[c_sel], te_pt[c_sel]
    mu_cal_r = oof(Xa, ya, folds_r, lambda A, b, B: point(c_sel).fit(A, b).predict(B))

    # 2. mixture components (thermophilic expert shared by MIX2 and MIX3)
    hi_cal = oof(Xa, ya, folds, hi_pred)
    hi_te = hi_pred(Xa, ya, Xb)
    comp = {}
    for k in (2, 3):
        P_c = np.zeros((len(ya), k))
        M_c = np.zeros((len(ya), k))
        for j, (tr, va) in enumerate(folds):
            P_c[va], M_c[va] = fit_mix(Xa[tr], ya[tr], Xa[va], k, hi_expert=hi_cal[va])
        P_t, M_t = fit_mix(Xa, ya, Xb, k, hi_expert=hi_te)
        comp[k] = (P_c, M_c, P_t, M_t)
    P_r = np.zeros((len(ya), 2))
    M_r = np.zeros((len(ya), 2))
    for tr, va in folds_r:
        P_r[va], M_r[va] = fit_mix(Xa[tr], ya[tr], Xa[va], 2)

    # 3. variants: calibration scores, calibration grid-sets (for inner CV), test objects
    V = {}   # name -> dict(sc=cal scores, cal_grid=dens grid or None, test=callable(t)->bool set)
    e = ya - mu_cal
    V["INT"] = dict(sc=np.abs(e), cal=("int", mu_cal, np.ones(len(ya))), te=("int", mu_te, np.ones(len(yb))))
    s_cal, s_te = scale_fit(Xa, e, folds, Xb)
    V["INT-H"] = dict(sc=np.abs(e) / s_cal, cal=("int", mu_cal, s_cal), te=("int", mu_te, s_te))
    V["INT-rnd"] = dict(sc=np.abs(ya - mu_cal_r), cal=None, te=("int", mu_te, np.ones(len(yb))))
    for k in (2, 3):
        P_c, M_c, P_t, M_t = comp[k]
        S0 = homo_sigma(ya, M_c, k)
        Sc, St = np.tile(S0, (len(ya), 1)), np.tile(S0, (len(yb), 1))
        V[f"MIX{k}"] = dict(sc=-dens_at(ya, P_c, M_c, Sc), cal=("mix", dens_grid(P_c, M_c, Sc)),
                            te=("mix", dens_grid(P_t, M_t, St)))
        z = regime(ya, k)
        Sc_h, St_h = Sc.copy(), St.copy()
        for r in range(k):
            if (z == r).sum() >= 20:
                Sc_h[:, r], St_h[:, r] = scale_fit(Xa, ya - M_c[:, r], folds, Xb, mask=(z == r))
        Sc_h, St_h = np.clip(Sc_h, 0.5, 20.0), np.clip(St_h, 0.5, 20.0)
        V[f"MIX{k}-H"] = dict(sc=-dens_at(ya, P_c, M_c, Sc_h), cal=("mix", dens_grid(P_c, M_c, Sc_h)),
                              te=("mix", dens_grid(P_t, M_t, St_h)))
        if k == 2:
            S0r = homo_sigma(ya, M_r, 2)
            V["MIX2-rnd"] = dict(sc=-dens_at(ya, P_r, M_r, np.tile(S0r, (len(ya), 1))), cal=None,
                                 te=("mix", dens_grid(*comp[2][2:], np.tile(S0r, (len(yb), 1)))))

    def make_set(obj, t):
        if obj[0] == "int":
            return int_set(obj[1], obj[2], t)
        return obj[1] >= -t

    # 4. inner CV of the conformal step -> selection per alpha
    inner = []
    for v in MENU:
        for a in ALPHAS:
            cov, size = [], []
            for j in range(len(folds)):
                m = fold_id == j
                t = qhat(V[v]["sc"][~m], a)
                cov.append(V[v]["sc"][m] <= t)
                obj = V[v]["cal"]
                sub = ("int", obj[1][m], obj[2][m]) if obj[0] == "int" else ("mix", obj[1][m])
                size.append(make_set(sub, t).sum(1) * STEP)
            inner.append(dict(variant=v, alpha=a, inner_cov=np.concatenate(cov).mean(),
                              inner_size=np.concatenate(size).mean()))
    inner = pd.DataFrame(inner)
    sel = {}
    for a in ALPHAS:
        d = inner[inner.alpha == a]
        okd = d[d.inner_cov >= 1 - a - COV_TOL]
        sel[a] = (okd.loc[okd.inner_size.idxmin(), "variant"] if len(okd)
                  else d.loc[d.inner_cov.idxmax(), "variant"])

    # 5. outer sets for every variant and alpha
    gi = np.clip(np.round(yb / STEP).astype(int), 0, len(GRID) - 1)
    rows = []
    for v in MENU + REFS:
        for a in ALPHAS:
            Sset = make_set(V[v]["te"], qhat(V[v]["sc"], a))
            rows.append(dict(study=g[te], unit=s, variant=v, alpha=a, sample=samples[te], y=yb, covered=Sset[np.arange(len(yb)), gi],
                             size=Sset.sum(1) * STEP, nseg=n_segments(Sset),
                             set_str=["; ".join(f"{GRID[i]:.1f}-{GRID[j]:.1f}" for i, j in
                                               zip(np.where(np.diff(np.r_[0, r_.astype(int)]) == 1)[0],
                                                   np.where(np.diff(np.r_[r_.astype(int), 0]) == -1)[0]))
                                      for r_ in Sset] if a == ALPHA else [""] * len(yb)))
    for a in ALPHAS:
        base = [r for r in rows if r["variant"] == sel[a] and r["alpha"] == a][0]
        rows.append(dict(base, variant="SEL"))

    P2, M2 = comp[2][2], comp[2][3]
    P3, M3 = comp[3][2], comp[3][3]
    pred = pd.DataFrame({"sample": samples[te], "study": g[te], "unit": s, "y": yb, "point_sel": mu_te, "config_sel": c_sel,
                         **{f"point_{c}": te_pt[c] for c in POINT_GRID},
                         "p_thermo_2": P2[:, 1], "mu_lo_2": M2[:, 0], "mu_hi": M2[:, 1],
                         "p_low_3": P3[:, 0], "p_meso_3": P3[:, 1], "p_thermo_3": P3[:, 2],
                         "mu_low_3": M3[:, 0], "mu_meso_3": M3[:, 1]})
    fold = dict(unit=s, n_test=len(yb), config_sel=c_sel, **{f"sel_a{a:.2f}": sel[a] for a in ALPHAS},
                **{f"{c}_{m}": rec[c][m] for c in rec for m in rec[c]}, seconds=time.time() - t0)
    print(f"[{s}] n={len(yb)} cfg={c_sel} sel@0.10={sel[ALPHA]} {time.time() - t0:.0f}s", flush=True)
    return pred, rows, fold, inner.assign(unit=s)


if __name__ == "__main__":
    t_start = time.time()
    if os.environ.get("SMOKE"):
        p_, r_, f_, i_ = one_fold(os.environ["SMOKE"])
        print(pd.DataFrame(r_[:0] or [{k: v for k, v in r.items() if k in ("variant", "alpha")} | {"cov": np.mean(r["covered"]), "size": np.mean(r["size"])} for r in r_ if r["alpha"] == ALPHA]).to_string())
        print(f_)
        sys.exit()
    outs = Parallel(n_jobs=int(os.environ.get("NJOBS", 4)), verbose=0)(delayed(one_fold)(s) for s in np.unique(g_out))
    pred = pd.concat([o[0] for o in outs], ignore_index=True)
    folds = pd.DataFrame([o[2] for o in outs])
    inner = pd.concat([o[3] for o in outs], ignore_index=True)
    long = pd.concat([pd.DataFrame(r) for o in outs for r in o[1]], ignore_index=True)

    # point-model metrics and train-test gap
    prow = []
    for c in list(POINT_GRID) + ["sel"]:
        col = f"point_{c}"
        yy, pp = pred["y"].values, pred[col].values
        d = dict(config=c, outer_R2=r2_score(yy, pp), outer_RMSE=np.sqrt(np.mean((yy - pp) ** 2)),
                 outer_MAE=np.mean(np.abs(yy - pp)))
        if c != "sel":
            d.update(train_R2=folds[f"{c}_train_r2"].mean(), inner_study_R2=folds[f"{c}_inner_r2"].mean())
            d["gap_train_minus_outer"] = d["train_R2"] - d["outer_R2"]
        rng = np.random.default_rng(0)
        us = pred["study"].unique()
        bs = []
        for _ in range(1000):
            pick = rng.choice(us, len(us))
            idx = np.concatenate([np.where(pred["study"].values == u)[0] for u in pick])
            bs.append(r2_score(yy[idx], pp[idx]))
        d["R2_CI_lo"], d["R2_CI_hi"] = np.percentile(bs, [2.5, 97.5])
        prow.append(d)
    pd.DataFrame(prow).to_csv(OUT / "point_model_gap.csv", index=False)

    z2 = (pred["y"] > T_HI).astype(int)
    z3 = regime(pred["y"].values, 3)
    P3 = pred[["p_low_3", "p_meso_3", "p_thermo_3"]].values
    reg = dict(AUC_gate2=roc_auc_score(z2, pred["p_thermo_2"]), acc_gate2=np.mean((pred["p_thermo_2"] >= .5) == z2),
               acc_gate3=np.mean(P3.argmax(1) == z3),
               recall_low3=np.mean(P3.argmax(1)[z3 == 0] == 0) if (z3 == 0).any() else np.nan)
    pd.Series(reg).to_csv(OUT / "regime_gate_metrics.csv")

    # conformal summaries
    summ, curve = [], []
    for (v, a), d in long.groupby(["variant", "alpha"]):
        st = d.groupby("study")["covered"].mean()
        lo = d["y"] <= T_LO
        rowd = dict(variant=v, alpha=a, coverage=d["covered"].mean(), study_mean_coverage=st.mean(),
                    frac_studies_below_80=(st < 0.8).mean(), mean_size_C=d["size"].mean(),
                    median_size_C=d["size"].median(), two_segment=(d["nseg"] >= 2).mean(),
                    coverage_y_le25=d.loc[lo, "covered"].mean(), coverage_y_gt25=d.loc[~lo, "covered"].mean(),
                    size_y_gt25=d.loc[~lo, "size"].mean())
        curve.append(rowd)
    curve = pd.DataFrame(curve)
    curve.to_csv(OUT / "coverage_size_curve.csv", index=False)
    curve[curve.alpha == ALPHA].to_csv(OUT / "conformal_summary_alpha010.csv", index=False)
    long[long.alpha == ALPHA].drop(columns=["alpha"]).to_csv(OUT / "per_sample_sets_alpha010.csv", index=False)
    pred.to_csv(OUT / "loso_predictions.csv", index=False)
    folds.to_csv(OUT / "fold_choices.csv", index=False)
    inner.to_csv(OUT / "inner_selection.csv", index=False)
    selfreq = pd.concat([folds[f"sel_a{a:.2f}"].value_counts().rename(f"alpha_{a:.2f}") for a in ALPHAS], axis=1)
    selfreq.to_csv(OUT / "selection_frequency.csv")

    pd.set_option("display.width", 250)
    print(pd.DataFrame(prow).round(3).to_string(index=False))
    print(pd.Series(reg).round(3).to_string())
    print(curve[curve.alpha == ALPHA].round(3).to_string(index=False))
    print(folds["config_sel"].value_counts().to_string())
    print(selfreq.to_string())
    print(f"total {(time.time() - t_start) / 60:.1f} min")
