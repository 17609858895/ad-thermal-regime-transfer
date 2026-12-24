"""Double/debiased machine learning (DML): adjusted effect of thermophilic vs mesophilic operation on
methanogenic pathways and bacterial functional guilds.

Estimators (Chernozhukov et al. 2018), implemented directly for transparency:
  PLR  partially linear model, Robinson residual-on-residual: theta = sum(v*u) / sum(v^2)
  IRM  interactive model / AIPW score for a binary treatment (doubly robust ATE)
Cross-fitting  : folds formed by whole studies (study-grouped), repeated 5x with different study-to-fold maps;
                 median aggregation across repetitions
Inference      : study-cluster-robust variance of the orthogonal score; plus study-cluster bootstrap
Refutation     : placebo (permuted T), random common cause, drop the largest study (Ma_2021)
Sensitivity    : Cinelli & Hazlett (2020) robustness value of the final-stage regression (PLR)
Treatment  T   : thermophilic (>45 C) = 1, mesophilic (20-45 C) = 0
Adjustment W   : reactor configuration, scale, feedstock class (+unknown), world region, log sequencing depth
Claim level    : adjusted associations under no-unmeasured-confounding and overlap; not proof of mechanism.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from statsmodels.stats.multitest import multipletests
from common import load, RES

OUT = RES / "dml_temperature"
OUT.mkdir(parents=True, exist_ok=True)
meta, views = load()
sel = meta["temp_regime"].isin(["Mesophilic", "Thermophilic"]).values
m = meta[sel].reset_index(drop=True)
T = (m["temp_regime"] == "Thermophilic").astype(int).values
groups = m["study"].values
region = m["country"].map(lambda c: "Asia" if c in ["China", "Japan"] else ("Americas" if c in ["Brazil", "Canada"] else "Europe"))
Wdf = pd.get_dummies(pd.DataFrame({"reactor": m["reactor"], "scale": m["scale"], "feed": m["feed6"].fillna("Unknown"),
                                   "region": region}), drop_first=True).astype(float)
Wdf["log_reads"] = np.log10(m["reads_R1"].values)
W = Wdf.values

arc, fun, div = views["ARC"][sel], views["FUN"][sel], views["DIV"][sel]
gen = np.expm1(views["ARCRAW"][sel]).clip(lower=0)
gen.columns = [c[4:] for c in gen.columns]
H2_GENERA = ["Methanoculleus", "Methanothermobacter", "Methanobacterium", "Methanobrevibacter", "Methanospirillum",
             "Methanolinea", "Methanoregula", "Methanofollis", "Methanocorpusculum"]
h2_frac = gen[H2_GENERA].sum(1) / gen.sum(1).replace(0, np.nan)
Y = pd.DataFrame({
    "Obligate hydrogenotroph fraction (genus)": np.arcsin(np.sqrt(h2_frac.fillna(h2_frac.median()).clip(0, 1))).values,
    "Hydrogenotrophic module share": arc["H2_share"].values,
    "Methanothrix (CLR)": arc["clr_Methanothrix"].values,
    "Methanosarcina (CLR)": arc["clr_Methanosarcina"].values,
    "Methanoculleus (CLR)": arc["clr_Methanoculleus"].values,
    "Methanothermobacter (CLR)": arc["clr_Methanothermobacter"].values,
    "Methanobacterium (CLR)": arc["clr_Methanobacterium"].values,
    "Methanobrevibacter (CLR)": arc["clr_Methanobrevibacter"].values,
    "Acetoclastic module M00357": arc["log_M00357"].values,
    "Hydrogenotrophic module M00567": arc["log_M00567"].values,
    "Wood-Ljungdahl M00377": fun["fun_WLP"].values,
    "beta-Oxidation M00087": fun["fun_bOx"].values,
    "Dissimilatory sulfate red. M00596": fun["fun_DSR"].values,
    "DNRA M00530": fun["fun_DNRA"].values,
    "Assimilatory sulfate red. M00176": fun["fun_ASR"].values,
    "Shannon diversity": div["Shannon"].values,
})
Y = (Y - Y.mean()) / Y.std()   # effects in SD units


def group_folds(grp, k, rng):
    us = np.unique(grp)
    fid = dict(zip(us, rng.permutation(np.arange(len(us)) % k)))
    f = np.array([fid[g] for g in grp])
    return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]


def cluster_se(psi, grp, n):
    s = pd.Series(psi).groupby(grp).sum().values
    return np.sqrt((s ** 2).sum()) / n


def dml(y, t, w, grp, reps=5, k=5, seed=0, trees=150):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {"PLR": [], "IRM": []}
    for r in range(reps):
        my, e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for tr, te in group_folds(grp, k, rng):
            rf = lambda: RandomForestRegressor(trees, min_samples_leaf=3, max_features=0.5, random_state=seed + r, n_jobs=1)
            my[te] = rf().fit(w[tr], y[tr]).predict(w[te])
            if t[tr].min() == t[tr].max():
                e[te] = t[tr].mean()
            else:
                e[te] = RandomForestClassifier(trees, min_samples_leaf=3, random_state=seed + r, n_jobs=1) \
                    .fit(w[tr], t[tr]).predict_proba(w[te])[:, 1]
            for arm, store in [(1, m1), (0, m0)]:
                idx = tr[t[tr] == arm]
                store[te] = rf().fit(w[idx], y[idx]).predict(w[te]) if len(idx) > 5 else y[idx].mean()
        e = np.clip(e, 0.02, 0.98)
        u, v = y - my, t - e
        th = (v * u).sum() / (v * v).sum()
        psi = (u - th * v) * v / np.mean(v * v)
        out["PLR"].append((th, cluster_se(psi, grp, n), u, v))
        sc = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
        ate = sc.mean()
        out["IRM"].append((ate, cluster_se(sc - ate, grp, n), None, None))
    res = {}
    for kname, lst in out.items():
        th = np.array([a[0] for a in lst]); se = np.array([a[1] for a in lst])
        med = np.median(th)
        se_med = np.median(np.sqrt(se ** 2 + (th - med) ** 2))
        res[kname] = (med, se_med)
    u, v = out["PLR"][0][2], out["PLR"][0][3]
    return res, u, v


def robustness_value(tstat, dof, q=1.0, alpha=0.05):
    """Cinelli & Hazlett (2020): minimal partial R2 of an unobserved confounder with both T and Y
    that would bring the estimate's CI to include zero (alpha-level version)."""
    fq = q * abs(tstat) / np.sqrt(dof)
    tcrit = stats.t.ppf(1 - alpha / 2, dof - 1)
    fcrit = tcrit / np.sqrt(dof - 1)
    f = max(fq - fcrit, 0)
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)


def one_outcome(name):
    y = Y[name].values
    res, u, v = dml(y, T, W, groups)
    th, se = res["PLR"]; ate_irm, se_irm = res["IRM"]
    z = th / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    ng = len(np.unique(groups))
    rv = robustness_value(z, ng - 1)
    naive = y[T == 1].mean() - y[T == 0].mean()
    rng = np.random.default_rng(1)
    us = np.unique(groups)
    boot = []
    for b in range(40):
        pick = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in pick])
        gb = np.concatenate([[f"{s}_{kk}"] * (groups == s).sum() for kk, s in enumerate(pick)])
        if T[idx].min() == T[idx].max():
            continue
        rb, _, _ = dml(y[idx], T[idx], W[idx], gb, reps=1, seed=b, trees=100)
        boot.append(rb["PLR"][0])
    rng2 = np.random.default_rng(7)
    pl = np.array([dml(y, np.random.default_rng(1000 + k).permutation(T), W, groups, reps=1, trees=100)[0]["PLR"][0]
                   for k in range(30)])
    rcc = dml(y, T, np.column_stack([W, rng2.normal(size=len(y))]), groups, reps=1, trees=100)[0]["PLR"][0]
    # within-study fixed-effects contrast in studies that contain both regimes
    mixed = pd.Series(T).groupby(groups).agg(lambda v: v.min() != v.max())
    mixed = mixed[mixed].index
    mm = np.isin(groups, mixed)
    yd = y[mm] - pd.Series(y[mm]).groupby(groups[mm]).transform("mean").values
    td = T[mm] - pd.Series(T[mm]).groupby(groups[mm]).transform("mean").values
    th_fe = (td * yd).sum() / (td * td).sum()
    se_fe = cluster_se((yd - th_fe * td) * td / np.mean(td * td), groups[mm], mm.sum())
    keep = groups != "Ma_2021"
    sub = dml(y[keep], T[keep], W[keep], groups[keep], reps=1, trees=100)[0]["PLR"][0]
    return dict(outcome=name, ATE_PLR=th, SE_cluster=se, CI_lo=th - 1.96 * se, CI_hi=th + 1.96 * se, p=p,
                ATE_IRM=ate_irm, SE_IRM=se_irm, boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5),
                n_boot=len(boot), naive_diff=naive, robustness_value=rv,
                placebo_mean=pl.mean(), placebo_sd=pl.std(), placebo_p=(np.sum(np.abs(pl) >= abs(th)) + 1) / (len(pl) + 1),
                random_cc_ATE=rcc, drop_Ma2021_ATE=sub, within_study_FE=th_fe, within_study_FE_se=se_fe,
                n_mixed_studies=len(mixed), n_mixed_samples=int(mm.sum()))


if __name__ == "__main__":
    # overlap diagnostics (cross-fitted propensity)
    e_cf = np.zeros(len(T))
    for tr, te in group_folds(groups, 5, np.random.default_rng(0)):
        e_cf[te] = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(W[tr], T[tr]).predict_proba(W[te])[:, 1]
    pd.DataFrame({"sample": m["sample"], "study": groups, "T": T, "propensity_crossfit": e_cf}).to_csv(OUT / "propensity.csv", index=False)
    print("overlap: share of samples with e in [0.05,0.95] = %.2f" % np.mean((e_cf > .05) & (e_cf < .95)))
    rows = Parallel(n_jobs=8, verbose=10)(delayed(one_outcome)(c) for c in Y.columns)
    res = pd.DataFrame(rows)
    res["q_BH"] = multipletests(res["p"], method="fdr_bh")[1]
    res["n"] = len(T); res["n_thermo"] = int(T.sum()); res["n_studies"] = len(np.unique(groups))
    res.to_csv(OUT / "dml_ate.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
