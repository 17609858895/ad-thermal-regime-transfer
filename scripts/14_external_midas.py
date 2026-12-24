"""Amendment v1.2 (protocol/AMENDMENT_v1.2_external_MiDAS.md): external cross-platform test on MiDAS 5 full-scale digesters.

The ARC16S thermometer (12 archaeal genera) is trained once on all temperature-labelled Centurion samples with the locked
components of scripts/11_locked_nested_loso.py (imported unchanged), then applied to MiDAS 5 16S amplicon data.
No refitting on MiDAS labels; only the conformal threshold is re-estimated in the k-shot recalibration endpoint.
Usage: python -E -P scripts/14_external_midas.py <dir with extracted MiDAS files>
"""
import sys
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "ARC16S"] + sys.argv[1:]          # the locked module reads FSET from argv[1]
spec = importlib.util.spec_from_file_location("locked", HERE / "11_locked_nested_loso.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)                                  # defines data (ARC16S) and all locked components

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, roc_auc_score

EXT = Path(sys.argv[2])
OUT = L.RES / "external_MiDAS5"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = L.ALPHA
KS, NDRAW, NBOOT, MIN_READS = [10, 20, 40], 200, 2000, 1000
GENERA = [c[4:] for c in L.X_all.columns if c.startswith("clr_")]
COLS = list(L.X_all.columns)
SYN = {"Methanosaeta": "Methanothrix"}
REGIONS = {"V35": ("V35_reverse_250bp_ASVtab.txt", "V35_ASV_vs_MiDAS_5.2.sintax", "V35_metadata.txt"),
           "V4": ("V4_ASVtab.txt", "V4_ASV_vs_MiDAS_5.2.sintax", "V4c_metadata.txt")}


# ---------------------------------------------------------------- 1. fixed model on all Centurion samples
def fit_full(Xb):
    """Steps 1-3 of the locked one_fold with the whole labelled Centurion set as training data (INT and MIX2-H only)."""
    Xa, ya, ga = L.X, L.y, L.g
    folds = list(GroupKFold(5).split(Xa, ya, ga))
    rec, oof_pt, te_pt = {}, {}, {}
    for c in L.POINT_GRID:
        oo = L.oof(Xa, ya, folds, lambda A, b, B: L.point(c).fit(A, b).predict(B))
        oof_pt[c], te_pt[c] = oo, L.point(c).fit(Xa, ya).predict(Xb)
        rec[c] = np.sqrt(np.mean((ya - oo) ** 2))
    c_sel = min(rec, key=rec.get)
    mu_cal, mu_te = oof_pt[c_sel], te_pt[c_sel]
    hi_cal = L.oof(Xa, ya, folds, L.hi_pred)
    hi_te = L.hi_pred(Xa, ya, Xb)
    P_c, M_c = np.zeros((len(ya), 2)), np.zeros((len(ya), 2))
    for tr, va in folds:
        P_c[va], M_c[va] = L.fit_mix(Xa[tr], ya[tr], Xa[va], 2, hi_expert=hi_cal[va])
    P_t, M_t = L.fit_mix(Xa, ya, Xb, 2, hi_expert=hi_te)
    S0 = L.homo_sigma(ya, M_c, 2)
    Sc, St = np.tile(S0, (len(ya), 1)), np.tile(S0, (len(Xb), 1))
    z = L.regime(ya, 2)
    for r in range(2):
        if (z == r).sum() >= 20:
            Sc[:, r], St[:, r] = L.scale_fit(Xa, ya - M_c[:, r], folds, Xb, mask=(z == r))
    Sc, St = np.clip(Sc, 0.5, 20.0), np.clip(St, 0.5, 20.0)
    cal = {"INT": np.abs(ya - mu_cal), "MIX2-H": -L.dens_at(ya, P_c, M_c, Sc)}
    return dict(c_sel=c_sel, inner_rmse=rec, mu=mu_te, P=P_t, M=M_t, S=St, cal=cal,
                p_thermo=P_t[:, 1], dens=L.dens_grid(P_t, M_t, St))


# ---------------------------------------------------------------- 2. MiDAS features at digester level
def midas_features(region):
    tab, tax, mfile = (EXT / f for f in REGIONS[region])
    t = pd.read_csv(tab, sep="\t", index_col=0)
    x = pd.read_csv(tax, sep="\t", header=None, index_col=0)
    gen = x[3].fillna("").str.extract(r"g:([^,]+)")[0].replace(SYN).reindex(t.index)
    G = t.groupby(gen.fillna("unassigned").values).sum().reindex(GENERA).fillna(0).T   # samples x 12 genera (reads)
    reads = G.sum(1)
    mq2sid = pd.read_csv(mfile, sep="\t", header=None, index_col=0)[1]
    G.index = G.index.map(mq2sid)
    reads.index = G.index
    keep = reads >= MIN_READS
    pct = (G[keep].div(reads[keep], axis=0) * 100).round(2)          # Centurion % are stored at 2 decimals
    F = pd.concat([_clr(pct).add_prefix("clr_"), np.log1p(pct).add_prefix("raw_")], axis=1)[COLS]
    F["AD"] = F.index.str.rsplit("-", n=1).str[0]
    D = F.groupby("AD")[COLS].mean()                                 # replicates averaged after the transform
    nrep = F.groupby("AD").size()
    return D, nrep, pd.DataFrame({"reads_12genera": reads, "kept": keep})


def _clr(P, pseudo=0.01):
    Lg = np.log(P.clip(lower=0) + pseudo)
    return Lg.sub(Lg.mean(axis=1), axis=0)


def metadata():
    m = pd.read_csv(EXT / "DataS1_AD_metadata_231220.txt", sep="\t", encoding="latin1")
    m["AD"] = m["SampleID"].str.rsplit("-", n=1).str[0]
    return m.groupby("AD").agg(Temperature_range=("Temperature_range", "first"), Temperature=("Temperature", "first"),
                               Continent=("Continent", "first"), Country=("Country", "first"))


# ---------------------------------------------------------------- 3. endpoints
def coverage_size(fit, idx, y, t, variant):
    gi = np.clip(np.round(y / L.STEP).astype(int), 0, len(L.GRID) - 1)
    if variant == "INT":
        S = L.int_set(fit["mu"][idx], np.ones(len(idx)), t)
    else:
        S = fit["dens"][idx] >= -t
    return S[np.arange(len(idx)), gi], S.sum(1) * L.STEP


def ext_scores(fit, idx, y, variant):
    if variant == "INT":
        return np.abs(y - fit["mu"][idx])
    return -L.dens_at(y, fit["P"][idx], fit["M"][idx], fit["S"][idx])


def auc_ci(z, p, rng):
    bs = []
    n = len(z)
    for _ in range(NBOOT):
        i = rng.integers(0, n, n)
        if 0 < z[i].sum() < n:
            bs.append(roc_auc_score(z[i], p[i]))
    return np.percentile(bs, [2.5, 97.5])


def evaluate(region, fit, D, meta):
    rng = np.random.default_rng(L.SEED)
    df = meta.reindex(D.index).assign(p_thermo=fit["p_thermo"], point=fit["mu"],
                                      mix_mean=(fit["P"] * fit["M"]).sum(1))
    lab = df[df.Temperature_range.isin(["Mesophilic", "Thermophilic"])].copy()
    z = (lab.Temperature_range == "Thermophilic").astype(int).values
    res = dict(region=region, n_digesters_scored=len(df), n_labelled=len(lab), n_thermo=int(z.sum()),
               model_config=fit["c_sel"])
    res["AUC"] = roc_auc_score(z, lab.p_thermo)
    res["AUC_CI_lo"], res["AUC_CI_hi"] = auc_ci(z, lab.p_thermo.values, rng)
    pred = (lab.p_thermo >= 0.5).astype(int).values
    res.update(acc=np.mean(pred == z), sens_thermo=np.mean(pred[z == 1] == 1), spec_meso=np.mean(pred[z == 0] == 0))
    num = lab[lab.Temperature.notna()]
    yy = num.Temperature.values
    res.update(n_numeric=len(num), MAE=np.mean(np.abs(yy - num.point)), bias=np.mean(num.point - yy),
               R2=r2_score(yy, num.point), MAE_meso=np.mean(np.abs(yy - num.point)[yy <= L.T_HI]),
               MAE_thermo=np.mean(np.abs(yy - num.point)[yy > L.T_HI]))
    pos = np.array([df.index.get_loc(a) for a in num.index])
    zt = (yy > L.T_HI).astype(int)
    rows_cal, rows_rc = [], []
    for v in ["INT", "MIX2-H"]:
        t0 = L.qhat(fit["cal"][v], ALPHA)
        cov, size = coverage_size(fit, pos, yy, t0, v)
        rows_cal.append(dict(region=region, variant=v, calibration="Centurion (study-grouped)", k=0, coverage=cov.mean(),
                             coverage_meso=cov[zt == 0].mean(), coverage_thermo=cov[zt == 1].mean(),
                             mean_size_C=size.mean()))
        sc = ext_scores(fit, pos, yy, v)
        for k in KS:
            n_hi = max(1, int(round(k * zt.mean())))
            covs, sizes, covm, covt = [], [], [], []
            for _ in range(NDRAW):
                c = np.r_[rng.choice(np.where(zt == 1)[0], n_hi, replace=False),
                          rng.choice(np.where(zt == 0)[0], k - n_hi, replace=False)]
                rest = np.setdiff1d(np.arange(len(yy)), c)
                t = L.qhat(sc[c], ALPHA)
                cv, sz = coverage_size(fit, pos[rest], yy[rest], t, v)
                covs.append(cv.mean()), sizes.append(sz.mean())
                covm.append(cv[zt[rest] == 0].mean()), covt.append(cv[zt[rest] == 1].mean())
            rows_rc.append(dict(region=region, variant=v, calibration=f"MiDAS k={k}", k=k, coverage=np.mean(covs),
                                coverage_p05=np.percentile(covs, 5), coverage_p95=np.percentile(covs, 95),
                                coverage_meso=np.mean(covm), coverage_thermo=np.mean(covt), mean_size_C=np.mean(sizes),
                                frac_draws_cov_ge_085=np.mean(np.array(covs) >= 0.85)))
    cont = []
    for c_, d in lab.groupby("Continent"):
        zc = (d.Temperature_range == "Thermophilic").astype(int).values
        dn = d[d.Temperature.notna()]
        cont.append(dict(region=region, continent=c_, n=len(d), n_thermo=int(zc.sum()),
                         AUC=roc_auc_score(zc, d.p_thermo) if 0 < zc.sum() < len(zc) else np.nan,
                         acc=np.mean((d.p_thermo >= 0.5).astype(int).values == zc),
                         MAE=np.mean(np.abs(dn.Temperature - dn.point)) if len(dn) else np.nan))
    return res, pd.DataFrame(rows_cal + rows_rc), pd.DataFrame(cont), df


if __name__ == "__main__":
    meta = metadata()
    feats, reads_log = {}, []
    for r in REGIONS:
        D, nrep, rl = midas_features(r)
        feats[r] = D
        reads_log.append(rl.assign(region=r))
        print(f"{r}: samples kept {rl.kept.sum()}/{len(rl)}, digesters {len(D)} (2 reps: {(nrep == 2).sum()})", flush=True)
    allX = pd.concat([feats[r] for r in REGIONS], keys=list(REGIONS))
    fit = fit_full(allX.values)          # one model; predictions for both regions in one call
    print("point config:", fit["c_sel"], {k: round(v, 2) for k, v in fit["inner_rmse"].items()}, flush=True)
    summ, sets, conts, preds = [], [], [], []
    for r in REGIONS:
        m = (allX.index.get_level_values(0) == r)
        sub = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(allX) else v) for k, v in fit.items()}
        res, st, ct, df = evaluate(r, sub, feats[r], meta)
        summ.append(res), sets.append(st), conts.append(ct), preds.append(df.assign(region=r))
    pd.set_option("display.width", 250)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "external_summary.csv", index=False)
    pd.concat(sets).to_csv(OUT / "external_sets_recalibration.csv", index=False)
    pd.concat(conts).to_csv(OUT / "external_per_continent.csv", index=False)
    pd.concat(preds).to_csv(OUT / "external_digester_predictions.csv")
    pd.concat(reads_log).to_csv(OUT / "external_read_filter.csv")
    print(S.round(3).T.to_string())
    print(pd.concat(sets).round(3).to_string(index=False))
    print(pd.concat(conts).round(3).to_string(index=False))
