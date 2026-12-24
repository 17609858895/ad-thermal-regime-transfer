"""Exploratory E1 (protocol/EXPLORATORY_E1_MiDAS_recalibration.md, not pre-registered): k-shot recalibration on MiDAS 5.

The Centurion-trained ARC16S model of scripts/14_external_midas.py is reused unchanged. Only a location shift (R1) or a
linear map (R2) of the predictive centre/density, the conformal threshold, and the regime cut are estimated from k labelled
MiDAS digesters. Usage: python -E -P scripts/15_external_recalibration_exploratory.py <dir with extracted MiDAS files>
"""
import sys
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ext", HERE / "14_external_midas.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)                     # also loads the locked module as E.L
L = E.L

import numpy as np
import pandas as pd

OUT = E.OUT / "exploratory_recalibration"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA, KS, NDRAW = L.ALPHA, [10, 20, 40], 200
GI = lambda y: np.clip(np.round(y / L.STEP).astype(int), 0, len(L.GRID) - 1)


def n_hi(k, prev, design):
    return max(1, int(round(k * prev))) if design == "proportional" else min(5, max(2, int(round(k / 4))))


def draw(rng, z, k, design):
    h = n_hi(k, z.mean(), design)
    return np.r_[rng.choice(np.where(z == 1)[0], h, replace=False), rng.choice(np.where(z == 0)[0], k - h, replace=False)]


def map_params(y, c, method):
    """(a, slope) of the recalibration map centre -> a + slope*centre, fitted on calibration digesters."""
    if method == "R0":
        return 0.0, 1.0
    if method == "R1":
        return np.mean(y - c), 1.0
    X = np.c_[np.ones(len(c)), c]
    a, s = np.linalg.lstsq(X, y, rcond=None)[0]
    s = float(np.clip(s, 0.25, 4.0))
    return float(np.mean(y - s * c)) if s in (0.25, 4.0) else float(a), s


def loo_params(y, c, method):
    idx = np.arange(len(y))
    return [map_params(y[idx != i], c[idx != i], method) for i in idx]


def scores(variant, y, c, P, M, S, params):
    """Conformal scores of calibration digesters, each under its own (leave-one-out) map."""
    out = np.zeros(len(y))
    for i, (a, s) in enumerate(params):
        if variant == "INT":
            out[i] = abs(y[i] - (a + s * c[i]))
        else:
            out[i] = -L.dens_at(np.array([y[i]]), P[i:i + 1], a + s * M[i:i + 1], s * S[i:i + 1])[0]
    return out


def sets(variant, c, P, M, S, a, s, t):
    if variant == "INT":
        return L.int_set(a + s * c, np.ones(len(c)), t)
    return L.dens_grid(P, a + s * M, s * S) >= -t


def run_region(region, fit, D, meta):
    rng = np.random.default_rng(L.SEED)
    df = meta.reindex(D.index)
    lab = df.Temperature_range.isin(["Mesophilic", "Thermophilic"]).values
    num = lab & df.Temperature.notna().values
    y = df.Temperature.values[num].astype(float)
    z = (y > L.T_HI).astype(int)
    P, M, S = fit["P"][num], fit["M"][num], fit["S"][num]
    centre = {"INT": fit["mu"][num], "MIX2-H": (P * M).sum(1)}
    gi = GI(y)
    rows = []
    for design in ["proportional", "enriched"]:
        for k in KS:
            for d in range(NDRAW):
                cal = draw(rng, z, k, design)
                te = np.setdiff1d(np.arange(len(y)), cal)
                for v in ["INT", "MIX2-H"]:
                    c = centre[v]
                    for meth in ["R0", "R1", "R2"]:
                        sc = scores(v, y[cal], c[cal], P[cal], M[cal], S[cal], loo_params(y[cal], c[cal], meth))
                        t = L.qhat(sc, ALPHA)
                        a, s = map_params(y[cal], c[cal], meth)
                        St = sets(v, c[te], P[te], M[te], S[te], a, s, t)
                        cov = St[np.arange(len(te)), gi[te]]
                        err = np.abs(y[te] - (a + s * c[te]))
                        rows.append(dict(region=region, design=design, k=k, draw=d, variant=v, method=meth,
                                         coverage=cov.mean(), coverage_meso=cov[z[te] == 0].mean(),
                                         coverage_thermo=cov[z[te] == 1].mean(), size=St.sum(1).mean() * L.STEP,
                                         size_thermo=St[z[te] == 1].sum(1).mean() * L.STEP,
                                         MAE=err.mean(), MAE_thermo=err[z[te] == 1].mean(), slope=s, shift=a))
    long = pd.DataFrame(rows)

    # regime cut from k labelled digesters (pool: all regime-labelled digesters)
    zl = (df.Temperature_range.values[lab] == "Thermophilic").astype(int)
    pl = fit["p_thermo"][lab]
    cut_rows = []
    for design in ["proportional", "enriched"]:
        for k in KS:
            for d in range(NDRAW):
                cal = draw(rng, zl, k, design)
                te = np.setdiff1d(np.arange(len(zl)), cal)
                u = np.unique(np.r_[0.0, pl[cal], 1.0])
                cand = (u[:-1] + u[1:]) / 2
                bacc = [0.5 * (np.mean(pl[cal][zl[cal] == 1] >= q) + np.mean(pl[cal][zl[cal] == 0] < q)) for q in cand]
                best = cand[np.flatnonzero(np.isclose(bacc, max(bacc)))]
                q = float(np.median(best))
                for name, qq in [("fixed 0.5", 0.5), ("k-shot cut", q)]:
                    cut_rows.append(dict(region=region, design=design, k=k, draw=d, rule=name, cut=qq,
                                         sens=np.mean(pl[te][zl[te] == 1] >= qq),
                                         spec=np.mean(pl[te][zl[te] == 0] < qq)))
    return long, pd.DataFrame(cut_rows)


if __name__ == "__main__":
    meta = E.metadata()
    feats = {r: E.midas_features(r)[0] for r in E.REGIONS}
    allX = pd.concat([feats[r] for r in E.REGIONS], keys=list(E.REGIONS))
    fit = E.fit_full(allX.values)
    saved = pd.read_csv(E.OUT / "external_digester_predictions.csv", index_col=0)
    longs, cuts = [], []
    for r in E.REGIONS:
        m = allX.index.get_level_values(0) == r
        sub = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(allX) else v) for k, v in fit.items()}
        chk = saved[saved.region == r].reindex(feats[r].index)
        assert np.allclose(chk.p_thermo.values, sub["p_thermo"]) and np.allclose(chk.point.values, sub["mu"]), r
        lo, cu = run_region(r, sub, feats[r], meta)
        longs.append(lo), cuts.append(cu)
        print(f"{r} done", flush=True)
    long, cut = pd.concat(longs), pd.concat(cuts)
    long.to_csv(OUT / "recalibration_draws.csv", index=False)
    cut.to_csv(OUT / "regime_cut_draws.csv", index=False)
    keys = ["region", "design", "k", "variant", "method"]
    summ = long.groupby(keys).agg(coverage=("coverage", "mean"), cov_p05=("coverage", lambda x: np.percentile(x, 5)),
                                  coverage_meso=("coverage_meso", "mean"), coverage_thermo=("coverage_thermo", "mean"),
                                  size=("size", "mean"), size_thermo=("size_thermo", "mean"), MAE=("MAE", "mean"),
                                  MAE_thermo=("MAE_thermo", "mean"), slope=("slope", "median"),
                                  shift=("shift", "median")).reset_index()
    summ.to_csv(OUT / "recalibration_summary.csv", index=False)
    csum = cut.groupby(["region", "design", "k", "rule"]).agg(cut=("cut", "median"), sens=("sens", "mean"),
                                                             spec=("spec", "mean")).reset_index()
    csum.to_csv(OUT / "regime_cut_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))
    print(csum.round(3).to_string(index=False))
