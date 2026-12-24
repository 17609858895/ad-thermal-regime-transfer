"""Amendment v1.3 (protocol/AMENDMENT_v1.3_kshot_internal.md): k-shot shift recalibration on held-out countries.

Uses saved leave-one-country-out predictions (no refitting). For each held-out country with >= 3 studies, each study is the
test unit and k samples from the other studies of that country are the local labels.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "locked_v1_AGG_out-country_in-country"
OUT = ROOT / "results" / "kshot_internal_v1_3"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA, KS, NDRAW, SEED, STEP = 0.10, [5, 10, 20], 200, 20261209, 0.25
GRID = np.arange(0.0, 70.0 + STEP / 2, STEP)
COUNTRIES = ["China", "Denmark", "Germany"]


def qhat(sc, a):
    s = np.sort(sc)
    k = int(np.ceil((len(s) + 1) * (1 - a))) - 1
    return s[min(k, len(s) - 1)]


def interval(centre, t, y):
    S = (GRID[None, :] >= (centre - t)[:, None]) & (GRID[None, :] <= (centre + t)[:, None])
    gi = np.clip(np.round(y / STEP).astype(int), 0, len(GRID) - 1)
    return S[np.arange(len(y)), gi], S.sum(1) * STEP


def main():
    p = pd.read_csv(SRC / "loso_predictions.csv")
    ref = pd.read_csv(SRC / "per_sample_sets_alpha010.csv")
    ref = ref[ref.variant == "INT"].set_index("sample")
    rng = np.random.default_rng(SEED)
    rows = []
    for c in COUNTRIES:
        d = p[p.unit == c]
        for s in d.study.unique():
            te = d[d.study == s]
            pool = d[d.study != s]
            y_te, m_te = te.y.values, te.point_sel.values
            cov0, w0 = ref.loc[te["sample"], "covered"].values, ref.loc[te["sample"], "size"].values
            rows.append(dict(country=c, study=s, n_test=len(te), k=0, method="Centurion (country-calibrated)",
                             draw=-1, cov_sum=cov0.sum(), width_sum=w0.sum(), abserr_sum=np.abs(y_te - m_te).sum()))
            for k in KS:
                if len(pool) < k + 1:
                    continue
                for dr in range(NDRAW):
                    cal = pool.sample(k, random_state=rng.integers(1 << 31))
                    r = cal.y.values - cal.point_sel.values
                    for meth in ["R0", "R1"]:
                        if meth == "R0":
                            b, sc = 0.0, np.abs(r)
                        else:
                            b = r.mean()
                            loo = (r.sum() - r) / (k - 1)
                            sc = np.abs(r - loo)
                        t = qhat(sc, ALPHA)
                        cov, w = interval(m_te + b, t, y_te)
                        rows.append(dict(country=c, study=s, n_test=len(te), k=k, method=meth, draw=dr,
                                         cov_sum=cov.sum(), width_sum=w.sum(),
                                         abserr_sum=np.abs(y_te - (m_te + b)).sum()))
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "kshot_draw_study_rows.csv", index=False)

    def agg(g):
        # pooled over test samples within each draw index, then averaged over draws
        per = g.groupby("draw")[["cov_sum", "width_sum", "abserr_sum", "n_test"]].sum()
        cov = per.cov_sum / per.n_test
        return pd.Series(dict(coverage=cov.mean(), cov_p05=np.percentile(cov, 5), cov_p95=np.percentile(cov, 95),
                              width=(per.width_sum / per.n_test).mean(), MAE=(per.abserr_sum / per.n_test).mean(),
                              n_test=int(per.n_test.iloc[0])))

    # pooled: draws are aligned by index only within a study; pool across studies by matching draw index
    pooled = long.groupby(["k", "method"]).apply(agg).reset_index()
    per_country = long.groupby(["country", "k", "method"]).apply(agg).reset_index()
    pooled.to_csv(OUT / "kshot_pooled.csv", index=False)
    per_country.to_csv(OUT / "kshot_per_country.csv", index=False)
    pd.set_option("display.width", 200)
    print(pooled.round(3).to_string(index=False))
    print(per_country.round(3).to_string(index=False))
    r1 = pooled[(pooled.k == 10) & (pooled.method == "R1")].iloc[0]
    r0 = pooled[(pooled.k == 10) & (pooled.method == "R0")].iloc[0]
    print(f"ENDPOINT k=10: R1 coverage {r1.coverage:.3f} (>=0.85: {r1.coverage >= 0.85}); "
          f"R1 width {r1.width:.1f} vs R0 {r0.width:.1f} (smaller: {r1.width < r0.width})")


if __name__ == "__main__":
    main()
