"""Post-hoc ablations re-using the saved LOSO fold matrices (no refitting).

Stacking ablations (all evaluated on the same never-seen test studies):
  full          20 ML + 4 transfer-function learners + RegimeMoE, study-OOF meta-weights   (proposed)
  -TF           drop WA / WA-Tol / WA-Arch / MAT
  -MoE          drop RegimeMoE
  -TF-MoE       20 ML learners only
  TF-only       transfer-function learners only
  random-OOF    proposed library, meta-weights from random-fold OOF (conventional stacking)
  avg / best    simple average of all learners; single learner selected by inner study-OOF RMSE
Also reports train-test gap per learner (in-sample fit on training studies vs LOSO error) and
study-cluster bootstrap 95% CI of LOSO RMSE / R2 for the main comparators.
Usage: python scripts/08_ablation_from_folds.py reg_temp_C_THERMO_tf
"""
import sys, pickle
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.metrics import r2_score
from common import RES

RUN = sys.argv[1] if len(sys.argv) > 1 else "reg_temp_C_THERMO_tf"
DIR = RES / RUN
folds = {p.stem: pickle.load(open(p, "rb")) for p in sorted((DIR / "folds").glob("*.pkl"))}
pred = pd.read_csv(DIR / "loso_predictions.csv")
NAMES = list(next(iter(folds.values()))["names"])
TF = {"WA", "WA-Tol", "WA-Arch", "MAT"}
MOE = {"RegimeMoE"}
y_by = pred.groupby("study")["y"].apply(np.array)


def nnls_w(P, y):
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.ones(P.shape[1]) / P.shape[1]


def variant(subset, oof_key="P_grp", mode="stack"):
    idx = [NAMES.index(n) for n in subset]
    out = {}
    for s, F in folds.items():
        P, Pt = F[oof_key][:, idx], F["P_te"][:, idx]
        if mode == "stack":
            out[s] = Pt @ nnls_w(P, F["ya"])
        elif mode == "avg":
            out[s] = Pt.mean(1)
        elif mode == "best":
            r = np.sqrt(((P - F["ya"][:, None]) ** 2).mean(0))
            out[s] = Pt[:, r.argmin()]
    return out


def collect(d):
    ys, ps, gs = [], [], []
    for s, p in d.items():
        te = folds[s]["te_idx"]
        sub = pred[pred["study"] == s]
        ys.append(sub["y"].values); ps.append(p); gs += [s] * len(p)
    return np.concatenate(ys), np.concatenate(ps), np.array(gs)


def metrics(y, p, g, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(g)
    rm, r2 = [], []
    for _ in range(B):
        pick = rng.choice(us, len(us))
        idx = np.concatenate([np.where(g == u)[0] for u in pick])
        rm.append(np.sqrt(np.mean((y[idx] - p[idx]) ** 2))); r2.append(r2_score(y[idx], p[idx]))
    return dict(R2=r2_score(y, p), R2_lo=np.percentile(r2, 2.5), R2_hi=np.percentile(r2, 97.5),
                RMSE=np.sqrt(np.mean((y - p) ** 2)), RMSE_lo=np.percentile(rm, 2.5), RMSE_hi=np.percentile(rm, 97.5),
                MAE=np.mean(np.abs(y - p)), regime_acc=np.mean((y > 45) == (p > 45)))


ML = [n for n in NAMES if n not in TF | MOE]
V = {
    "Proposed (study-OOF stack, all)": variant(NAMES),
    "Conventional (random-OOF stack, all)": variant(NAMES, "P_rnd"),
    "w/o transfer functions": variant([n for n in NAMES if n not in TF]),
    "w/o RegimeMoE": variant([n for n in NAMES if n not in MOE]),
    "ML learners only (study-OOF)": variant(ML),
    "ML learners only (random-OOF)": variant(ML, "P_rnd"),
    "Transfer functions only": variant(sorted(TF)),
    "Simple average (all)": variant(NAMES, mode="avg"),
    "Best single (inner study-CV)": variant(NAMES, mode="best"),
    "Best single (inner random-CV)": variant(NAMES, "P_rnd", mode="best"),
}
rows = []
for k, d in V.items():
    y, p, g = collect(d)
    rows.append(dict(variant=k, **metrics(y, p, g)))
abl = pd.DataFrame(rows)
abl.to_csv(DIR / "ablation_stacking.csv", index=False)

# per-learner LOSO metrics with bootstrap CI + train-test gap
lr = []
for j, n in enumerate(NAMES):
    y, p, g = collect({s: F["P_te"][:, j] for s, F in folds.items()})
    tr_r2 = np.mean([r2_score(F["ya"], F["P_trfit"][:, j]) for F in folds.values()])
    inner_grp = np.mean([r2_score(F["ya"], F["P_grp"][:, j]) for F in folds.values()])
    inner_rnd = np.mean([r2_score(F["ya"], F["P_rnd"][:, j]) for F in folds.values()])
    m = metrics(y, p, g, B=500)
    lr.append(dict(learner=n, family=("Transfer function" if n in TF else "Mixture" if n in MOE else "ML"),
                   train_R2=tr_r2, innerCV_random_R2=inner_rnd, innerCV_study_R2=inner_grp, **m,
                   gap_train_minus_LOSO=tr_r2 - m["R2"]))
learn = pd.DataFrame(lr).sort_values("RMSE")
learn.to_csv(DIR / "learner_metrics_with_gap.csv", index=False)

# meta-weight comparison (mean over folds)
W = pd.DataFrame({"learner": NAMES,
                  "w_study_OOF": np.mean([nnls_w(F["P_grp"], F["ya"]) for F in folds.values()], 0),
                  "w_random_OOF": np.mean([nnls_w(F["P_rnd"], F["ya"]) for F in folds.values()], 0)})
W.to_csv(DIR / "meta_weights_mean.csv", index=False)
pd.set_option("display.width", 250)
print(abl.round(3).to_string(index=False))
print(learn.round(3).to_string(index=False))
print(W.round(3).sort_values("w_study_OOF", ascending=False).to_string(index=False))
