"""Quick predictability scan: which process variables can be recovered from the microbiome,
and how much does random K-fold inflate performance relative to leave-study-out validation?"""
import os, sys, warnings
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "32")
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
from joblib import Parallel, delayed
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict, StratifiedGroupKFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, balanced_accuracy_score, f1_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data_processed"
OUT = ROOT / "results" / "00_quick_scan"
OUT.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(D / "meta.csv")
S = meta["sample"]
arc = pd.read_csv(D / "X_arc.csv", index_col=0).reindex(S)
fun = pd.read_csv(D / "X_fun.csv", index_col=0).reindex(S)
fam = pd.read_csv(D / "X_mag_family.csv", index_col=0).reindex(S)
mag = pd.read_csv(D / "X_mag.csv", index_col=0).reindex(S)
div = pd.read_csv(D / "X_div.csv", index_col=0).reindex(S)

lg = lambda X: np.log1p(X.clip(lower=0))
FS = {
    "ARC": lg(arc),
    "FUN": lg(fun),
    "DIV": div,
    "FAM": lg(fam),
    "ARC+FUN+DIV": pd.concat([lg(arc), lg(fun), div], axis=1),
    "ALL(+FAM)": pd.concat([lg(arc), lg(fun), div, lg(fam)], axis=1),
    "ALL(+MAG)": pd.concat([lg(arc), lg(fun), div, lg(fam), lg(mag)], axis=1),
}
meta["log_HRT"] = np.log10(meta["HRT_d"].where(meta["HRT_d"] > 0))
meta["feed6"] = meta["feed_class"].replace({"Digestate": np.nan})
TARGETS = {
    "temp_C": "reg", "log_HRT": "reg", "pH": "reg", "NH4_gL": "reg",
    "temp_regime": "clf", "reactor": "clf", "scale": "clf", "feed6": "clf",
}

def models(kind):
    if kind == "reg":
        return {
            "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
            "RF": RandomForestRegressor(300, min_samples_leaf=2, n_jobs=1, random_state=0),
            "ET": ExtraTreesRegressor(300, min_samples_leaf=2, n_jobs=1, random_state=0),
            "LGBM": lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0, n_jobs=1),
        }
    return {
        "Logit": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
        "RF": RandomForestClassifier(300, min_samples_leaf=1, n_jobs=1, random_state=0, class_weight="balanced"),
        "ET": ExtraTreesClassifier(300, n_jobs=1, random_state=0, class_weight="balanced"),
        "LGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0,
                                   class_weight="balanced", n_jobs=1),
    }

def run_one(tgt, kind, fs_name, cvname, mname):
    y = meta[tgt]
    ok = y.notna().values
    yv = y[ok].values
    g = meta.loc[ok, "study"].values
    ng = len(np.unique(g))
    Xv = FS[fs_name].values[ok]
    if cvname == "random":
        cv = KFold(5, shuffle=True, random_state=0) if kind == "reg" else StratifiedKFold(5, shuffle=True, random_state=0)
        splits = list(cv.split(Xv, yv))
    else:
        splits = list(GroupKFold(n_splits=min(10, ng)).split(Xv, yv, g))
    m = models(kind)[mname]
    p = cross_val_predict(m, Xv, yv, cv=splits, n_jobs=1)
    if kind == "reg":
        r = dict(R2=r2_score(yv, p), RMSE=mean_squared_error(yv, p) ** 0.5)
    else:
        r = dict(BAcc=balanced_accuracy_score(yv, p), F1=f1_score(yv, p, average="macro"))
    return dict(target=tgt, n=int(ok.sum()), n_study=ng, features=fs_name, cv=cvname, model=mname, **r)

if __name__ != "__main__":
    raise SystemExit
import time
if len(sys.argv) > 1 and sys.argv[1] == "time":
    for j in [("temp_C","reg","ALL(+FAM)","LSO",mm) for mm in ["Ridge","RF","ET","LGBM"]] + [("feed6","clf","ALL(+FAM)","LSO",mm) for mm in ["Logit","RF","ET","LGBM"]]:
        t0=time.time(); r=run_one(*j); print(j, round(time.time()-t0,1), "s", {k:round(v,3) for k,v in r.items() if k in ("R2","BAcc")}, flush=True)
    raise SystemExit
jobs = [(t, k, f, c, m) for t, k in TARGETS.items() for f in FS for c in ["random", "LSO"] for m in models(k)]
rows = Parallel(n_jobs=30, verbose=10)(delayed(run_one)(*j) for j in jobs)
res = pd.DataFrame(rows)
res.to_csv(OUT / "quick_scan.csv", index=False)
pd.set_option("display.width", 250)
for k in ["R2", "BAcc"]:
    s_ = res[res[k].notna()]
    print(s_.pivot_table(index=["target", "features"], columns=["cv", "model"], values=k).round(3).to_string())
