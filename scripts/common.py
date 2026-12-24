"""Shared data loading, feature views and learner zoo for the AD-microbiome metadata-recovery study."""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "32")
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data_processed"
RES = ROOT / "results"


def clr(X, pseudo=0.01):
    L = np.log(X.clip(lower=0) + pseudo)
    return L.sub(L.mean(axis=1), axis=0)


def load():
    meta = pd.read_csv(D / "meta.csv")
    S = meta["sample"]
    arc = pd.read_csv(D / "X_arc.csv", index_col=0).reindex(S)
    fun = pd.read_csv(D / "X_fun.csv", index_col=0).reindex(S)
    fam = pd.read_csv(D / "X_mag_family.csv", index_col=0).reindex(S)
    mag = pd.read_csv(D / "X_mag.csv", index_col=0).reindex(S)
    div = pd.read_csv(D / "X_div.csv", index_col=0).reindex(S)
    meta["log_HRT"] = np.log10(meta["HRT_d"].where(meta["HRT_d"] > 0))
    meta["feed6"] = meta["feed_class"].replace({"Digestate": np.nan})
    meta["thermo_bin"] = meta["temp_regime"].map({"Mesophilic": "Mesophilic", "Thermophilic": "Thermophilic"})
    genera = [c for c in arc.columns if c.startswith("Methano")]
    arcv = pd.concat([clr(arc[genera]).add_prefix("clr_"),
                      np.log1p(arc[["M00357", "M00567"]]).add_prefix("log_"),
                      (arc["M00567"] / (arc["M00357"] + arc["M00567"] + 1e-6)).rename("H2_share")], axis=1)
    views = {
        "ARC": arcv,                                  # methanogen guild
        "FUN": np.log1p(fun),                         # bacterial functional guilds (module x phylum)
        "FAM": np.log1p(fam),                         # MAG families
        "DIV": div.assign(Chao1=np.log(div["Chao1"]), Fisher=np.log(div["Fisher"]), InvSimpson=np.log(div["InvSimpson"]))
                  .drop(columns=["ACE", "Observed"]),
    }
    views["MAG"] = np.log1p(mag).add_prefix("mag_")
    views["ARCRAW"] = np.log1p(arc[genera]).add_prefix("raw_")   # archaeal genus % (for WA-type learners)
    return meta, views


def concat(views, names):
    return pd.concat([views[n] for n in names], axis=1)


# ----------------------------------------------------------------- learner zoo
def regressors(seed=0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import RidgeCV, Lasso, ElasticNet, BayesianRidge, HuberRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.svm import SVR
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor, AdaBoostRegressor)
    from sklearn.neural_network import MLPRegressor
    from sklearn.compose import TransformedTargetRegressor
    import xgboost as xgb, lightgbm as lgb, catboost as cb
    sc = StandardScaler
    tt = lambda m: TransformedTargetRegressor(regressor=m, transformer=sc())
    return {
        "Ridge": make_pipeline(sc(), RidgeCV(alphas=np.logspace(-2, 3, 11))),
        "Lasso": make_pipeline(sc(), tt(Lasso(alpha=0.03, max_iter=20000))),
        "ElasticNet": make_pipeline(sc(), tt(ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000))),
        "BayesRidge": make_pipeline(sc(), BayesianRidge()),
        "Huber": make_pipeline(sc(), tt(HuberRegressor(alpha=1.0, max_iter=2000))),
        "PLS": make_pipeline(sc(), PLSRegression(n_components=6)),
        "KRR": make_pipeline(sc(), tt(KernelRidge(kernel="rbf", alpha=1.0, gamma=0.01))),
        "SVR": make_pipeline(sc(), tt(SVR(C=3.0, epsilon=0.1, gamma="scale"))),
        "KNN": make_pipeline(sc(), KNeighborsRegressor(n_neighbors=7, weights="distance")),
        "GPR": make_pipeline(sc(), tt(GaussianProcessRegressor(ConstantKernel() * RBF(10.0) + WhiteKernel(0.5),
                                                              normalize_y=False, random_state=seed))),
        "CART": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=seed),
        "RF": RandomForestRegressor(200, min_samples_leaf=2, max_features=0.3, n_jobs=1, random_state=seed),
        "ExtraTrees": ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.3, n_jobs=1, random_state=seed),
        "GBDT": GradientBoostingRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, max_features=0.3, random_state=seed),
        "HistGB": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                                l2_regularization=1.0, random_state=seed),
        "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=4, max_features=0.3), n_estimators=150, learning_rate=0.05, random_state=seed),
        "XGBoost": xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7,
                                    reg_lambda=1.0, min_child_weight=3, n_jobs=1, random_state=seed, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=seed),
        "CatBoost": cb.CatBoostRegressor(iterations=250, learning_rate=0.06, depth=4, rsm=0.3, verbose=0, random_seed=seed, thread_count=1),
        "MLP": make_pipeline(sc(), tt(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, learning_rate_init=1e-3,
                                                   max_iter=2000, early_stopping=True, random_state=seed))),
    }


def classifiers(seed=0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                                  HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier)
    from sklearn.neural_network import MLPClassifier
    import xgboost as xgb, lightgbm as lgb, catboost as cb
    sc = StandardScaler
    return {
        "Logit-L2": make_pipeline(sc(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced")),
        "Logit-L1": make_pipeline(sc(), LogisticRegression(C=0.3, penalty="l1", solver="saga", max_iter=5000, class_weight="balanced")),
        "Logit-EN": make_pipeline(sc(), LogisticRegression(C=0.3, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000, class_weight="balanced")),
        "LDA": make_pipeline(sc(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "GaussNB": make_pipeline(sc(), GaussianNB()),
        "SVC-RBF": make_pipeline(sc(), SVC(C=3.0, probability=True, class_weight="balanced", random_state=seed)),
        "SVC-Lin": make_pipeline(sc(), SVC(C=0.1, kernel="linear", probability=True, class_weight="balanced", random_state=seed)),
        "KNN": make_pipeline(sc(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "GPC": make_pipeline(sc(), GaussianProcessClassifier(1.0 * RBF(10.0), random_state=seed)),
        "CART": DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=seed),
        "RF": RandomForestClassifier(300, max_features="sqrt", n_jobs=1, class_weight="balanced", random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(300, n_jobs=1, class_weight="balanced", random_state=seed),
        "Bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=seed),
        "GBDT": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed),
        "HistGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=5,
                                                 l2_regularization=1.0, class_weight="balanced", random_state=seed),
        "AdaBoost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=200, learning_rate=0.1, random_state=seed),
        "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.7,
                                     n_jobs=1, random_state=seed, verbosity=0),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.7, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed),
        "CatBoost": cb.CatBoostClassifier(iterations=400, learning_rate=0.05, depth=4, verbose=0, random_seed=seed,
                                          thread_count=1, auto_class_weights="Balanced"),
        "MLP": make_pipeline(sc(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=2000, early_stopping=True,
                                                 random_state=seed)),
    }
