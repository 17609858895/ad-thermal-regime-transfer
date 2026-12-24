"""Ecological transfer-function learners (paleoecology analogues) and a regime-gated mixture of experts,
implemented as scikit-learn regressors so they can enter the same stacking / conformal pipeline.

WA      weighted averaging with inverse deshrinking (ter Braak & Looman 1986; Birks et al. 1990)
WATol   WA with tolerance down-weighting
MAT     modern analogue technique: k nearest training assemblages by squared-chord distance
RegimeMoE  classifier P(thermophilic | x) gates two regime-specific regressors (bimodal temperature)
All learners only use training data inside fit(); no information from the test study is used.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression


def _abund(X, cols, log1p=True):
    A = X[:, cols]
    A = np.expm1(A) if log1p else A
    A = np.clip(A, 0, None)
    s = A.sum(1, keepdims=True)
    return A / np.where(s > 0, s, 1)


class WA(BaseEstimator, RegressorMixin):
    def __init__(self, cols=None, tol=False, min_occ=3):
        self.cols, self.tol, self.min_occ = cols, tol, min_occ

    def fit(self, X, y):
        A = _abund(X, self.cols)
        keep = (A > 0).sum(0) >= self.min_occ
        self.keep_ = keep
        A = A[:, keep]
        w = A.sum(0) + 1e-12
        self.opt_ = (A * y[:, None]).sum(0) / w
        if self.tol:
            var = (A * (y[:, None] - self.opt_) ** 2).sum(0) / w
            self.tol2_ = np.maximum(var, np.percentile(var[var > 0], 10) if (var > 0).any() else 1.0)
        raw = self._raw(A)
        self.desh_ = LinearRegression().fit(raw[:, None], y)
        return self

    def _raw(self, A):
        if self.tol:
            W = A / self.tol2_
            return (W * self.opt_).sum(1) / np.maximum(W.sum(1), 1e-12)
        return (A * self.opt_).sum(1) / np.maximum(A.sum(1), 1e-12)

    def predict(self, X):
        A = _abund(X, self.cols)[:, self.keep_]
        raw = self._raw(A)
        return self.desh_.predict(raw[:, None])


class MAT(BaseEstimator, RegressorMixin):
    def __init__(self, cols=None, k=5):
        self.cols, self.k = cols, k

    def fit(self, X, y):
        self.A_ = np.sqrt(_abund(X, self.cols))
        self.y_ = np.asarray(y, float)
        return self

    def predict(self, X):
        B = np.sqrt(_abund(X, self.cols))
        D = ((B[:, None, :] - self.A_[None, :, :]) ** 2).sum(2)  # squared chord distance
        idx = np.argsort(D, 1)[:, : self.k]
        d = np.take_along_axis(D, idx, 1)
        w = 1.0 / (d + 1e-6)
        return (self.y_[idx] * w).sum(1) / w.sum(1)


class RegimeMoE(BaseEstimator, RegressorMixin):
    """Gated mixture: y_hat = p(x) * f_thermo(x) + (1 - p(x)) * f_meso(x); threshold on the training labels."""

    def __init__(self, gate=None, expert=None, threshold=45.0):
        self.gate, self.expert, self.threshold = gate, expert, threshold

    def fit(self, X, y):
        z = (y > self.threshold).astype(int)
        self.g_ = clone(self.gate).fit(X, z)
        self.hi_ = clone(self.expert).fit(X[z == 1], y[z == 1])
        self.lo_ = clone(self.expert).fit(X[z == 0], y[z == 0])
        return self

    def predict(self, X):
        p = self.g_.predict_proba(X)[:, 1]
        return p * self.hi_.predict(X) + (1 - p) * self.lo_.predict(X)


def extra_learners(columns):
    """Build the transfer-function learners given the column names of the concatenated feature table."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    cols = list(columns)
    ab = [i for i, c in enumerate(cols) if c.startswith("fam_") or c.startswith("mag_") or c.startswith("raw_")]
    arc = [i for i, c in enumerate(cols) if c.startswith("raw_Methano")]
    return {
        "WA": WA(cols=ab),
        "WA-Tol": WA(cols=ab, tol=True),
        "WA-Arch": WA(cols=arc, min_occ=2),
        "MAT": MAT(cols=ab, k=5),
        "RegimeMoE": RegimeMoE(gate=make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)),
                               expert=ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=1, random_state=0)),
    }
