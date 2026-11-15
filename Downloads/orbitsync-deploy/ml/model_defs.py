"""Picklable model wrapper shared by training scripts and the API (joblib needs an importable class)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class CalibratedLogModel:
    """Gradient boosting on log1p(target) + binned mean-calibration.

    Why: counts / FRP are zero-inflated and heavy tailed. A log-target model is stable, but exp() of a
    log-space prediction under-estimates means (Jensen). We fix that with a monotone, per-bin
    multiplicative factor learned on a held-out slice, so that SUMS (what a burning-activity calendar
    reports) are unbiased.
    """

    def __init__(self, n_bins=30, seed=0):
        self.n_bins = n_bins
        self.seed = seed
        self.gbm = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.08, max_iter=300, max_leaf_nodes=63, min_samples_leaf=60,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
            random_state=seed)
        self.bin_x = np.array([0.0, 1.0])
        self.bin_f = np.array([1.0, 1.0])

    def fit(self, X, y):
        y = np.maximum(np.asarray(y, dtype=np.float64), 0)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(y))
        cut = int(len(y) * 0.85)
        tr, ca = idx[:cut], idx[cut:]
        self.gbm.fit(X[tr], np.log1p(y[tr]))
        p = self.gbm.predict(X[ca])
        q = np.unique(np.quantile(p, np.linspace(0, 1, self.n_bins + 1)))
        which = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
        xs, fs = [], []
        for b in range(len(q) - 1):
            m = which == b
            if m.sum() < 50:
                continue
            denom = np.expm1(p[m]).clip(0).sum()
            f = y[ca][m].sum() / denom if denom > 0 else 1.0
            xs.append(p[m].mean())
            fs.append(float(np.clip(f, 0.2, 5.0)))
        if len(xs) >= 2:
            self.bin_x, self.bin_f = np.array(xs), np.array(fs)
        self.n_iter_ = self.gbm.n_iter_
        return self

    def predict(self, X):
        p = self.gbm.predict(X)
        f = np.interp(p, self.bin_x, self.bin_f)
        return np.expm1(p).clip(0) * f
