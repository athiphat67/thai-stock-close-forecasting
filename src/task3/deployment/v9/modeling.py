"""Fit and score one v9 model. Split out of fit.py so demo.py and the tests can use it without the private data loader."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor


def fit_one(kind: str, X: np.ndarray, y: np.ndarray, hp) -> dict:
    """Same arithmetic as ladder.train, but keeps the pieces so the model can be saved."""
    lo, hi = np.quantile(X, .01, axis=0), np.quantile(X, .99, axis=0)
    mu, sd, ys = np.zeros(X.shape[1]), np.ones(X.shape[1]), 1.0
    if kind == "huber":
        c = np.clip(X, lo, hi)
        mu, sd = c.mean(0), c.std(0)
        sd[sd == 0] = 1.0
    Z = (np.clip(X, lo, hi) - mu) / sd
    m = {"kind": kind, "lo": lo, "hi": hi, "mu": mu, "sd": sd}
    if kind == "ols":
        m["beta"] = np.linalg.lstsq(np.column_stack([np.ones(len(Z)), Z]), y, rcond=None)[0]
    elif kind == "huber":
        ys = y.std() or 1.0
        m["est"] = HuberRegressor(epsilon=1.35, alpha=hp, max_iter=2000).fit(Z, y / ys)
    else:
        m["est"] = HistGradientBoostingRegressor(learning_rate=0.05, min_samples_leaf=50, l2_regularization=1.0,
                                                 max_depth=hp["max_depth"], max_iter=hp["max_iter"],
                                                 early_stopping=False, random_state=340).fit(Z, y)
    m["ys"] = ys
    return m


def predict_one(m: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.clip(X, m["lo"], m["hi"]) - m["mu"]) / m["sd"]
    if m["kind"] == "ols":
        return np.column_stack([np.ones(len(Z)), Z]) @ m["beta"]
    return m["est"].predict(Z) * m["ys"]
