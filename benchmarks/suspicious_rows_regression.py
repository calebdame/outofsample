"""Study behind the defaults of ``suspicious_rows`` for regression.

Targets of public datasets are corrupted on purpose, out-of-sample
predictions are computed with ``OOSRegressor``, and several ways to scale
the residual are compared against the known corrupted rows.

Usage::

    python benchmarks/suspicious_rows_regression.py results.jsonl [n_jobs]
"""

from __future__ import annotations

import json
import sys
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.datasets import fetch_california_housing, fetch_openml, load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from outofsample import OOSRegressor

DATA_HOME = "/tmp/oos-rows/data"
MAX_ROWS = 8000
DEV = ["california", "kin8nm", "diabetes", "synthetic_hetero"]
REPORT = ["cpu_act", "abalone", "wine_quality", "bike", "synthetic_homo"]
OPENML = {"kin8nm": 189, "cpu_act": 197, "abalone": 183, "wine_quality": 287, "bike": 42712}


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name.startswith("synthetic"):
        rng = np.random.default_rng(7)
        X = rng.uniform(-2, 2, size=(4000, 5))
        signal = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.5 * X[:, 3]
        # hetero: the noise level changes 20-fold with the first two features
        sd = 0.3 * np.exp(0.375 * (X[:, 0] + X[:, 1])) if name.endswith("hetero") else 0.3
        return X, signal + rng.normal(size=4000) * sd
    if name == "california":
        X, y = fetch_california_housing(data_home=DATA_HOME, return_X_y=True)
    elif name == "diabetes":
        X, y = load_diabetes(return_X_y=True)
    else:
        data = fetch_openml(data_id=OPENML[name], as_frame=True, data_home=DATA_HOME, parser="auto")
        frame = pd.get_dummies(data.data).astype(float)
        X = frame.fillna(frame.median()).to_numpy()
        y = pd.to_numeric(data.target).to_numpy()
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if len(y) > MAX_ROWS:
        keep = np.random.default_rng(0).choice(len(y), MAX_ROWS, replace=False)
        X, y = X[keep], y[keep]
    return X, y


def model(name: str):
    if name == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV())
    if name == "forest":
        return RandomForestRegressor(n_estimators=50, min_samples_leaf=3, random_state=0, n_jobs=1)
    return HistGradientBoostingRegressor(max_iter=100, random_state=0)


def oos_predict(est, X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    frame = pd.DataFrame(X)
    frame["id"] = np.arange(len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OOSRegressor(est, id_col="id", cv=5, random_state=seed).fit(frame, y).predict(frame)


def corrupt(y: np.ndarray, kind: str, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Return a corrupted copy of y.

    swap: the value of another row (a record attached to the wrong row).
    shift3 / shift1: plus or minus 3 or 1 standard deviations of y.
    scale: ten times the value (a unit error).
    """
    n = len(y)
    out = y.copy()
    rows = np.flatnonzero(rng.random(n) < rate)
    if kind == "swap":
        out[rows] = y[rng.integers(0, n, len(rows))]
    elif kind in ("shift3", "shift1"):
        out[rows] += rng.choice([-1.0, 1.0], len(rows)) * float(kind[-1]) * y.std()
    elif kind == "scale":
        out[rows] *= 10
    else:
        raise ValueError(kind)
    return out


def scores(est, X: np.ndarray, y: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Larger = more suspicious."""
    pred = oos_predict(est, X, y, seed)
    abs_res = np.abs(y - pred)
    # Local difficulty: the same kind of model predicts the absolute residual,
    # out-of-sample on the same folds
    sigma = oos_predict(clone(est), X, abs_res, seed)
    positive = abs_res[abs_res > 0]
    log_sigma = np.exp(oos_predict(clone(est), X, np.log(abs_res + positive.min()), seed))
    typical = np.median(abs_res)
    out = {
        "absolute": abs_res,
        "scaled_tiny_floor": abs_res / np.maximum(sigma, 1e-6 * typical),
        "scaled_log": abs_res / log_sigma,
    }
    # Floor of the difficulty at a quantile of its own positive values
    for q in (0.01, 0.05, 0.25, 0.5, 0.75):
        floor = np.quantile(sigma[sigma > 0], q) if (sigma > 0).any() else typical
        out[f"scaled_floor_q{int(q * 100):02d}"] = abs_res / np.maximum(sigma, floor)
    # Floor at the mean difficulty
    out["scaled_floor_mean"] = abs_res / np.maximum(sigma, sigma.mean())
    # Difficulty shrunk towards the typical residual (geometric mean)
    out["scaled_geometric"] = abs_res / np.sqrt(np.maximum(sigma, 1e-6 * typical) * typical)
    return out


def run(dataset: str, model_name: str, kind: str, rate: float, seed: int) -> dict:
    X, y = load(dataset)
    rng = np.random.default_rng([seed, int(rate * 1000), len(kind)])
    y_noisy = corrupt(y, kind, rate, rng)
    wrong = y_noisy != y
    k = int(wrong.sum())
    row: dict = {
        "dataset": dataset,
        "split": "dev" if dataset in DEV else "report",
        "model": model_name,
        "noise": kind,
        "rate": rate,
        "seed": seed,
        "n": len(y),
        "n_wrong": k,
    }
    if k == 0:
        return {}
    for name, s in scores(model(model_name), X, y_noisy, seed).items():
        row[f"ap/{name}"] = float(average_precision_score(wrong, s))
        top = np.argsort(-s, kind="stable")[:k]
        row[f"p_at_k/{name}"] = float(wrong[top].mean())
        # Rank among all rows as a p-value: share of rows at least as suspicious
        order = np.sort(s)
        pval = (len(s) - np.searchsorted(order, s, side="left")) / len(s)
        row[f"clean_p_below_05/{name}"] = float((pval[~wrong] <= 0.05).mean())
        row[f"wrong_p_below_05/{name}"] = float((pval[wrong] <= 0.05).mean())
    return row


if __name__ == "__main__":
    out_path = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    grid = list(
        product(
            DEV + REPORT,
            ["ridge", "forest", "boosting"],
            [
                ("swap", 0.01),
                ("swap", 0.05),
                ("swap", 0.1),
                ("shift3", 0.05),
                ("shift1", 0.05),
                ("scale", 0.05),
            ],
            [0, 1, 2],
        )
    )
    results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(run)(d, m, kind, rate, seed) for d, m, (kind, rate), seed in grid
    )
    with open(out_path, "w") as fh:
        for done, row in enumerate(results, 1):
            if row:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if done % 20 == 0:
                print(f"{done}/{len(grid)}", flush=True)
