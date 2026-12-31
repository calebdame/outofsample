"""Study behind the defaults of ``suspicious_rows`` for classification.

Labels of public datasets are corrupted on purpose, out-of-sample
probabilities are computed with ``OOSClassifier``, and several ways to rank
and to flag rows are compared against the known corrupted rows.

The datasets are split into a development set (used to choose the
defaults) and a report set (used for the numbers in the docs), so the
reported numbers are not tuned on the data they are measured on.

Usage::

    python benchmarks/suspicious_rows_classification.py results.jsonl [n_jobs]

Needs ``cleanlab`` (reference implementation of the pruning rules) and
network access for the OpenML datasets.
"""

from __future__ import annotations

import json
import sys
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from sklearn.datasets import fetch_covtype, fetch_openml, load_breast_cancer, load_digits
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from outofsample import OOSClassifier

DATA_HOME = "/tmp/oos-rows/data"
memory = Memory("/tmp/oos-rows/cache", verbose=0)
MAX_ROWS = 8000
DEV = ["digits", "spambase", "adult", "satimage", "covtype"]
REPORT = ["letter", "phoneme", "magic", "bank-marketing", "breast_cancer", "credit-g"]
OPENML = {
    "adult": 1590,
    "letter": 6,
    "spambase": 44,
    "phoneme": 1489,
    "credit-g": 31,
    "satimage": 182,
    "bank-marketing": 1461,
    "magic": 1120,
}


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Features (one-hot, float) and integer labels, at most MAX_ROWS rows."""
    if name == "digits":
        X, y = load_digits(return_X_y=True)
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "covtype":
        data = fetch_covtype(data_home=DATA_HOME)
        X, y = data.data, data.target
    else:
        data = fetch_openml(data_id=OPENML[name], as_frame=True, data_home=DATA_HOME, parser="auto")
        frame = pd.get_dummies(data.data, dummy_na=False).astype(float)
        X = frame.fillna(frame.median()).to_numpy()
        y = data.target.to_numpy()
    y = np.unique(np.asarray(y).astype(str), return_inverse=True)[1]
    X = np.asarray(X, dtype=float)
    if len(y) > MAX_ROWS:
        keep = np.random.default_rng(0).choice(len(y), MAX_ROWS, replace=False)
        X, y = X[keep], y[keep]
    return X, y


def model(name: str):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    if name == "forest":
        return RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
    return HistGradientBoostingClassifier(max_iter=60, random_state=0)


def oos_proba(est, X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    frame = pd.DataFrame(X)
    frame["id"] = np.arange(len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wrapper = OOSClassifier(est, id_col="id", cv=5, random_state=seed).fit(frame, y)
        return wrapper.predict_proba(frame)


# ----------------------------------------------------------------------
# Label noise
# ----------------------------------------------------------------------


def corrupt(
    y: np.ndarray, kind: str, rate: float, rng: np.random.Generator, clean_proba: np.ndarray
) -> np.ndarray:
    """Return a corrupted copy of y.

    uniform: every row flips with probability ``rate`` to another class
        chosen at random.
    pair: class-conditional and asymmetric. Half of the classes flip at
        ``2 * rate`` to one fixed other class, the rest stay clean.
    hard: depends on the features. Rows are drawn with a probability that
        grows as the clean model gets less sure, and take the clean model's
        second choice. This breaks the assumption of confident learning.
    """
    n, k = len(y), clean_proba.shape[1]
    out = y.copy()
    if kind == "uniform":
        rows = np.flatnonzero(rng.random(n) < rate)
        out[rows] = (y[rows] + rng.integers(1, k, len(rows))) % k
    elif kind == "pair":
        target = (np.arange(k) + rng.integers(1, k)) % k
        noisy_classes = rng.permutation(k)[: max(1, k // 2)]
        rows = np.flatnonzero(np.isin(y, noisy_classes) & (rng.random(n) < 2 * rate))
        out[rows] = target[y[rows]]
    elif kind == "hard":
        masked = clean_proba.copy()
        masked[np.arange(n), y] = -1
        second = masked.argmax(axis=1)
        doubt = 1 - clean_proba[np.arange(n), y] + 1e-3
        weights = doubt / doubt.sum()
        rows = rng.choice(n, int(round(rate * n)), replace=False, p=weights)
        out[rows] = second[rows]
    else:
        raise ValueError(kind)
    return out


# ----------------------------------------------------------------------
# Scores (larger = more suspicious) and flag rules
# ----------------------------------------------------------------------


def class_thresholds(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([p[y == c, c].mean() for c in range(p.shape[1])])


def rank_within_class(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Conformal p-value: share of rows of the same class at least as suspicious."""
    out = np.empty(len(y))
    for c in np.unique(y):
        rows = y == c
        s = score[rows]
        order = np.sort(s)
        at_least = len(s) - np.searchsorted(order, s, side="left")
        out[rows] = at_least / len(s)
    return out


def scores(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    n = len(y)
    idx = np.arange(n)
    given = p[idx, y]
    others = p.copy()
    others[idx, y] = -np.inf
    t = class_thresholds(p, y)
    adjusted = p - t
    adj_others = adjusted.copy()
    adj_others[idx, y] = -np.inf
    entropy = -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1) / np.log(p.shape[1])
    out = {
        "self_confidence": 1 - given,
        "margin": others.max(axis=1) - given,
        "adjusted_margin": adj_others.max(axis=1) - adjusted[idx, y],
        "entropy_weighted": -given / np.clip(entropy, 1e-12, None),
    }
    out["class_rank_self_confidence"] = -rank_within_class(out["self_confidence"], y)
    out["class_rank_margin"] = -rank_within_class(out["margin"], y)
    return out


def confident_joint_flags(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Off-diagonal rows of the confident joint, and the label it suggests."""
    t = class_thresholds(p, y)
    above = np.where(p >= t, p, -np.inf)
    confident = np.isfinite(above).any(axis=1)
    guess = above.argmax(axis=1)
    return confident & (guess != y), np.where(confident, guess, p.argmax(axis=1))


def class_share_flags(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Flag the least plausible rows of every class, as many as the joint estimates.

    The confident joint gives, for every given class, the share of confident
    rows that are confidently of another class. That share of the rows of the
    class, taken from the lowest probability of the given label upwards, is
    flagged, unless the given label is the most probable one.
    """
    off_diagonal, guess = confident_joint_flags(p, y)
    confident = (p >= class_thresholds(p, y)).any(axis=1)
    flags = np.zeros(len(y), dtype=bool)
    for c in range(p.shape[1]):
        members = np.flatnonzero(y == c)
        counted = confident[members].sum()
        if counted == 0:
            continue
        n_wrong = int(round(len(members) * off_diagonal[members].sum() / counted))
        flags[members[np.argsort(p[members, c], kind="stable")[:n_wrong]]] = True
    return flags & (p.argmax(axis=1) != y)


def flag_rules(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    from cleanlab.filter import find_label_issues

    argmax = p.argmax(axis=1) != y
    joint = confident_joint_flags(p, y)[0]
    out = {
        "argmax": argmax,
        "confident_joint": joint,
        "confident_joint_and_argmax": joint & argmax,
        "class_share": class_share_flags(p, y),
    }
    for rule in ("confident_learning", "prune_by_noise_rate", "prune_by_class", "both"):
        try:
            out["cleanlab_" + rule] = find_label_issues(y, p, filter_by=rule, n_jobs=1)
        except Exception:  # cleanlab refuses some inputs (a class without rows)
            out["cleanlab_" + rule] = np.zeros(len(y), dtype=bool)
    return out


def evaluate(p: np.ndarray, y_noisy: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    wrong = y_noisy != y_true
    k = int(wrong.sum())
    res: dict[str, float] = {"n": len(y_true), "n_wrong": k}
    if k == 0:
        return res
    for name, s in scores(p, y_noisy).items():
        res[f"ap/{name}"] = float(average_precision_score(wrong, s))
        top = np.argsort(-s, kind="stable")[:k]
        res[f"p_at_k/{name}"] = float(wrong[top].mean())
    for name, flag in flag_rules(p, y_noisy).items():
        n_flag = int(flag.sum())
        res[f"precision/{name}"] = float(wrong[flag].mean()) if n_flag else float("nan")
        res[f"recall/{name}"] = float(flag[wrong].mean())
        res[f"n_flagged/{name}"] = n_flag
    # Does the suggested label recover the true one on corrupted rows?
    res["fix/argmax"] = float((p.argmax(axis=1) == y_true)[wrong].mean())
    res["fix/confident_joint"] = float(
        (confident_joint_flags(p, y_noisy)[1] == y_true)[wrong].mean()
    )
    # Validity of the within-class rank as a p-value on rows that are not corrupted
    pval = rank_within_class(1 - p[np.arange(len(y_noisy)), y_noisy], y_noisy)
    res["clean_p_below_05"] = float((pval[~wrong] <= 0.05).mean())
    res["wrong_p_below_05"] = float((pval[wrong] <= 0.05).mean())
    return res


@memory.cache
def clean_proba(dataset: str) -> np.ndarray:
    """Out-of-sample probabilities on the original labels (drives the "hard" noise)."""
    X, y = load(dataset)
    return oos_proba(model("boosting"), X, y, seed=123)


def run(dataset: str, model_name: str, kind: str, rate: float, seed: int) -> dict:
    X, y = load(dataset)
    rng = np.random.default_rng([seed, int(rate * 1000), len(kind)])
    clean = clean_proba(dataset) if kind == "hard" else np.zeros((len(y), y.max() + 1))
    y_noisy = corrupt(y, kind, rate, rng, clean)
    if len(np.unique(y_noisy)) < len(np.unique(y)):
        return {}
    p = oos_proba(model(model_name), X, y_noisy, seed)
    row = {
        "dataset": dataset,
        "split": "dev" if dataset in DEV else "report",
        "model": model_name,
        "noise": kind,
        "rate": rate,
        "seed": seed,
        "n_classes": int(y.max() + 1),
    }
    row.update(evaluate(p, y_noisy, y))
    return row


if __name__ == "__main__":
    out_path = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    grid = list(
        product(
            DEV + REPORT,
            ["logreg", "forest", "boosting"],
            [
                ("uniform", 0.02),
                ("uniform", 0.05),
                ("uniform", 0.1),
                ("uniform", 0.2),
                ("pair", 0.05),
                ("pair", 0.2),
                ("hard", 0.05),
                ("hard", 0.2),
            ],
            [0, 1, 2],
        )
    )
    for name in DEV + REPORT:  # fill the cache before the workers start
        clean_proba(name)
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
