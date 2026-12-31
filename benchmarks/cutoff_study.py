"""Study behind the defaults of ``OOSThresholdClassifier``.

For many small training samples of public datasets: fit OOSClassifier,
choose a cutoff from the out-of-sample scores in several ways, and compare
with a large untouched test set scored by the general model.

Questions:
1. Which way to choose the cutoff loses least on new data (regret)?
2. How biased is the reported value: chosen and scored on the same scores
   (naive) against chosen per fold on the other folds (honest)?
3. Do bootstrap intervals cover the value on new data?

Parts 1 to 3 use the small reference implementation in ``cutoff_core.py``,
so that the choices do not depend on the code they are made for. Part 4 runs
the search of the package on the same scores; the numbers in
``docs/best-cutoff.md`` come from it.

Usage: python benchmarks/cutoff_study.py results.jsonl [n_jobs] [reps]
"""

from __future__ import annotations

import json
import sys
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, TunedThresholdClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cutoff_core import Curve, metric_values, objective, pick
from outofsample import OOSClassifier, OOSThresholdClassifier

DATA_HOME = "/tmp/oos-rows/data"
DEV = ["adult", "magic", "spambase"]
REPORT = ["bank-marketing", "phoneme", "covtype"]
OPENML = {"adult": 1590, "spambase": 44, "phoneme": 1489, "bank-marketing": 1461, "magic": 1120}
N_TEST = 20000
N_BOOT = 200
N_SHIPPED = 1000  # five times the default of OOSThresholdClassifier
TARGETS = {
    "f1": ("f1", None),
    "balanced_accuracy": ("balanced_accuracy", None),
    "cost_fn10": ({"fp": -1.0, "fn": -10.0}, None),
    "precision_at_recall80": ("precision", ("recall", 0.8)),
    "recall_at_precision80": ("recall", ("precision", 0.8)),
}
_cache: dict = {}


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name in _cache:
        return _cache[name]
    if name == "covtype":
        data = fetch_covtype(data_home=DATA_HOME)
        keep = np.random.default_rng(0).choice(len(data.target), 60000, replace=False)
        X, y = data.data[keep], (data.target[keep] == 3).astype(int)  # 6% positive
    else:
        data = fetch_openml(data_id=OPENML[name], as_frame=True, data_home=DATA_HOME, parser="auto")
        frame = pd.get_dummies(data.data).astype(float)
        X = frame.fillna(frame.median()).to_numpy()
        labels = data.target.astype(str).to_numpy()
        values, counts = np.unique(labels, return_counts=True)
        y = (labels == values[counts.argmin()]).astype(int)  # the rarer class is positive
    _cache[name] = (np.asarray(X, dtype=float), y)
    return _cache[name]


def model(name: str):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    return HistGradientBoostingClassifier(max_iter=60, random_state=0)


def value_at(scoring, constraint, y, score, cut):
    """Objective metric and constraint metric of the rule score >= cut."""
    pred = score >= cut
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    fn = float((~pred & (y == 1)).sum())
    tn = float((~pred & (y == 0)).sum())
    args = [np.array([v]) for v in (tp, fp, fn, tn)]
    main = float(metric_values(scoring, *args)[0])
    side = float(metric_values(constraint[0], *args)[0]) if constraint else float("nan")
    return main, side


def choose(curve: Curve, scoring, constraint, weight=None, rule="middle"):
    value = objective(scoring, constraint, *curve.counts(weight))
    j = pick(value, rule)
    return curve.cut[j], value[j]


def cross_chosen(y, score, parts, scoring, constraint, weight=None):
    """Prediction of every row with the cutoff chosen on the other parts."""
    pred = np.zeros(len(y), dtype=bool)
    for k in np.unique(parts):
        inside = parts == k
        w = (~inside).astype(float) if weight is None else weight * ~inside
        cut, _ = choose(Curve(y == 1, score), scoring, constraint, weight=w)
        pred[inside] = score[inside] >= cut
    return pred


def weighted_value(scoring, constraint, y, pred, w):
    tp = float((w * (pred & (y == 1))).sum())
    fp = float((w * (pred & (y == 0))).sum())
    fn = float((w * (~pred & (y == 1))).sum())
    tn = float((w * (~pred & (y == 0))).sum())
    args = [np.array([v]) for v in (tp, fp, fn, tn)]
    return float(metric_values(scoring, *args)[0])


def run(dataset: str, model_name: str, n_train: int, rep: int) -> list[dict]:
    X, y = load(dataset)
    rng = np.random.default_rng([rep, n_train, len(dataset)])
    perm = rng.permutation(len(y))
    train, test = perm[:n_train], perm[n_train : n_train + N_TEST]
    if y[train].sum() < 10 or len(test) < 1000:
        return []
    frame = pd.DataFrame(X[train])
    frame["id"] = np.arange(n_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wrapper = OOSClassifier(model(model_name), id_col="id", cv=5, random_state=rep)
        wrapper.fit(frame, y[train])
        score = wrapper.predict_proba(frame)[:, 1]
        test_frame = pd.DataFrame(X[test])
        test_frame["id"] = np.arange(10**7, 10**7 + len(test))
        test_score = wrapper.predict_proba(test_frame)[:, 1]
    y_tr, y_te = y[train], y[test]
    model_fold = np.empty(n_train, dtype=int)
    for k, held_out in enumerate(wrapper.oos_index_):
        model_fold[held_out] = k
    random_part = np.empty(n_train, dtype=int)
    for k, (_, part) in enumerate(KFold(5, shuffle=True, random_state=rep + 1000).split(score)):
        random_part[part] = k

    curve = Curve(y_tr == 1, score)
    test_curve = Curve(y_te == 1, test_score)
    boot = rng.multinomial(n_train, np.full(n_train, 1 / n_train), size=N_BOOT).astype(float)
    rows = []
    for target, (scoring, constraint) in TARGETS.items():
        row = {
            "dataset": dataset,
            "split": "dev" if dataset in DEV else "report",
            "model": model_name,
            "n_train": n_train,
            "rep": rep,
            "target": target,
            "prevalence": float(y_tr.mean()),
        }
        oracle_value = objective(scoring, constraint, *test_curve.counts())
        row["oracle"] = float(oracle_value.max())
        if not np.isfinite(row["oracle"]):
            continue
        # 1. ways to choose the cutoff
        cuts = {}
        value = objective(scoring, constraint, *curve.counts())
        if not np.isfinite(value.max()):
            row["infeasible"] = True
            rows.append(row)
            continue
        for rule in ("first", "middle", "last"):
            cuts[rule] = curve.cut[pick(value, rule)]
        grid = np.linspace(score.min(), score.max(), 100)
        grid_value = [value_at(scoring, constraint, y_tr, score, t) for t in grid]
        grid_objective = np.array(
            [m if constraint is None or s >= constraint[1] else -np.inf for m, s in grid_value]
        )
        cuts["grid100"] = float(grid[pick(grid_objective, "first")])
        boot_cuts = np.array([choose(curve, scoring, constraint, weight=w)[0] for w in boot])
        cuts["bootstrap_median"] = float(np.median(boot_cuts))
        for name, cut in cuts.items():
            main, side = value_at(scoring, constraint, y_te, test_score, cut)
            row[f"cut/{name}"] = float(cut)
            row[f"test/{name}"] = main
            row[f"test_side/{name}"] = side
        # 2. reported value
        cut = cuts["middle"]
        row["naive"] = float(value.max())
        for name, parts in (("model_folds", model_fold), ("random_parts", random_part)):
            pred = cross_chosen(y_tr, score, parts, scoring, constraint)
            ones = np.ones(n_train)
            row[f"honest/{name}"] = weighted_value(scoring, constraint, y_tr, pred, ones)
            if constraint:
                row[f"honest_side/{name}"] = weighted_value(constraint[0], None, y_tr, pred, ones)
            if name == "model_folds":
                honest_pred = pred
        # 3. intervals for the reported value (95%)
        fixed = [weighted_value(scoring, constraint, y_tr, honest_pred, w) for w in boot]
        oob, redo = [], []
        for w, c in zip(boot, boot_cuts):
            out = w == 0
            oob.append(value_at(scoring, constraint, y_tr[out], score[out], c)[0])
        for w in boot[:50]:
            pred = cross_chosen(y_tr, score, model_fold, scoring, constraint, weight=w)
            redo.append(weighted_value(scoring, constraint, y_tr, pred, w))
        for name, values in (("fixed", fixed), ("oob", oob), ("redo", redo)):
            lo, hi = np.quantile(values, [0.025, 0.975])
            row[f"ci_lo/{name}"], row[f"ci_hi/{name}"] = float(lo), float(hi)
        lo, hi = np.quantile(boot_cuts, [0.025, 0.975])
        row["cut_lo"], row["cut_hi"] = float(lo), float(hi)
        row["oracle_cut"] = float(test_curve.cut[pick(oracle_value, "middle")])
        # 4. the search as the package ships it, on the same scores and folds
        shipped = OOSThresholdClassifier(
            scoring=scoring, constraint=constraint, n_resamples=N_SHIPPED, random_state=rep
        )
        shipped._search(y_tr == 1, score, model_fold, np.arange(n_train))
        main, side = value_at(scoring, constraint, y_te, test_score, shipped.best_threshold_)
        row["cut/shipped"], row["test/shipped"], row["test_side/shipped"] = (
            float(shipped.best_threshold_),
            main,
            side,
        )
        row["shipped_best_score"] = shipped.best_score_
        row["shipped_optimistic_score"] = shipped.optimistic_score_
        row["shipped_constraint_score"] = getattr(shipped, "constraint_score_", float("nan"))
        row["shipped_lo"], row["shipped_hi"] = shipped.best_score_interval_
        row["shipped_cut_lo"], row["shipped_cut_hi"] = shipped.best_threshold_interval_
        rows.append(row)

    # scikit-learn's tuner as a reference (same data, its own folds and refit)
    for target in ("f1", "balanced_accuracy"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tuner = TunedThresholdClassifierCV(model(model_name), scoring=target, cv=5)
            tuner.fit(X[train], y_tr)
            sk_score = tuner.predict_proba(X[test])[:, 1]
        main, _ = value_at(target, None, y_te, sk_score, tuner.best_threshold_)
        for row in rows:
            if row["target"] == target:
                row["test/sklearn"] = main
                row["sklearn_best_score"] = float(tuner.best_score_)
                row["cut/sklearn"] = float(tuner.best_threshold_)
    return rows


if __name__ == "__main__":
    out_path = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    for name in DEV + REPORT:
        load(name)
    grid = list(product(DEV + REPORT, ["logreg", "boosting"], [500, 2000, 5000], range(reps)))
    results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(run)(*task) for task in grid
    )
    with open(out_path, "w") as fh:
        for done, rows in enumerate(results, 1):
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            if done % 20 == 0:
                print(f"{done}/{len(grid)}", flush=True)
