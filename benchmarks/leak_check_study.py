"""Evaluation of ``leak_check`` on public data.

Three parts, each written as JSON lines:

``clean``    leak_check on unchanged public datasets: which findings appear?
``null``     the same data with random IDs, groups and times: false alarms of
             the structure tests.
``planted``  one planted leak per run: is it found (medium or high)?
``scores``   pools of cross-validated scores for random folds and for folds
             of random units, to check the error rate of the reference test.

Usage: python benchmarks/leak_check_study.py OUT_DIR [N_JOBS] [PART ...]
Summary: python benchmarks/leak_check_study.py OUT_DIR --summary
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from outofsample import OOSModel, leak_check
from outofsample._leak_check import _Engine, _resolve_metric, _unit_folds

MAX_ROWS = 2000
#: Planted scenarios to run (all when empty), from LEAK_STUDY_SCENARIOS=a,b
ONLY = [s for s in os.environ.get("LEAK_STUDY_SCENARIOS", "").split(",") if s]
SEED = 0

# name: (OpenML data id, task). Chosen before any run: common tabular benchmark
# sets (OpenML-CC18 and regression collections) of moderate size.
OPENML = {
    "kr-vs-kp": (3, "clf"),
    "letter": (6, "clf"),
    "mfeat-factors": (12, "clf"),
    "mushroom": (24, "clf"),
    "credit-g": (31, "clf"),
    "pima-diabetes": (37, "clf"),
    "sick": (38, "clf"),
    "spambase": (44, "clf"),
    "tic-tac-toe": (50, "clf"),
    "vehicle": (54, "clf"),
    "electricity": (151, "clf"),
    "kc1": (1067, "clf"),
    "magic-telescope": (1120, "clf"),
    "bank-marketing": (1461, "clf"),
    "banknote": (1462, "clf"),
    "blood-transfusion": (1464, "clf"),
    "eeg-eye-state": (1471, "clf"),
    "ilpd": (1480, "clf"),
    "ozone-level-8hr": (1487, "clf"),
    "phoneme": (1489, "clf"),
    "qsar-biodeg": (1494, "clf"),
    "wdbc": (1510, "clf"),
    "adult": (1590, "clf"),
    "wine-quality-white": (40498, "clf"),
    "churn": (40701, "clf"),
    "titanic": (40945, "clf"),
    "car": (40975, "clf"),
    "segment": (40984, "clf"),
    "abalone": (183, "reg"),
    "kin8nm": (189, "reg"),
    "elevators": (216, "reg"),
    "wine-quality": (287, "reg"),
    "boston": (531, "reg"),
    "cpu-small": (562, "reg"),
    "diamonds": (42225, "reg"),
    "bike-sharing": (42712, "reg"),
}
SKLEARN = {
    "breast-cancer": (load_breast_cancer, "clf"),
    "wine": (load_wine, "clf"),
    "digits": (load_digits, "clf"),
    "diabetes": (load_diabetes, "reg"),
    "california": (fetch_california_housing, "reg"),
}
DATASETS = [*SKLEARN, *OPENML]


def load(name: str) -> tuple[pd.DataFrame, np.ndarray, str]:
    if name in SKLEARN:
        loader, task = SKLEARN[name]
        data = loader(as_frame=True)
        X, y = data.data, data.target
    else:
        data_id, task = OPENML[name]
        data = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        X, y = data.data, data.target
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
    keep = y.notna().to_numpy()
    X, y = X.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    X = X.loc[:, [c for c in X.columns if X[c].notna().any()]]
    if len(X) > MAX_ROWS:
        rows = np.sort(np.random.default_rng(SEED).choice(len(X), MAX_ROWS, replace=False))
        X, y = X.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), "missing").astype(str)
    target = y.astype(float).to_numpy() if task == "reg" else y.astype(str).to_numpy()
    return X, target, task


def model(kind: str, task: str):
    numeric = make_column_selector(dtype_include="number")
    other = make_column_selector(dtype_exclude="number")
    encode = make_column_transformer(
        (SimpleImputer(strategy="median"), numeric),
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), other),
    )
    if kind == "linear":
        last = LogisticRegression(max_iter=300) if task == "clf" else Ridge()
        return make_pipeline(encode, StandardScaler(), last)
    if kind == "forest":
        cls = RandomForestClassifier if task == "clf" else RandomForestRegressor
        return make_pipeline(encode, cls(n_estimators=40, random_state=0, n_jobs=1))
    cls = HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor
    return make_pipeline(encode, cls(max_iter=30, random_state=0))


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


# ----------------------------------------------------------------------
# Planted leaks: each returns (X, y, leak_check arguments, check that must fire)
# ----------------------------------------------------------------------


def _copies(X, y, rng, share, noise):
    again = rng.choice(len(X), int(share * len(X)), replace=False)
    extra = X.iloc[again].copy()
    if noise:
        for col in numeric_columns(X):
            sd = float(np.nanstd(X[col].to_numpy(dtype=float)))
            extra[col] = extra[col].astype(float) + noise * sd * rng.normal(size=len(extra))
    X = X.astype({c: float for c in numeric_columns(X)}) if noise else X
    source = np.concatenate([np.arange(len(X)), again])
    return pd.concat([X, extra], ignore_index=True), np.concatenate([y, y[again]]), source


def plant_duplicates(X, y, task, rng):
    X, y, source = _copies(X, y, rng, 0.3, 0.0)
    return X, y, {}, "duplicates", {"units": source}


def plant_near_duplicates(X, y, task, rng):
    X, y, source = _copies(X, y, rng, 0.3, 0.001)
    return X, y, {}, "near_duplicates", {"units": source}


def _entities(X, y, rng, per=3, noise=0.05):
    who = np.repeat(np.arange(len(X) // per), per)
    base = X.iloc[who * per].reset_index(drop=True).copy()
    for col in numeric_columns(X):
        sd = float(np.nanstd(X[col].to_numpy(dtype=float)))
        base[col] = base[col].astype(float) + noise * sd * rng.normal(size=len(base))
    return base, y[who * per], who


def plant_ids(X, y, task, rng):
    X, y, who = _entities(X, y, rng)
    X.insert(0, "entity_id", who)
    return X, y, {"id_col": "entity_id"}, "ids", {"units": who}


def plant_groups(X, y, task, rng):
    X, y, who = _entities(X, y, rng)
    X["site"] = who
    return X, y, {"group_col": "site"}, "groups", {"units": who}


def plant_time(X, y, task, rng):
    """Periods with their own level of the target, and a feature that tells the period."""
    n = len(X)
    period = np.arange(n) * 50 // n
    X = X.copy()
    X["clock"] = period + 0.3 * rng.normal(size=n)
    X["when"] = np.arange(n)
    if task == "reg":
        y = y + 2.0 * np.std(y) * rng.normal(size=50)[period]
    else:
        labels = np.unique(y)
        take = rng.random(n) < 0.5
        y = np.where(take, labels[rng.integers(0, len(labels), 50)][period], y)
    return X, y, {"time_col": "when"}, "time", {"units": period}


def plant_target_proxy(X, y, task, rng):
    X = X.copy()
    if task == "reg":
        X["status_code"] = y + 0.01 * np.std(y) * rng.normal(size=len(y))
    else:
        codes = pd.factorize(y)[0].astype(float)
        wrong = rng.random(len(y)) < 0.003
        codes[wrong] = rng.integers(0, codes.max() + 1, wrong.sum())
        X["status_code"] = codes + 0.01 * rng.normal(size=len(y))
    return X, y, {}, "target_proxy", {"drop": ["status_code"]}


def plant_id_feature(X, y, task, rng):
    """Rows roughly sorted by the target, and a record number left in the features."""
    rank = stats.rankdata(y if task == "reg" else pd.factorize(y)[0], method="average")
    order = np.argsort(rank + 0.5 * len(y) * rng.normal(size=len(y)), kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    X["record_no"] = np.arange(len(X))
    return X, y[order], {}, "id_columns", {"drop": ["record_no"]}


def _encode(X, y, task, rng, smooth):
    n = len(X)
    X = X.copy()
    city = rng.integers(0, n // 4, n)
    target = y if task == "reg" else (y == np.unique(y)[-1]).astype(float)
    frame = pd.DataFrame({"c": city, "t": target})
    agg = frame.groupby("c")["t"].agg(["count", "mean", "var"])
    values = agg["mean"]
    if smooth:
        var = agg["var"].fillna(0) * (agg["count"] - 1) / agg["count"]
        weight = target.var() * agg["count"] / (target.var() * agg["count"] + var)
        values = weight * agg["mean"] + (1 - weight) * target.mean()
        X["city"] = city
    X["city_encoded"] = values.reindex(city).to_numpy()
    return X


def plant_target_encoding(X, y, task, rng):
    X = _encode(X, y, task, rng, smooth=False)
    return X, y, {}, "target_encoding", {"drop": ["city_encoded"]}


def plant_target_encoding_smooth(X, y, task, rng):
    X = _encode(X, y, task, rng, smooth=True)
    return X, y, {}, "target_encoding", {"drop": ["city_encoded", "city"]}


PLANTS = {
    "duplicates": plant_duplicates,
    "near_duplicates": plant_near_duplicates,
    "ids": plant_ids,
    "groups": plant_groups,
    "time": plant_time,
    "target_proxy": plant_target_proxy,
    "id_feature": plant_id_feature,
    "target_encoding": plant_target_encoding,
    "target_encoding_smooth": plant_target_encoding_smooth,
}


def true_inflation(estimator, X, y, task, kwargs, oracle, repeats=3) -> float:
    """What the planted leak does to the score, measured with knowledge of the plant.

    Random folds on the data as given, against folds that keep the planted units
    together or data without the planted column; mean over ``repeats`` runs.
    """
    features = X.drop(columns=[c for c in kwargs.values() if c in X.columns])
    classes = np.unique(y) if task == "clf" else None
    y_num = np.searchsorted(classes, y) if classes is not None else y
    metric = _resolve_metric(None, estimator, classes)
    args = (y_num, classes, metric, 5, 123, 5, 0.01, 0.01)
    naive, honest = _Engine(estimator, features, *args), None
    if "drop" in oracle:
        honest = _Engine(estimator, features.drop(columns=oracle["drop"]), *args)
    rng = np.random.default_rng(123)
    gaps = []
    for _ in range(repeats):
        folds = _unit_folds(np.arange(len(y)), 5, rng)
        with_leak = naive.score(naive.predict(folds))
        if honest is not None:
            gaps.append(with_leak - honest.score(honest.predict(folds)))
        else:
            unit_folds = _unit_folds(np.asarray(oracle["units"]), 5, rng)
            gaps.append(with_leak - naive.score(naive.predict(unit_folds)))
    return float(np.mean(gaps))


def _report_row(report, seconds):
    return {
        "seconds": round(seconds, 1),
        "scores": {k: v for k, v in report.scores.items() if isinstance(v, (int, float, str))},
        "findings": [
            {
                "check": f.check,
                "severity": f.severity,
                "effect": f.effect,
                "p_value": f.p_value,
                "summary": f.summary,
            }
            for f in report.findings
        ],
        "skipped": report.skipped,
    }


def run(part: str, name: str, kind: str, scenario: str) -> dict:
    warnings.simplefilter("ignore")
    row = {"part": part, "dataset": name, "model": kind, "scenario": scenario}
    try:
        X, y, task = load(name)
        rng = np.random.default_rng([SEED, len(name), len(scenario)])
        estimator = model(kind, task)
        kwargs: dict = {}
        expected = None
        if part == "null":
            X = X.copy()
            X.insert(0, "some_id", rng.integers(0, len(X) // 3, len(X)))
            X["some_group"] = rng.integers(0, 40, len(X))
            X["some_time"] = rng.permutation(len(X))
            kwargs = {"id_col": "some_id", "group_col": "some_group", "time_col": "some_time"}
        elif part == "planted" and scenario == "routing":
            X = X.copy()
            X.insert(0, "id", np.arange(len(X)))
            estimator = OOSModel(estimator, id_col="id", cv=TimeSeriesSplit(4), strict=False)
            estimator.fit(X, y)
            expected = "routing"
        elif part == "planted" and scenario == "claimed_score":
            expected = "score_gap"
        elif part == "planted":
            X, y, kwargs, expected, oracle = PLANTS[scenario](X, y, task, rng)
            row["true_inflation"] = true_inflation(estimator, X, y, task, kwargs, oracle)
        start = time.perf_counter()
        if scenario == "claimed_score":
            first = leak_check(estimator, X, y, checks=["score_gap"], claimed_score=0.0)
            kwargs = {"claimed_score": first.scores["evaluated"] + 0.05}
            row["true_inflation"] = 0.05
        report = leak_check(estimator, X, y, **kwargs)
        row.update(_report_row(report, time.perf_counter() - start))
        row.update(n_rows=len(X), n_columns=X.shape[1], task=task, expected=expected)
        if expected:
            hits = [f.severity for f in report.findings if f.check == expected]
            row["found"] = hits[0] if hits else None
    except Exception as err:  # keep the study going; the summary lists errors
        row["error"] = f"{type(err).__name__}: {err}"[:300]
    return row


def score_pool(name: str, kind: str, n_scores: int = 40) -> dict:
    """Scores for random folds and for folds of random units of three sizes."""
    warnings.simplefilter("ignore")
    row: dict = {"part": "scores", "dataset": name, "model": kind}
    try:
        X, y, task = load(name)
        classes = np.unique(y) if task == "clf" else None
        y_num = np.searchsorted(classes, y) if classes is not None else y
        estimator = model(kind, task)
        metric = _resolve_metric(None, estimator, classes)
        engine = _Engine(estimator, X, y_num, classes, metric, 5, SEED, 5, 0.01, 0.01)
        rng = np.random.default_rng(SEED)
        n = len(y)
        units = {
            "rows": np.arange(n),
            "units_of_3": np.arange(n) // 3,
            "units_of_2pct": np.arange(n) * 50 // n,
            "units_of_10pct": np.arange(n) * 10 // n,
        }
        row.update(n_rows=n, metric=metric.name)
        for label, unit in units.items():
            scores = []
            for _ in range(n_scores):
                folds = _unit_folds(rng.permutation(unit), 5, rng)
                scores.append(engine.score(engine.predict(folds)))
            row[label] = scores
    except Exception as err:
        row["error"] = f"{type(err).__name__}: {err}"[:300]
    return row


def jobs(parts: list[str]):
    if "scores" in parts:
        for name in DATASETS[::4]:
            for kind in ("linear", "forest"):
                yield delayed(score_pool)(name, kind)
    for name in DATASETS:
        if "clean" in parts:
            for kind in ("linear", "forest", "boosting"):
                yield delayed(run)("clean", name, kind, "clean")
        if "null" in parts:
            for kind in ("linear", "forest"):
                yield delayed(run)("null", name, kind, "random_structure")
        if "planted" in parts:
            for scenario in [*PLANTS, "routing", "claimed_score"]:
                if not ONLY or scenario in ONLY:
                    yield delayed(run)("planted", name, "forest", scenario)


def error_rates(rows: list[dict], alpha: float = 0.01, tolerance: float = 0.01) -> None:
    """False-alarm rate of the reference test when the units mean nothing."""
    rng = np.random.default_rng(0)
    print("\nReference test on units without meaning (two looks, alpha 0.01):")
    print(
        f"{'candidate':<16}{'reference':<16}{'trials':>8}{'p_any<=a':>10}{'medium':>8}{'high':>8}"
    )
    for cand, ref in (
        ("rows", "rows"),
        ("units_of_3", "rows"),
        ("units_of_2pct", "rows"),
        ("units_of_2pct", "units_of_2pct"),
        ("units_of_10pct", "units_of_10pct"),
    ):
        any_, medium, high, trials = 0, 0, 0, 0
        for row in rows:
            if cand not in row:
                continue
            c, r = np.asarray(row[cand]), np.asarray(row[ref])
            for _ in range(2000):
                # As in leak_check: one score against 5, then 3 against 15; p doubled
                pick = rng.choice(len(r), 15, replace=False)
                cands = rng.choice(len(c), 3, replace=False)
                if cand == ref:
                    cands = rng.choice(np.setdiff1d(np.arange(len(r)), pick), 3, replace=False)
                result = None
                for n_c, n_r in ((1, 5), (3, 15)):
                    refs = r[pick[:n_r]]
                    sd = max(refs.std(ddof=1), 1.0 / row["n_rows"]) * np.sqrt(1 / n_c + 1 / n_r)
                    inflation = refs.mean() - c[cands[:n_c]].mean()
                    p_any = min(1.0, 2 * stats.t.sf(inflation / sd, n_r - 1))
                    p_mat = min(1.0, 2 * stats.t.sf((inflation - tolerance) / sd, n_r - 1))
                    result = (p_any, p_mat, inflation)
                    if p_mat <= alpha or inflation < tolerance:
                        break
                p_any, p_mat, inflation = result
                trials += 1
                any_ += p_any <= alpha
                high += p_mat <= alpha
                medium += (p_any <= alpha) and (inflation >= tolerance) and not (p_mat <= alpha)
        if trials:
            print(
                f"{cand:<16}{ref:<16}{trials:>8}{any_ / trials:>10.4f}"
                f"{medium / trials:>8.4f}{high / trials:>8.4f}"
            )


def summary(out: Path) -> None:
    rows = [json.loads(line) for f in sorted(out.glob("*.jsonl")) for line in f.open()]
    errors = [r for r in rows if "error" in r]
    print(f"{len(rows)} runs, {len(errors)} errors")
    for r in errors:
        print(
            "  error:", r["part"], r["dataset"], r.get("model"), r.get("scenario"), r["error"][:120]
        )
    rows = [r for r in rows if "error" not in r]
    for part in ("clean", "null"):
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        print(
            f"\n{part}: {len(sel)} runs on {len({r['dataset'] for r in sel})} datasets, "
            f"median {np.median([r['seconds'] for r in sel]):.0f} s"
        )
        counts: dict = {}
        for r in sel:
            for f in r["findings"]:
                counts.setdefault((f["check"], f["severity"]), []).append(r)
        for (check, severity), hit in sorted(counts.items()):
            names = sorted({r["dataset"] for r in hit})
            print(f"  {check:<16}{severity:<7}{len(hit):>4} runs  {', '.join(names)}")
        for severity in ("high", "medium"):
            n_runs = sum(any(f["severity"] == severity for f in r["findings"]) for r in sel)
            print(f"  runs with a {severity} finding: {n_runs} of {len(sel)}")
    planted = [r for r in rows if r["part"] == "planted"]
    if planted:
        material = 0.03
        print(
            "\nplanted leaks. material: the plant raises the score by at least "
            f"{material} (measured with knowledge of the plant; routing: always)."
        )
        cols = f"{'high':>6}{'medium':>7}{'low':>5}{'none':>5}"
        head = f"  {'scenario':<24}{'runs':>5}{'material':>9}{cols}"
        print(head + "   | not material:" + f"{'runs':>5}{cols}")
        totals = np.zeros(10, dtype=int)
        for scenario in dict.fromkeys(r["scenario"] for r in planted):
            sel = [r for r in planted if r["scenario"] == scenario]
            big = [r for r in sel if r.get("true_inflation", 1.0) >= material]
            small = [r for r in sel if r.get("true_inflation", 1.0) < material]
            counts = []
            for part in (big, small):
                counts += [len(part)] + [
                    sum(r["found"] == k for r in part) for k in ("high", "medium", "low", None)
                ]
            totals += np.array(counts)
            print(
                f"  {scenario:<24}{len(sel):>5}{counts[0]:>9}{counts[1]:>6}{counts[2]:>7}"
                f"{counts[3]:>5}{counts[4]:>5}   |              {counts[5]:>5}{counts[6]:>6}"
                f"{counts[7]:>7}{counts[8]:>5}{counts[9]:>5}"
            )
        print(
            f"  {'all':<24}{len(planted):>5}{totals[0]:>9}{totals[1]:>6}{totals[2]:>7}"
            f"{totals[3]:>5}{totals[4]:>5}   |              {totals[5]:>5}{totals[6]:>6}"
            f"{totals[7]:>7}{totals[8]:>5}{totals[9]:>5}"
        )
        for r in planted:
            if r.get("true_inflation", 1.0) >= material and r["found"] not in ("high", "medium"):
                hit = [f for f in r["findings"] if f["check"] == r["expected"]]
                print(
                    f"  missed: {r['scenario']} {r['dataset']} {r['model']} "
                    f"(true inflation {r.get('true_inflation', float('nan')):.3f})",
                    hit[0]["summary"][:120] if hit else "not reported",
                )
        wrong = {}
        for r in planted:
            for f in r["findings"]:
                if f["check"] != r["expected"] and f["severity"] in ("high", "medium"):
                    wrong.setdefault((r["scenario"], f["check"], f["severity"]), []).append(r)
        print("  other medium/high findings in planted runs (scenario, check, severity: runs):")
        for key, hit in sorted(wrong.items()):
            print("   ", *key, len(hit))
    pools = [r for r in rows if r["part"] == "scores"]
    if pools:
        error_rates(pools)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    if "--summary" in sys.argv:
        summary(out_dir)
        sys.exit()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    parts = sys.argv[3:] or ["clean", "null", "planted", "scores"]
    for name in DATASETS:  # download once, before the workers start
        try:
            load(name)
        except Exception as err:
            print("cannot load", name, err, flush=True)
    target = out_dir / ("-".join(parts) + ".jsonl")
    with target.open("w") as handle:
        for result in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(jobs(parts)):
            handle.write(json.dumps(result, default=float) + "\n")
            handle.flush()
