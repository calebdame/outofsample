"""Fit every wrapper and save it; run with an earlier outofsample on the path.

Usage: ``PYTHONPATH=<dir with outofsample 1.1.0> python legacy_models.py <out_dir>``.
``test_legacy_models.py`` loads the result with the current version.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

import outofsample as oos

N = 90
_DAYS = pd.date_range("2020-01-01", periods=N, freq="D")
IDS = {
    "int": np.arange(N),
    "str": np.array([f"r{i}" for i in range(N)], dtype=object),
    "datetime_ns": _DAYS.to_numpy().astype("datetime64[ns]"),
    "datetime_us": _DAYS.to_numpy().astype("datetime64[us]"),
    "datetime_D": _DAYS.to_numpy().astype("datetime64[D]"),
    "aware": _DAYS.tz_localize("America/New_York"),
}
_COMMON = {"cv": 3, "random_state": 0}
_LINEAR = LinearRegression()


def _quantile_wrapper():
    return oos.OOSConformalQuantileRegressor(
        lower_estimator=_LINEAR, upper_estimator=_LINEAR, **_COMMON
    )


def _pu(**kwargs):
    return oos.OOSPUClassifier(LogisticRegression(), **_COMMON, **kwargs)


# name -> (constructor, continuous target?, prediction method)
MODELS = {
    "classifier": (lambda: oos.OOSClassifier(LogisticRegression(), **_COMMON), 0, "predict_proba"),
    "grouped": (
        lambda: oos.OOSClassifier(LogisticRegression(), group_col="grp", **_COMMON),
        0,
        "predict_proba",
    ),
    "regressor": (lambda: oos.OOSRegressor(_LINEAR, **_COMMON), 1, "predict"),
    "calibrated": (
        lambda: oos.OOSCalibratedClassifier(LogisticRegression(), **_COMMON),
        0,
        "predict_proba",
    ),
    "calibrated_cv": (
        lambda: oos.OOSCalibratedClassifier(
            LogisticRegression(), calibration_cv=2, calibration_method="isotonic", **_COMMON
        ),
        0,
        "predict_proba",
    ),
    "conformal": (lambda: oos.OOSConformalRegressor(_LINEAR, **_COMMON), 1, "predict_interval"),
    "conformal_cv": (
        lambda: oos.OOSConformalRegressor(_LINEAR, conformal_cv=2, **_COMMON),
        1,
        "predict_interval",
    ),
    "conformal_set": (
        lambda: oos.OOSConformalClassifier(LogisticRegression(), **_COMMON),
        0,
        "predict_set",
    ),
    "cqr": (_quantile_wrapper, 1, "predict_interval"),
    "pu": (_pu, 0, "predict_proba"),
    "pu_weighted": (lambda: _pu(method="weighted"), 0, "predict_proba"),
    "pu_bagging": (
        lambda: _pu(method="bagging", n_bags=5, bag_size=10),
        0,
        "predict_proba",
    ),
    "stacking": (
        lambda: oos.OOSStackingClassifier([("lr", LogisticRegression())], **_COMMON),
        0,
        "predict_proba",
    ),
    "pipeline": (
        lambda: oos.OOSPipeline(
            [("scale", StandardScaler()), ("lr", LogisticRegression())], **_COMMON
        ),
        0,
        "predict_proba",
    ),
    "pipeline_calibrated": (
        lambda: oos.OOSPipeline(
            [
                ("scale", StandardScaler()),
                ("lr", oos.OOSCalibratedClassifier(LogisticRegression())),
            ],
            **_COMMON,
        ),
        0,
        "predict_proba",
    ),
    "pipeline_conformal": (
        lambda: oos.OOSPipeline(
            [("scale", StandardScaler()), ("cf", oos.OOSConformalRegressor(_LINEAR))], **_COMMON
        ),
        1,
        "predict_interval",
    ),
    "pipeline_nested": (
        lambda: oos.OOSPipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(2, random_state=0)),
                ("lr", LogisticRegression()),
            ],
            nested=True,
            **_COMMON,
        ),
        0,
        "predict_proba",
    ),
}


# Every model with the ID type that 1.1.0 stored differently, and every ID type with
# one model per kind of ID map (folds, sub-folds, groups, bags, several steps). Only
# those models take every way to save
_KINDS = ("classifier", "grouped", "calibrated_cv", "pu_bagging", "pipeline_calibrated")
_FORMATS = ("joblib", "pickle", "skops")
CASES = [
    *(("datetime_ns", name, fmt) for name in _KINDS for fmt in _FORMATS),
    *(
        ("datetime_ns", name, _FORMATS[k % 3])
        for k, name in enumerate(m for m in MODELS if m not in _KINDS)
    ),
    *(
        (id_type, name, _FORMATS[(i + k) % 3])
        for i, id_type in enumerate(IDS)
        if id_type != "datetime_ns"
        for k, name in enumerate(_KINDS)
    ),
]

# Fitted with a mode that later versions do not have
HYBRID = {
    "calibrated": lambda: oos.OOSCalibratedClassifier(
        LogisticRegression(), calibration_cv="hybrid", **_COMMON
    ),
    "conformal": lambda: oos.OOSConformalRegressor(_LINEAR, conformal_cv="hybrid", **_COMMON),
}


def data(id_type, model_name):
    """Training frame and targets ``(X, y)`` for one saved model."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(N, 3), columns=list("abc"))
    signal = X["a"].to_numpy() + rng.randn(N)
    X["id"] = IDS[id_type]
    if model_name == "grouped":
        X["grp"] = np.repeat(np.arange(N // 3), 3)
    return X, signal if MODELS[model_name][1] else (signal > 0).astype(int)


def main(out_dir):
    formats = ["joblib", "pickle"]
    try:
        import skops  # noqa: F401

        formats.append("skops")
    except ImportError:
        pass
    warnings.simplefilter("ignore")
    for id_type, name in dict.fromkeys(case[:2] for case in CASES):
        make, _continuous, method = MODELS[name]
        X, y = data(id_type, name)
        model = make().fit(X, y)
        try:
            expected = getattr(model, method)(X)
        except ValueError:
            # 1.1.0 refused to score its own datetime64[ns] bagging model
            continue
        in_sample = model.last_routing_["n_general"]
        np.savez(out_dir / f"{id_type}-{name}.npz", pred=expected, in_sample=in_sample)
        for fmt in formats:
            if (id_type, name, fmt) not in CASES:
                continue
            target = out_dir / f"{id_type}-{name}-{fmt}"
            if fmt == "pickle":
                joblib.dump(model, target)
            else:
                oos.save_model(model, target, format=fmt)
    for name, make in HYBRID.items():
        model = make().fit(*data("int", name))
        for fmt in formats:
            target = out_dir / f"hybrid-{name}-{fmt}"
            if fmt == "pickle":
                joblib.dump(model, target)
            else:
                oos.save_model(model, target, format=fmt)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
