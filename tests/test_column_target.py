"""A target of shape (n, 1) gives the same result as the flat target."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import DataConversionWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSRegressor,
    OOSStackingClassifier,
    OOSStackingRegressor,
)

N = 120
K = {"cv": 3, "random_state": 0}


def _cqr():
    return OOSConformalQuantileRegressor(
        lower_estimator=LinearRegression(), upper_estimator=LinearRegression(), **K
    )


CLASSIFIERS = {
    "classifier": (lambda: OOSClassifier(LogisticRegression(), **K), "predict_proba"),
    "calibrated": (lambda: OOSCalibratedClassifier(LogisticRegression(), **K), "predict_proba"),
    "conformal": (lambda: OOSConformalClassifier(LogisticRegression(), **K), "predict_set"),
    "stacking": (
        lambda: OOSStackingClassifier([("lr", LogisticRegression())], **K),
        "predict_proba",
    ),
    "pipeline": (
        lambda: OOSPipeline([("s", StandardScaler()), ("lr", LogisticRegression())], **K),
        "predict_proba",
    ),
}
REGRESSORS = {
    "regressor": (lambda: OOSRegressor(LinearRegression(), **K), "predict"),
    "conformal": (lambda: OOSConformalRegressor(LinearRegression(), **K), "predict_interval"),
    "normalized": (
        lambda: OOSConformalRegressor(LinearRegression(), normalize=True, **K),
        "predict_interval",
    ),
    "cv_plus": (
        lambda: OOSConformalRegressor(LinearRegression(), interval_method="cv_plus", **K),
        "predict_interval",
    ),
    "cqr": (_cqr, "predict_interval"),
    "stacking": (lambda: OOSStackingRegressor([("lr", LinearRegression())], **K), "predict"),
    "pipeline": (
        lambda: OOSPipeline([("s", StandardScaler()), ("cf", REGRESSORS["conformal"][0]())], **K),
        "predict_interval",
    ),
}
CASES = [("clf", k) for k in CLASSIFIERS] + [("reg", k) for k in REGRESSORS]


def _data(task):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(N, 3), columns=list("abc"))
    signal = X["a"].to_numpy() + rng.randn(N)
    X["id"] = np.arange(N)
    return X, (signal > 0.4).astype(int) if task == "clf" else signal


def _make(task, name):
    return (CLASSIFIERS if task == "clf" else REGRESSORS)[name]


@pytest.mark.parametrize(("task", "name"), CASES)
def test_same_result_as_flat_target(task, name):
    column = ("array", "frame")[CASES.index((task, name)) % 2]
    X, y = _data(task)
    make, method = _make(task, name)
    y2 = y[:, None] if column == "array" else pd.DataFrame({"y": y})
    with pytest.warns(DataConversionWarning, match="column-vector y"):
        model = make().fit(X, y2)
    np.testing.assert_allclose(getattr(model, method)(X), getattr(make().fit(X, y), method)(X))


@pytest.mark.parametrize("name", ["conformal", "cqr"])
def test_coverage_of_a_column_target(name):
    X, y = _data("reg")
    model = REGRESSORS[name][0]().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataConversionWarning)
        assert model.coverage(X, y[:, None]) == model.coverage(X, y)
        if name == "conformal":
            pd.testing.assert_frame_equal(
                model.coverage_curve(X, y[:, None]), model.coverage_curve(X, y)
            )
            pd.testing.assert_frame_equal(
                model.conditional_coverage(X, y[:, None]), model.conditional_coverage(X, y)
            )


def test_refresh_accepts_a_column_target():
    X, y = _data("reg")
    model = OOSRegressor(LinearRegression(), **K).fit(X.iloc[:90], y[:90])
    with pytest.warns(DataConversionWarning):
        model.refresh(X, y[:, None])
    assert model.predict(X).shape == (N,)


@pytest.mark.parametrize(
    ("task", "name"),
    [
        ("clf", "calibrated"),
        ("clf", "conformal"),
        ("clf", "stacking"),
        ("reg", "conformal"),
        ("reg", "cqr"),
    ],
)
def test_several_targets_are_refused(task, name):
    X, y = _data(task)
    with pytest.raises(ValueError, match="single-output targets only"):
        _make(task, name)[0]().fit(X, np.column_stack([y, y]))


def test_base_wrapper_keeps_several_targets():
    X, y = _data("reg")
    model = OOSRegressor(LinearRegression(), **K).fit(X, np.column_stack([y, -y]))
    assert model.predict(X).shape == (N, 2)
