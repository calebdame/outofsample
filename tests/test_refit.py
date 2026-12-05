"""Refitting an estimator must not leak fitted state from an earlier fit."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSPUClassifier,
    OOSTransformer,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def _frame(n=120, seed=0, id_offset=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n) + id_offset, "feat1": rng.randn(n), "feat2": rng.randn(n)})
    y_reg = X["feat1"].to_numpy() * 2 + rng.randn(n) * (0.2 + np.abs(X["feat2"].to_numpy()))
    y_clf = (X["feat1"] + 0.5 * rng.randn(n) > 0).astype(int).to_numpy()
    return X, y_reg, y_clf


def test_conformal_mondrian_refits_residual_predictor():
    """mondrian='difficulty' must not reuse a residual predictor from a prior fit."""
    X, y, _ = _frame()
    model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
    model.set_params(normalize=True).fit(X, y)
    stale = model.residual_predictor_

    X2, y2, _ = _frame(n=90, seed=1, id_offset=1000)
    model.set_params(normalize=False, mondrian="difficulty", mondrian_bins=2).fit(X2, y2)
    assert model.residual_predictor_ is not stale
    assert set(model.residual_predictor_.id_to_fold_) == set(X2["id"])


def test_conformal_drops_residual_predictor_when_disabled():
    X, y, _ = _frame()
    model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, normalize=True)
    model.fit(X, y)
    model.set_params(normalize=False).fit(X, y)
    assert not hasattr(model, "residual_predictor_")


def test_calibrated_best_method_not_stale():
    X, _, y = _frame()
    model = OOSCalibratedClassifier(
        LogisticRegression(), id_col="id", cv=3, random_state=0, calibration_method="auto"
    )
    model.fit(X, y)
    assert hasattr(model, "best_calibration_method_")
    model.set_params(calibration_method="platt").fit(X, y)
    assert not hasattr(model, "best_calibration_method_")


def test_feature_names_follow_latest_fit():
    X, _, y = _frame()
    model = OOSClassifier(LogisticRegression(), id_col=0, cv=3, random_state=0)
    model.fit(X, y)
    assert list(model.feature_names_in_) == ["feat1", "feat2"]
    model.fit(X.to_numpy(), y)
    # ndarray input has no feature names (sklearn convention); the old names are dropped
    assert not hasattr(model, "feature_names_in_")


def test_transformer_feature_names_follow_latest_fit():
    X, _, y = _frame()
    oos = OOSTransformer(StandardScaler(), id_col=0, cv=3, random_state=0)
    oos.fit(X, y)
    oos.fit(X.to_numpy(), y)
    assert not hasattr(oos, "feature_names_in_")


def test_pu_method_switch_drops_stale_backend_state():
    X, _, y = _frame(n=200)
    s = y * (np.random.RandomState(0).rand(len(y)) < 0.5)
    model = OOSPUClassifier(LogisticRegression(), id_col="id", cv=3, random_state=0)
    model.set_params(method="weighted").fit(X, s)
    assert hasattr(model, "propensity_estimator_")
    model.set_params(method="bagging", n_bags=5).fit(X, s)
    assert not hasattr(model, "propensity_estimator_")
    model.set_params(method="elkan-noto").fit(X, s)
    assert not hasattr(model, "_bag_models_")


def test_params_survive_refit():
    """Clearing fitted state must leave constructor parameters intact."""
    X, y, _ = _frame()
    model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, alpha=0.2)
    params = model.get_params()
    model.fit(X, y).fit(X, y)
    assert model.get_params() == params
