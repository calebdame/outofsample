"""Calibration and conformal sub-folds keep repeated IDs and groups together."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsRegressor

from outofsample import OOSCalibratedClassifier, OOSConformalRegressor

SIZE = 6


def _noise(unit, seed, n_units=100):
    """``SIZE`` rows per unit with equal features and labels."""
    rng = np.random.RandomState(seed)
    code = np.repeat(np.arange(n_units), SIZE)
    X = pd.DataFrame(rng.randn(n_units, 3)[code], columns=list("abc"))
    X["id"] = code if unit == "id" else np.arange(len(code))
    if unit == "group":
        X["grp"] = [f"g{c}" for c in code]
    return X, code, rng


def _fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.fit(X, y)


@pytest.mark.parametrize("unit", ["id", "group"])
@pytest.mark.parametrize("calibration_cv", ["cross", 2, 5, "hybrid"])
def test_calibrated_noise_at_chance(calibration_cv, unit):
    aucs = []
    for seed in range(8):
        X, code, rng = _noise(unit, seed)
        y = rng.permutation(np.arange(100) % 2)[code]
        model = OOSCalibratedClassifier(
            LogisticRegression(),
            calibration_method="isotonic",
            calibration_cv=calibration_cv,
            group_col="grp" if unit == "group" else None,
            random_state=seed,
        )
        aucs.append(roc_auc_score(y, _fit(model, X, y).predict_proba(X)[:, 1]))
    assert np.mean(aucs) < 0.53


@pytest.mark.parametrize("unit", ["id", "group"])
def test_no_unit_in_two_sub_folds(unit):
    X, code, rng = _noise(unit, 0)
    y = rng.randn(100)[code]
    model = OOSConformalRegressor(
        KNeighborsRegressor(5),
        conformal_cv=3,
        group_col="grp" if unit == "group" else None,
        random_state=0,
    )
    _fit(model, X, y)
    row_of_position = np.concatenate(model.oos_regressor_.oos_index_)
    sub_folds = {}
    for fold, parts in enumerate(model._fold_quantile_data_):
        for sub_fold, (_quantile, positions) in enumerate(parts):
            for position in positions:
                unit_folds = sub_folds.setdefault(code[row_of_position[position]], set())
                unit_folds.add((fold, sub_fold))
    assert len(sub_folds) == 100
    assert all(len(s) == 1 for s in sub_folds.values())


def test_conformal_coverage_with_repeated_ids():
    coverage = []
    for seed in range(10):
        X, code, rng = _noise("id", seed, n_units=200)
        y = rng.standard_normal(200)[code]
        model = OOSConformalRegressor(
            KNeighborsRegressor(5), conformal_cv=5, alpha=0.2, random_state=seed
        )
        coverage.append(_fit(model, X, y).coverage(X, y))
    assert 0.76 < np.mean(coverage) < 0.84


def test_too_few_units_use_the_other_folds():
    # 10 IDs in 5 folds: two IDs per fold cannot fill three sub-folds
    X, code, _rng = _noise("id", 0, n_units=10)
    y = (np.arange(10) % 2)[code]
    model = OOSCalibratedClassifier(LogisticRegression(), calibration_cv=3, random_state=0)
    probs = _fit(model, X, y).predict_proba(X)
    assert [len(sub) for sub in model._fold_cal_data_] == [1] * 5
    assert np.isfinite(probs).all()
