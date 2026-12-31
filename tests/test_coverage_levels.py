"""Coverage of every interval and set method, from both sides.

Too much coverage is a fault too: it shows margins that are wider than needed,
or training rows that were predicted by models that had seen them.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSRegressor,
    OOSStackingClassifier,
    OOSStackingRegressor,
)
from outofsample._intervals import conformal_quantile

ALPHA = 0.2
SEEDS = 5


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def _regression(seed, n=500, first_id=0):
    """The noise depends on x0, and ``part`` has three values."""
    rng = np.random.RandomState(1000 * seed + first_id % 997)
    X = pd.DataFrame(rng.uniform(-1, 1, (n, 2)), columns=["x0", "x1"])
    X.insert(0, "id", np.arange(first_id, first_id + n))
    X["part"] = rng.randint(0, 3, n)
    return X, (X["x0"] + X["x1"]).to_numpy() + (0.3 + X["x0"].abs()) * rng.randn(n)


TREE = DecisionTreeRegressor(random_state=0)  # knows its training rows by heart
METHODS = {
    "cross": {},
    "sub-folds": {"conformal_cv": 5},
    "normalize": {"normalize": True},
    "asymmetric": {"normalize": True, "symmetric": False},
    "mondrian column": {"mondrian": "part"},
    "mondrian difficulty": {"mondrian": "difficulty", "mondrian_bins": 3},
}


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("estimator", [LinearRegression(), TREE], ids=["linear", "tree"])
def test_regression_intervals(method, estimator):
    known, new = [], []
    for seed in range(SEEDS):
        model = OOSConformalRegressor(
            estimator, alpha=ALPHA, random_state=seed, **METHODS[method]
        ).fit(*_regression(seed))
        known.append(model.coverage(*_regression(seed)))
        new.append(model.coverage(*_regression(seed, n=1000, first_id=10_000)))
    assert np.mean(known) == pytest.approx(1 - ALPHA, abs=0.025)
    # The general models have 25% more rows than the fold models, and err a bit less.
    # With one scale per side that adds up twice
    slack = 0.06 if method == "asymmetric" else 0.035
    assert np.mean(new) == pytest.approx(1 - ALPHA, abs=slack)


def test_mondrian_bins_and_cv_plus():
    """Each part of the data has its own margin; CV+ covers new rows, too."""
    per_part, plus = [], []
    for seed in range(SEEDS):
        X, y = _regression(seed)
        X_new, y_new = _regression(seed, n=1000, first_id=10_000)
        y, y_new = y * (1 + 3 * X["part"]), y_new * (1 + 3 * X_new["part"])
        model = OOSConformalRegressor(
            LinearRegression(), alpha=ALPHA, random_state=seed, mondrian="part"
        ).fit(X, y)
        per_part.append(model.conditional_coverage(X_new, y_new, by="part")["coverage"])
        model = OOSConformalRegressor(
            RandomForestRegressor(20, random_state=0),
            alpha=ALPHA,
            random_state=seed,
            interval_method="cv_plus",
        ).fit(X, y)
        plus.append(model.coverage(X_new, y_new))
    np.testing.assert_allclose(np.mean(per_part, axis=0), 1 - ALPHA, atol=0.05)
    assert np.mean(plus) == pytest.approx(1 - ALPHA, abs=0.05)


def test_quantile_regression():
    known, new = [], []
    for seed in range(SEEDS):
        model = OOSConformalQuantileRegressor(
            QuantileRegressor(alpha=0, solver="highs"), alpha=ALPHA, random_state=seed
        ).fit(*_regression(seed, n=300))
        known.append(model.coverage(*_regression(seed, n=300)))
        new.append(model.coverage(*_regression(seed, n=1000, first_id=10_000)))
    assert np.mean(known) == pytest.approx(1 - ALPHA, abs=0.025)
    assert np.mean(new) == pytest.approx(1 - ALPHA, abs=0.035)


@pytest.mark.parametrize("method", ["lac", "aps", "raps"])
def test_prediction_sets(method):
    known, new = [], []
    for seed in range(SEEDS):
        rng = np.random.RandomState(seed)
        X = pd.DataFrame(rng.randn(1500, 3)).rename(columns=str)
        y = (X.to_numpy() + 1.5 * rng.randn(1500, 3)).argmax(axis=1)
        X.insert(0, "id", np.arange(1500))
        model = OOSConformalClassifier(
            LogisticRegression(),
            alpha=ALPHA,
            method=method,
            randomized=method != "lac",
            allow_empty=True,
            random_state=seed,
        ).fit(X[:500], y[:500])
        known.append(model.coverage(X[:500], y[:500]))
        new.append(model.coverage(X[500:], y[500:]))
    assert np.mean(known) == pytest.approx(1 - ALPHA, abs=0.025)
    assert np.mean(new) == pytest.approx(1 - ALPHA, abs=0.035)


@pytest.mark.parametrize("alpha", [ALPHA, 0.35])
def test_mondrian_margin_excludes_the_own_fold(alpha):
    X, y = _regression(0)
    model = OOSConformalRegressor(
        LinearRegression(), alpha=ALPHA, random_state=0, mondrian="part"
    ).fit(X, y)
    scored = np.concatenate(model.oos_regressor_.oos_index_)
    folds, part = model._score_fold_indices_, X["part"].to_numpy()[scored]
    half_width = np.diff(model.predict_interval(X, alpha=alpha), axis=1)[scored, 0] / 2
    for fold in range(5):
        for value in range(3):
            others = model.conformal_scores_[(folds != fold) & (part == value)]
            here = half_width[(folds == fold) & (part == value)]
            np.testing.assert_allclose(here, conformal_quantile(others, alpha))


def _data_for(cls):
    X, y = _regression(0, n=200)
    return X, y if "Regressor" in cls.__name__ else (y > 0).astype(int)


@pytest.mark.parametrize(
    ("cls", "inner"),
    [
        (OOSClassifier, None),
        (OOSRegressor, None),
        (OOSCalibratedClassifier, "oos_classifier_"),
        (OOSConformalClassifier, "oos_classifier_"),
        (OOSConformalRegressor, "oos_regressor_"),
    ],
)
def test_general_model_is_trained_on_all_rows(cls, inner):
    """A fully grown tree repeats the targets of all rows it was trained on."""
    X, y = _data_for(cls)
    regression = "Regressor" in cls.__name__
    tree = TREE if regression else DecisionTreeClassifier(random_state=0)
    model = cls(tree, random_state=0).fit(X, y)
    base = model if inner is None else getattr(model, inner)
    features = X.drop(columns="id")
    np.testing.assert_allclose(base.general_model_.predict(features), y)
    for fold, fold_model in enumerate(base.models_):
        held_out = base.oos_index_[fold]
        rest = np.setdiff1d(np.arange(len(y)), held_out)
        np.testing.assert_allclose(fold_model.predict(features.iloc[rest]), y[rest])
        assert not np.allclose(fold_model.predict(features.iloc[held_out]), y[held_out])


@pytest.mark.parametrize("cls", [OOSStackingClassifier, OOSStackingRegressor])
def test_general_base_models_of_a_stack(cls):
    X, y = _data_for(cls)
    tree = TREE if cls is OOSStackingRegressor else DecisionTreeClassifier(random_state=0)
    model = cls([("tree", tree)], random_state=0).fit(X, y)
    np.testing.assert_allclose(model.base_general_models_[0].predict(X.drop(columns="id")), y)
