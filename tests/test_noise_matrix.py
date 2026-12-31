"""Every wrapper on pure noise, for every ID type, with and without groups.

The target is independent of the features, so an honest score is at chance
level. A fully grown decision tree scores close to perfect as soon as a
training row is predicted by a model that saw it (or a near copy of it), so
any routing mistake shows up as a high score.
"""

import datetime
import uuid
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    OOSStackingRegressor,
    OOSThresholdClassifier,
    OOSTransformer,
    routing_report,
)

N = 240
GROUP_SIZE = 4


def _days(n):
    return pd.date_range("2020-01-01", periods=n, freq="D")


ID_TYPES = {
    "int": lambda n: np.arange(n),
    "large_int": lambda n: 1_800_000_000_000_000_000 + np.arange(n),
    "str": lambda n: np.array([f"r{i}" for i in range(n)], dtype=object),
    "datetime_ns": lambda n: _days(n).to_numpy().astype("datetime64[ns]"),
    "datetime_ns_exact": lambda n: np.datetime64(1, "ns") + np.arange(n),
    "datetime_us": lambda n: _days(n).to_numpy().astype("datetime64[us]"),
    "datetime_D": lambda n: _days(n).to_numpy().astype("datetime64[D]"),
    "date": lambda n: np.array([d.date() for d in _days(n)], dtype=object),
    "tz_aware": lambda n: _days(n).tz_localize("America/New_York"),
    "uuid": lambda n: np.array([uuid.UUID(int=i * 7919) for i in range(n)], dtype=object),
}


def _tree():
    return DecisionTreeClassifier(random_state=0)


def _tree_reg():
    return DecisionTreeRegressor(random_state=0)


def _positive_score(model, X):
    return model.predict_proba(X)[:, 1]


def _interval_centre(model, X):
    return model.predict_interval(X).mean(axis=1)


# name -> (constructor, score of the positive class)
WRAPPERS = {
    "classifier": (lambda **k: OOSClassifier(_tree(), **k), _positive_score),
    "regressor": (lambda **k: OOSRegressor(_tree_reg(), **k), lambda m, X: m.predict(X)),
    "calibrated": (
        lambda **k: OOSCalibratedClassifier(_tree(), calibration_method="isotonic", **k),
        _positive_score,
    ),
    "calibrated_sub_folds": (
        lambda **k: OOSCalibratedClassifier(
            _tree(), calibration_method="isotonic", calibration_cv=3, **k
        ),
        _positive_score,
    ),
    "conformal_classifier": (
        lambda **k: OOSConformalClassifier(_tree(), **k),
        _positive_score,
    ),
    "conformal_regressor": (lambda **k: OOSConformalRegressor(_tree_reg(), **k), _interval_centre),
    "cv_plus": (
        lambda **k: OOSConformalRegressor(_tree_reg(), interval_method="cv_plus", **k),
        _interval_centre,
    ),
    "cqr": (
        lambda **k: OOSConformalQuantileRegressor(
            lower_estimator=_tree_reg(), upper_estimator=_tree_reg(), **k
        ),
        _interval_centre,
    ),
    "pu_elkan_noto": (
        lambda **k: OOSPUClassifier(_tree(), calibration_method=None, **k),
        _positive_score,
    ),
    "pu_weighted": (
        lambda **k: OOSPUClassifier(_tree(), method="weighted", calibration_method=None, **k),
        _positive_score,
    ),
    "pu_bagging": (
        lambda **k: OOSPUClassifier(_tree(), method="bagging", **k),
        _positive_score,
    ),
    "stacking_classifier": (
        lambda **k: OOSStackingClassifier([("t", _tree())], LogisticRegression(), **k),
        _positive_score,
    ),
    "stacking_regressor": (
        lambda **k: OOSStackingRegressor([("t", _tree_reg())], **k),
        lambda m, X: m.predict(X),
    ),
    "pipeline": (
        lambda **k: OOSPipeline([("s", StandardScaler()), ("t", _tree())], **k),
        _positive_score,
    ),
    "threshold": (
        lambda **k: OOSThresholdClassifier(_tree(), n_resamples=20, **k),
        lambda m, X: (m.predict(X) == 1).astype(float),
    ),
}


ID_TYPE_WRAPPERS = ("classifier", "calibrated_sub_folds", "pu_bagging")


def noise_data(id_type, grouped, seed=0):
    """Noise frame; grouped rows are near copies that share their label."""
    rng = np.random.RandomState(seed)
    size = GROUP_SIZE if grouped else 1
    base = rng.randn(N // size, 4)
    X = pd.DataFrame(np.repeat(base, size, axis=0), columns=list("abcd"))
    y = np.repeat(rng.permutation(np.arange(N // size) % 2), size)
    if grouped:
        X += 1e-3 * rng.randn(*X.shape)
        X["grp"] = np.repeat([f"g{i}" for i in range(N // size)], size)
    X["id"] = ID_TYPES[id_type](N)
    return X, y


# All wrappers find their rows with the same code, so every ID type runs with one
# wrapper of each kind of map (folds, sub-folds, bags), and every wrapper with the
# type that failed in 1.1.0
CASES = [
    *((wrapper, "datetime_ns") for wrapper in WRAPPERS),
    *((wrapper, t) for t in ID_TYPES if t != "datetime_ns" for wrapper in ID_TYPE_WRAPPERS),
]


@pytest.mark.parametrize("grouped", [False, True], ids=["plain", "grouped"])
@pytest.mark.parametrize(("wrapper", "id_type"), CASES)
def test_training_rows_are_scored_out_of_sample(wrapper, id_type, grouped):
    from sklearn.metrics import roc_auc_score

    make, score = WRAPPERS[wrapper]
    X, y = noise_data(id_type, grouped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = make(id_col="id", cv=5, random_state=0, group_col="grp" if grouped else None)
        model.fit(X, y)
        auc = roc_auc_score(y, score(model, X))
    assert model.last_routing_["n_general"] == 0
    assert routing_report(model, X)["n_general"] == 0
    # 60 groups: the standard error of the AUC is about 0.075
    assert auc < (0.75 if grouped else 0.65)


@pytest.mark.parametrize("id_type", ID_TYPES)
def test_transformer_routes_training_rows(id_type):
    X, _y = noise_data(id_type, grouped=False)
    model = OOSTransformer(StandardScaler(), id_col="id", cv=5, random_state=0).fit(X)
    np.testing.assert_allclose(model.transform(X), model._oos_transforms_)
    assert model.last_routing_["n_general"] == 0


def test_matrix_covers_the_datetime_container_types():
    X, _y = noise_data("tz_aware", grouped=False)
    assert isinstance(X["id"].dtype, pd.DatetimeTZDtype)
    X, _y = noise_data("date", grouped=False)
    assert isinstance(X["id"].iloc[0], datetime.date)
