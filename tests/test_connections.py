"""The newer features work together: repeats, new rows, time folds, searches and row checks."""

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
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSRepeated,
    OOSSearch,
    OOSStackingClassifier,
    TimeFolds,
    suspicious_rows,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


@pytest.fixture(scope="module")
def data():
    """Features, a time column, a target, and 25 rows whose target is wrong."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(500, 3), columns=list("abc"))
    signal = (2 * X["a"] + X["b"] + 0.5 * rng.randn(500)).to_numpy()
    return X, signal, rng.choice(500, 25, replace=False)


LR = LogisticRegression()
TIME = TimeFolds("t", n_splits=5)
PIPE = OOSPipeline([("scale", StandardScaler()), ("lr", LR)])
CLASSIFIERS = {
    "average": OOSClassifier(LR, new_rows="average"),
    "repeated": OOSRepeated(LR, 3),
    "repeated_calibrated": OOSRepeated(OOSCalibratedClassifier(LR), 3),
    "repeated_pipeline": OOSRepeated(PIPE, 3),
    "search": OOSSearch(LR, {"C": [0.1, 1.0]}),
    "time_pipeline": OOSPipeline([("scale", StandardScaler()), ("lr", LR)], cv=TIME),
    "time_stacking": OOSStackingClassifier([("lr", LR)], cv=TIME),
    "time_search": OOSSearch(LR, {"C": [0.1, 1.0]}, cv=TIME),
}
REGRESSORS = {
    "average": OOSRegressor(LinearRegression(), new_rows="average"),
    "repeated": OOSRepeated(LinearRegression(), 3),
    "cv_plus": OOSConformalRegressor(
        LinearRegression(), interval_method="cv_plus", new_rows="average"
    ),
    "time": OOSRegressor(LinearRegression(), cv=TIME),
}


def _frame(X, name, ids):
    X = X.assign(t=np.arange(len(X))) if name.startswith("time") else X
    return X.assign(id=np.arange(len(X))) if ids else X


class TestSuspiciousRows:
    @pytest.mark.parametrize("ids", [True, False])
    @pytest.mark.parametrize("name", CLASSIFIERS)
    def test_wrong_labels(self, data, name, ids):
        X, signal, wrong = data
        y = (signal > 0).astype(int)
        y[wrong] = 1 - y[wrong]
        frame = _frame(X, name, ids)
        model = CLASSIFIERS[name].set_params(id_col="id" if ids else None, random_state=0)
        table = suspicious_rows(model.fit(frame, y), frame, y)
        self._check(table, name, wrong)

    @pytest.mark.parametrize("name", REGRESSORS)
    def test_wrong_targets(self, data, name):
        X, signal, wrong = data
        y = signal.copy()
        y[wrong] += 8
        frame = _frame(X, name, ids=True)
        model = REGRESSORS[name].set_params(random_state=0)
        self._check(suspicious_rows(model.fit(frame, y), frame, y), name, wrong)

    @staticmethod
    def _check(table, name, wrong):
        if name.startswith("time"):
            assert 0 < table.attrs["n_unscored"] <= 200
            scored = table.index[table["score"].notna()]
            wrong = np.intersect1d(wrong, scored)
        else:
            assert table.attrs["n_unscored"] == 0
        assert np.isin(table.index[: len(wrong)], wrong).mean() > 0.7

    @pytest.mark.parametrize(
        "model", [OOSRepeated(OOSPUClassifier(LR), 2), OOSPipeline([("pu", OOSPUClassifier(LR))])]
    )
    def test_positive_unlabeled_model_is_refused(self, data, model):
        X, signal, _wrong = data
        X, y = _frame(X, "", ids=True), (signal > 0).astype(int)
        with pytest.raises(ValueError, match="does not support positive-unlabeled"):
            suspicious_rows(model.fit(X, y), X, y)
