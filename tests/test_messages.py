"""Errors that name the problem and the way out."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSRegressor,
    OOSStackingClassifier,
)


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(120, 2), columns=["a", "b"]).assign(
        id=np.arange(120), g=np.arange(120) // 3
    )
    return X, (X["a"] + rng.randn(120) > 0).astype(int)


@pytest.mark.parametrize("cls", [OOSClassifier, OOSRegressor, OOSCalibratedClassifier])
def test_estimator_is_missing(cls, data):
    with pytest.raises(TypeError, match="estimator is missing"):
        cls().fit(*data)


def test_several_group_columns(data):
    with pytest.raises(TypeError, match=r"name of one column, got \['g', 'a'\]. Combine"):
        OOSClassifier(LogisticRegression(), group_col=["g", "a"]).fit(*data)


@pytest.mark.parametrize("cv", [GroupKFold(3), LeaveOneGroupOut()])
def test_group_splitter_without_group_column(cv, data):
    for model in [
        OOSClassifier(LogisticRegression(), cv=cv),
        OOSStackingClassifier([("a", LogisticRegression())], cv=cv),
    ]:
        with pytest.raises(ValueError, match=f"cv={type(cv).__name__} needs groups.*group_col="):
            model.fit(*data)


def test_other_errors_of_a_splitter_are_kept(data):
    class Broken:
        def split(self, X, y=None, groups=None):
            raise ValueError("own message")

        def get_n_splits(self, X=None, y=None, groups=None):
            return 3

    with pytest.raises(ValueError, match="own message"):
        OOSClassifier(LogisticRegression(), cv=Broken()).fit(*data)


def test_polars_frame(data, monkeypatch):
    module = types.ModuleType("polars.dataframe.frame")
    frame = type("DataFrame", (), {"__module__": module.__name__})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(TypeError, match=r"Polars input is not supported. Use X.to_pandas\(\)"):
        OOSClassifier(LogisticRegression()).fit(frame(), data[1])


def test_no_rows(data):
    X, y = data
    model = OOSClassifier(LogisticRegression()).fit(X, y)
    with pytest.raises(ValueError, match="X has no rows"):
        model.predict(X.iloc[:0])


class TestConditionalCoverageBy:
    """Any variable can be checked, not only the features of the model."""

    @pytest.fixture
    def model(self, data):
        X, _y = data
        return OOSConformalRegressor(LinearRegression(), random_state=0).fit(X[["id", "a"]], X["b"])

    def test_column_that_is_not_a_feature(self, data, model):
        X = data[0].assign(region=np.where(data[0]["g"] % 2, "north", "south"))[
            ["id", "a", "region"]
        ]
        y = data[0]["b"]
        table = model.conditional_coverage(X, y, by="region")
        assert table["bin"].tolist() == ["north", "south"]
        for region, row in zip(["north", "south"], table.itertuples(), strict=True):
            part = X["region"] == region
            assert row.n == part.sum()
            assert row.coverage == model.coverage(X.loc[part, ["id", "a"]], y[part])
        by_values = model.conditional_coverage(X[["id", "a"]], y, by=X["region"])
        pd.testing.assert_frame_equal(by_values, table)

    def test_wrong_length(self, data, model):
        X = data[0][["id", "a"]]
        with pytest.raises(ValueError, match="one value per row"):
            model.conditional_coverage(X, data[0]["b"], by=np.zeros(5))

    def test_unknown_column(self, data, model):
        with pytest.raises(ValueError, match="'nope' not found"):
            model.conditional_coverage(data[0][["id", "a"]], data[0]["b"], by="nope")
