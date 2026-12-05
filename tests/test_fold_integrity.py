"""Warnings for fold structures that break out-of-sample routing."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from outofsample import OOSRegressor, OOSTransformer, predict_oos


def _frame(ids, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ids)
    X = pd.DataFrame({"id": ids, "feat1": rng.randn(n), "feat2": rng.randn(n)})
    y = X["feat1"].to_numpy() * 2 + rng.randn(n) * 0.3
    return X, y


def _leaky_ids(model):
    """IDs whose routed fold model saw a row with the same ID during training."""
    return [
        id_
        for id_, fold in model.id_to_fold_.items()
        if id_ in set(model.train_ids_[fold].tolist())
    ]


def _integrity_warnings(record):
    return [
        str(w.message)
        for w in record
        if "never held out" in str(w.message) or "routed to a fold model" in str(w.message)
    ]


class TestDuplicateIdsWithCustomSplitter:
    def test_raises_when_duplicates_are_split(self):
        X, y = _frame(np.repeat(np.arange(60), 2))
        model = OOSRegressor(
            DecisionTreeRegressor(random_state=0),
            id_col="id",
            cv=KFold(5, shuffle=True, random_state=0),
        )
        with pytest.raises(ValueError, match=r"routed to a fold model.*strict=False"):
            model.fit(X, y)

    def test_strict_false_warns_when_duplicates_are_split(self):
        X, y = _frame(np.repeat(np.arange(60), 2))
        model = OOSRegressor(
            DecisionTreeRegressor(random_state=0),
            id_col="id",
            cv=KFold(5, shuffle=True, random_state=0),
            strict=False,
        )
        with pytest.warns(UserWarning, match="routed to a fold model"):
            model.fit(X, y)
        assert _leaky_ids(model)  # the warning reflects real leakage

    def test_integer_cv_groups_duplicates(self):
        X, y = _frame(np.repeat(np.arange(60), 2))
        model = OOSRegressor(DecisionTreeRegressor(random_state=0), id_col="id", cv=5)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            model.fit(X, y)
        assert not _integrity_warnings(record)
        assert not _leaky_ids(model)

    def test_group_splitter_with_ids_as_groups_is_clean(self):
        ids = np.repeat(np.arange(60), 2)
        X, y = _frame(ids)
        model = OOSRegressor(LinearRegression(), id_col="id", cv=GroupKFold(4), group_col="grp")
        X["grp"] = ids
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            model.fit(X, y)
        assert not _integrity_warnings(record)


class TestPartialCoverageSplitter:
    def test_time_series_split_raises(self):
        X, y = _frame(np.arange(120))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=TimeSeriesSplit(3))
        with pytest.raises(ValueError, match="30 of 120 training rows are never held out"):
            model.fit(X, y)

    def test_time_series_split_warns_when_not_strict(self):
        X, y = _frame(np.arange(120))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=TimeSeriesSplit(3), strict=False)
        with pytest.warns(UserWarning, match="30 of 120 training rows are never held out"):
            model.fit(X, y)

    def test_transformer_time_series_split_raises(self):
        X, y = _frame(np.arange(120))
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=TimeSeriesSplit(3))
        with pytest.raises(ValueError, match="never held out"):
            oos.fit(X, y)

    @pytest.mark.parametrize("wrapper", ["calibrated", "conformal", "pipeline"])
    def test_composites_forward_strict(self, wrapper):
        from sklearn.linear_model import LogisticRegression

        from outofsample import OOSCalibratedClassifier, OOSConformalRegressor, OOSPipeline

        X, y = _frame(np.arange(120))
        cv = TimeSeriesSplit(3)
        if wrapper == "calibrated":
            y = (y > 0).astype(int)
            make = lambda strict: OOSCalibratedClassifier(  # noqa: E731
                LogisticRegression(), id_col="id", cv=cv, strict=strict
            )
        elif wrapper == "conformal":
            make = lambda strict: OOSConformalRegressor(  # noqa: E731
                LinearRegression(), id_col="id", cv=cv, strict=strict
            )
        else:
            make = lambda strict: OOSPipeline(  # noqa: E731
                [("s", StandardScaler()), ("r", LinearRegression())],
                id_col="id",
                cv=cv,
                strict=strict,
            )
        with pytest.raises(ValueError, match="never held out"):
            make(True).fit(X, y)
        with pytest.warns(UserWarning, match="never held out"):
            if wrapper == "pipeline":
                # Rows never held out leave NaN features for the final step
                with pytest.raises(ValueError, match="NaN"):
                    make(False).fit(X, y)
            else:
                make(False).fit(X, y)

    def test_predict_oos_returns_held_out_rows_with_ids(self):
        X, y = _frame(np.arange(120))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = predict_oos(
                LinearRegression(), X, y, id_col="id", cv=TimeSeriesSplit(3), strict=False
            )
        assert len(res["predictions"]) == 90
        np.testing.assert_array_equal(res["ids"], np.arange(30, 120))


class TestIntegerCvIsClean:
    @pytest.mark.parametrize("cv", [3, 5])
    def test_no_integrity_warning(self, cv):
        X, y = _frame(np.arange(100))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            OOSRegressor(LinearRegression(), id_col="id", cv=cv, random_state=0).fit(X, y)
        assert not _integrity_warnings(record)

    def test_custom_partition_splitter_is_clean(self):
        X, y = _frame(np.arange(100))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            OOSRegressor(
                LinearRegression(), id_col="id", cv=KFold(4, shuffle=True, random_state=0)
            ).fit(X, y)
        assert not _integrity_warnings(record)


def test_transformer_rows_never_held_out_are_nan():
    X, y = _frame(np.arange(120))
    oos = OOSTransformer(StandardScaler(), id_col="id", cv=TimeSeriesSplit(3), strict=False)
    with pytest.warns(UserWarning, match="never held out"):
        out = oos.fit_transform(X, y)
    assert np.isnan(out[:30]).all()
    assert np.isfinite(out[30:]).all()
