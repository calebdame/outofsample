"""Quantile bins of columns with repeated and missing values."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from outofsample import (
    OOSClassifier,
    OOSConformalRegressor,
    OOSStackingClassifier,
    drift_report,
    load_model,
    save_model,
)
from outofsample._binning import assign_bins, occupied_cuts, quantile_cuts
from outofsample._convenience import _FixedSplitter


def _partition(values, bins=10):
    """Values per occupied bin."""
    values = np.asarray(values, dtype=float)
    idx = assign_bins(values, occupied_cuts(values, bins))
    assert sorted(set(idx)) == list(range(idx.max() + 1))
    return [sorted(set(values[idx == b])) for b in range(idx.max() + 1)]


class TestCuts:
    def test_few_distinct_values_get_a_bin_each(self):
        assert _partition([0, 1] * 50) == [[0], [1]]
        assert _partition([0, 1, 2, 3] * 25) == [[0], [1], [2], [3]]
        assert _partition([5.0] * 20) == [[5]]

    def test_dominant_value_is_separate(self):
        rng = np.random.RandomState(0)
        values = np.r_[np.zeros(600), rng.uniform(1, 2, 400)]
        parts = _partition(values)
        assert parts[0] == [0]
        assert len(parts) >= 4

    def test_continuous_values_keep_the_quantile_bins(self):
        values = np.random.RandomState(0).randn(1000)
        cuts = quantile_cuts(values, 10)
        np.testing.assert_array_equal(cuts, np.quantile(values, np.linspace(0, 1, 11))[1:-1])
        np.testing.assert_array_equal(occupied_cuts(values, 10), cuts)


def _heteroscedastic(values, scale, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"a": rng.randn(len(values)), "level": values, "id": np.arange(len(values))})
    return X, X["a"].to_numpy() + scale * rng.randn(len(values))


class TestMondrian:
    @pytest.mark.parametrize("kind", ["int", "bool", "float_with_missing", "four_levels"])
    def test_coverage_per_value(self, kind):
        n = 4000
        level = np.arange(n) % (4 if kind == "four_levels" else 2)
        X, y = _heteroscedastic(level, 0.2 + 2.0 * level)
        if kind == "bool":
            X["level"] = level.astype(bool)
        if kind == "float_with_missing":
            X["level"] = np.where(np.arange(n) % 5 == 0, np.nan, level)
            y[::5] *= 5  # rows with a missing level are the hardest
        model = OOSConformalRegressor(
            _IgnoreLevel(), mondrian="level", alpha=0.1, random_state=0
        ).fit(X, y)
        table = model.conditional_coverage(X, y, by="level")
        n_bins = {"four_levels": 4, "float_with_missing": 3}.get(kind, 2)
        assert len(table) == n_bins
        assert table["n"].sum() == n
        assert table["coverage"].between(0.88, 0.92).all(), table

    def test_missing_value_that_was_never_seen(self, tmp_path):
        level = np.arange(400) % 2
        X, y = _heteroscedastic(level, 0.2 + level)
        model = OOSConformalRegressor(_IgnoreLevel(), mondrian="level", random_state=0).fit(X, y)
        new = X.assign(level=np.nan, id=X["id"] + 1000)
        width = model.interval_width(new)
        np.testing.assert_allclose(width, 2 * model.general_quantile_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X.assign(level=np.where(X["id"] < 100, np.nan, level)), y)
        save_model(model, tmp_path)
        np.testing.assert_allclose(
            load_model(tmp_path).interval_width(new), model.interval_width(new)
        )

    def test_only_missing_values(self):
        X, y = _heteroscedastic(np.full(100, np.nan), 1.0)
        with pytest.raises(ValueError, match="only missing values"):
            OOSConformalRegressor(_IgnoreLevel(), mondrian="level").fit(X, y)


class _IgnoreLevel(LinearRegression):
    """Linear model on column ``a`` only, so that the level drives the error."""

    def fit(self, X, y):
        return super().fit(X[["a"]], y)

    def predict(self, X):
        return super().predict(X[["a"]])


class TestDrift:
    @pytest.mark.parametrize(
        ("reference", "current"),
        [
            (np.zeros(500), np.full(500, 7.0)),
            (np.full(500, 7.0), np.zeros(500)),
            (np.r_[np.zeros(475), np.arange(1, 26)], np.full(500, 6.0) + np.arange(500)),
            (np.arange(500) % 2, np.ones(500)),
        ],
        ids=["constant_up", "constant_down", "mostly_zero", "binary"],
    )
    def test_total_shift_is_major(self, reference, current):
        row = drift_report(pd.DataFrame({"x": reference}), pd.DataFrame({"x": current})).iloc[0]
        assert row["severity"] == "major"

    @pytest.mark.parametrize("make", [lambda r: r.poisson(0.1, 2000), lambda r: r.randn(2000)])
    def test_same_distribution_has_no_drift(self, make):
        rng = np.random.RandomState(0)
        frames = [pd.DataFrame({"x": make(rng)}) for _ in range(2)]
        assert drift_report(*frames).iloc[0]["severity"] == "none"


class TestLabelLength:
    def test_after_refresh_with_a_longer_class(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(200, 2), columns=["a", "b"])
        X["id"] = np.arange(200)
        X.loc[150:, "a"] += 20
        y = np.array(["ab", "cd"])[(X["b"] > 0).astype(int)]
        y = np.where(X["a"] > 10, "longlabel", y)
        model = OOSClassifier(LogisticRegression(), random_state=0).fit(
            X[:150], y[:150].astype("U2")
        )
        model.refresh(X, y)
        new = X.assign(id=X["id"] + 1000)
        assert set(model.predict(pd.concat([X[:10], new]))) == {"ab", "cd", "longlabel"}

    def test_stacking_fold_without_the_longest_class(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(120, 2), columns=["a", "b"])
        X["id"] = np.arange(120)
        # Fold 0 holds every row of the longest class
        y = np.where(np.arange(120) < 30, "a long label", np.array(["x", "y"])[np.arange(120) % 2])
        splits = [(np.setdiff1d(np.arange(120), t), t) for t in np.split(np.arange(120), 4)]
        model = OOSStackingClassifier(
            [("lr", LogisticRegression())], cv=_FixedSplitter(splits)
        ).fit(X, y)
        assert set(model.predict(X)) <= {"a long label", "x", "y"}
