"""Leakage invariants shared by every OOS wrapper.

These tests pin the core guarantee of the package: a training row is
always scored by a model (and calibrator / conformal quantile) that never
saw that row's ID, and the fit-time OOS predictions agree with what
predict() returns for the same rows.
"""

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
    OOSRegressor,
    OOSStackingClassifier,
    OOSStackingRegressor,
    OOSTransformer,
    TimeFolds,
    load_model,
    save_model,
)
from outofsample._calibration import fit_single_calibrator


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def _panel(n_groups=40, per_group=3, seed=0, duplicate_ids=False, with_group=False):
    rng = np.random.RandomState(seed)
    n = n_groups * per_group
    grp = np.repeat(np.arange(n_groups), per_group)
    ids = grp if duplicate_ids else np.arange(n)
    X = pd.DataFrame(
        {"id": ids, "feat1": rng.randn(n), "feat2": rng.randn(n), "grp": [f"c{g}" for g in grp]}
    )
    y_reg = X["feat1"].to_numpy() * 2 + rng.randn(n) * 0.5
    y_clf = (y_reg > 0).astype(int)
    if not with_group:
        X = X.drop(columns="grp")
    return X, y_reg, y_clf


SETUPS = [
    pytest.param({}, False, id="unique-ids"),
    pytest.param({}, True, id="duplicate-ids"),
    pytest.param({"group_col": "grp"}, False, id="group-col"),
]


def _features(X):
    return X.drop(columns=[c for c in ("id", "grp") if c in X])


@pytest.mark.parametrize(("setup", "dup"), SETUPS)
def test_routed_fold_model_never_trained_on_id(setup, dup):
    X, _, y = _panel(duplicate_ids=dup, with_group="group_col" in setup)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=4, random_state=0, **setup)
    model.fit(X, y)
    for id_, fold in model.id_to_fold_.items():
        assert id_ not in set(model.train_ids_[fold].tolist())
    if "group_col" in setup:
        # A group never straddles folds
        folds = pd.Series(model.id_to_fold_).reindex(X["id"]).to_numpy()
        assert (pd.Series(folds).groupby(X["grp"].to_numpy()).nunique() == 1).all()


@pytest.mark.parametrize(("setup", "dup"), SETUPS)
def test_predict_equals_routed_fold_model(setup, dup):
    X, y, _ = _panel(duplicate_ids=dup, with_group="group_col" in setup)
    model = OOSRegressor(LinearRegression(), id_col="id", cv=4, random_state=0, **setup)
    model.fit(X, y)
    feats = _features(X)
    expected = np.array(
        [
            model.models_[model.id_to_fold_[id_]].predict(feats.iloc[[i]])[0]
            for i, id_ in enumerate(X["id"])
        ]
    )
    np.testing.assert_allclose(model.predict(X), expected)


def test_get_oos_predictions_match_predict():
    X, _, y = _panel()
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=4, random_state=0).fit(X, y)
    oos = model.get_oos_predictions()
    np.testing.assert_array_equal(model.predict(X), oos["prediction"])
    np.testing.assert_allclose(model.predict_proba(X), oos.filter(like="probability_"))


def test_transformer_fit_transform_matches_transform():
    X, _, y = _panel()
    oos = OOSTransformer(StandardScaler(), id_col="id", cv=4, random_state=0)
    np.testing.assert_allclose(oos.fit_transform(X, y), oos.transform(X))


def test_unseen_ids_use_general_model():
    X, y, _ = _panel()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=4, random_state=0).fit(X, y)
    X_new = X.assign(id=X["id"] + 10_000)
    np.testing.assert_allclose(model.predict(X_new), model.general_model_.predict(_features(X)))


def test_cross_calibrators_exclude_own_fold():
    """Calibrator i is fit only on OOS scores of folds other than i."""
    X, _, y = _panel(n_groups=60)
    model = OOSCalibratedClassifier(
        LogisticRegression(), id_col="id", cv=4, random_state=0, calibration_method="platt"
    ).fit(X, y)
    oos = model.oos_classifier_._oos_by_fold()
    y_oos = y[np.concatenate(model.oos_classifier_.oos_index_)]
    for fold, (method, cal) in enumerate(model.calibrators_):
        mask = oos["fold_indices"] != fold
        _, ref = fit_single_calibrator(oos["probabilities"][mask, 1], y_oos[mask], "platt")
        assert method == "platt"
        np.testing.assert_allclose(cal[0], ref[0])


def test_cross_conformal_quantile_excludes_own_fold():
    X, y, _ = _panel(n_groups=60)
    model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=4, random_state=0).fit(X, y)
    scores, folds = model.conformal_scores_, model._score_fold_indices_
    for fold, q in enumerate(model.quantiles_):
        assert q == model._conformal_quantile(scores[folds != fold])


class TestConformalQuantile:
    """Finite-sample conformal quantile: exactly the ceil((n+1)(1-a))-th order statistic."""

    @pytest.mark.parametrize("n", [9, 10, 20, 57, 200])
    @pytest.mark.parametrize("alpha", [0.05, 0.1, 0.25])
    def test_exact_conformal_order_statistic(self, n, alpha):
        model = OOSConformalRegressor(alpha=alpha)
        residuals = np.abs(np.random.RandomState(n).randn(n))
        k = int(np.ceil((n + 1) * (1 - alpha)))
        if k > n:
            assert model._conformal_quantile(residuals) == np.inf
        else:
            assert model._conformal_quantile(residuals) == np.sort(residuals)[k - 1]

    def test_never_wider_than_linear_interpolation(self):
        """The exact order statistic is <= the old interpolated quantile at level k/n."""
        rng = np.random.RandomState(1)
        for n in range(9, 120):
            residuals = np.abs(rng.standard_t(3, size=n))
            k = int(np.ceil((n + 1) * 0.9))
            q = OOSConformalRegressor(alpha=0.1)._conformal_quantile(residuals)
            assert q <= np.quantile(residuals, k / n)
            assert q in residuals

    def test_ties_and_order_independence(self):
        model = OOSConformalRegressor(alpha=0.2)
        residuals = np.array([3.0, 1.0, 1.0, 2.0, 2.0, 2.0, 5.0, 0.5, 2.0, 4.0])
        # n=10, k=ceil(11*0.8)=9 -> sorted [0.5,1,1,2,2,2,2,3,4,5][8] = 4.0
        assert model._conformal_quantile(residuals) == 4.0
        assert model._conformal_quantile(residuals[::-1].copy()) == 4.0
        assert model._conformal_quantile(np.full(10, 2.5)) == 2.5

    def test_nan_residuals_ignored(self):
        model = OOSConformalRegressor(alpha=0.1)
        residuals = np.append(np.arange(1.0, 10.0), [np.nan, np.nan])
        assert model._conformal_quantile(residuals) == 9.0

    def test_input_not_modified(self):
        residuals = np.array([5.0, 3.0, 9.0, 1.0, 7.0, 2.0, 8.0, 4.0, 6.0])
        before = residuals.copy()
        OOSConformalRegressor(alpha=0.1)._conformal_quantile(residuals)
        np.testing.assert_array_equal(residuals, before)

    @pytest.mark.parametrize(("n", "alpha"), [(5, 0.1), (8, 0.1), (98, 0.01), (18, 0.05)])
    def test_too_few_residuals_give_infinite_margin(self, n, alpha):
        """With n < 1/alpha - 1 no finite margin carries the coverage guarantee."""
        residuals = np.abs(np.random.RandomState(0).randn(n))
        assert OOSConformalRegressor(alpha=alpha)._conformal_quantile(residuals) == np.inf

    def test_smallest_n_with_finite_margin(self):
        # alpha=0.1: ceil((n+1)*0.9) <= n  <=>  n >= 9
        model = OOSConformalRegressor(alpha=0.1)
        assert model._conformal_quantile(np.arange(1.0, 10.0)) == 9.0
        assert model._conformal_quantile(np.arange(1.0, 9.0)) == np.inf

    def test_empty_residuals_give_infinite_margin(self):
        assert OOSConformalRegressor()._conformal_quantile(np.array([])) == np.inf

    def test_nan_residuals_are_ignored(self):
        model = OOSConformalRegressor(alpha=0.1)
        r = np.arange(1.0, 51.0)
        with_nan = np.concatenate([r, [np.nan, np.nan]])
        assert model._conformal_quantile(with_nan) == model._conformal_quantile(r)


class TestUnboundedIntervals:
    def _small(self, n=30):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"id": np.arange(n), "feat1": rng.randn(n)})
        return X, X["feat1"].to_numpy() + rng.randn(n) * 0.2

    def test_tiny_subfolds_warn_and_are_infinite(self):
        X, y = self._small()
        # 3 folds of 10 rows, 5 sub-folds -> 8 residuals per calibration set
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, alpha=0.1, conformal_cv=5
        )
        with pytest.warns(UserWarning, match="infinite"):
            model.fit(X, y)
        intervals = model.predict_interval(X)
        assert np.all(np.isinf(intervals[:, 1]))
        assert model.coverage(X, y) == 1.0
        # Unseen IDs use all 30 residuals: finite
        assert np.all(np.isfinite(model.predict_interval(X.assign(id=X["id"] + 100))))

    def test_cv_plus_unbounded_for_tiny_alpha(self):
        X, y = self._small(n=20)
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, interval_method="cv_plus"
        ).fit(X, y)
        X_new = X.assign(id=X["id"] + 100)
        unbounded = model.predict_interval(X_new, alpha=0.01)
        assert np.all(unbounded[:, 0] == -np.inf) and np.all(unbounded[:, 1] == np.inf)
        assert np.all(np.isfinite(model.predict_interval(X_new, alpha=0.2)))

    def test_regular_fit_has_no_unbounded_warning(self):
        X, y = self._small(n=120)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, random_state=0).fit(X, y)
        assert not [w for w in record if "infinite" in str(w.message)]


def _stack(cls):
    base = LogisticRegression() if cls is OOSStackingClassifier else LinearRegression()
    return cls([("a", base)], id_col="id", cv=4, random_state=0)


class TestOOSFrame:
    """``get_oos_predictions`` lines up with the training data in every wrapper."""

    @staticmethod
    def _data(index):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"id": np.arange(200) + 7, "a": rng.randn(200), "b": rng.randn(200)})
        X.index = {
            "positions": X.index,
            "filtered": pd.Index(np.arange(0, 400, 2)),
            "text": pd.Index([f"row{i}" for i in range(200)]),
            "dates": pd.date_range("2024-01-01", periods=200, tz="Europe/Berlin"),
        }[index]
        y = pd.Series((X["a"] + rng.randn(200) > 0).astype(int), index=X.index)
        order = rng.permutation(200)
        return X.iloc[order], y.iloc[order]

    @pytest.mark.parametrize("index", ["filtered", "text", "dates"])
    @pytest.mark.parametrize("cls", [OOSStackingClassifier, OOSStackingRegressor])
    def test_stacking(self, cls, index, tmp_path):
        pytest.importorskip("skops")
        X, y = self._data(index)
        model = _stack(cls).fit(X, y)
        self._check(model, X)
        for fmt in ("joblib", "skops"):
            save_model(model, tmp_path, name="m", version=fmt, format=fmt)
            loaded = load_model(tmp_path, name="m", version=fmt)
            np.testing.assert_allclose(loaded.predict(X), model.predict(X))
            if fmt == "skops" and index == "dates":  # skops has no time zones
                with pytest.raises(ValueError, match="were not saved"):
                    loaded.get_oos_predictions()
            else:
                assert loaded.get_oos_predictions().index.equals(X.index)

    @pytest.mark.parametrize("index", ["filtered", "text", "dates"])
    def test_base_wrappers(self, index):
        X, y = self._data(index)
        for model in [
            OOSClassifier(LogisticRegression(), cv=4, random_state=0),
            OOSRegressor(LinearRegression(), cv=4, random_state=0),
        ]:
            self._check(model.fit(X, y), X)

    @staticmethod
    def _check(model, X):
        oos = model.get_oos_predictions()
        assert oos.index.equals(X.index)
        np.testing.assert_array_equal(oos["id"], X["id"])
        np.testing.assert_array_equal(oos["fold"], [model.id_to_fold_[i] for i in X["id"]])
        np.testing.assert_allclose(oos["prediction"], model.predict(X))
        if hasattr(model, "classes_"):
            np.testing.assert_allclose(oos["probability_1"], model.predict_proba(X)[:, 1])

    def test_rows_without_a_score_are_missing(self):
        X, y = self._data("positions")
        X = X.assign(t=np.arange(200))
        cv = TimeFolds("t", n_splits=3)
        base = OOSClassifier(LogisticRegression(), cv=cv).fit(X, y)
        stack = OOSStackingClassifier([("a", LogisticRegression())], cv=cv).fit(X, y)
        for model in (base, stack):
            oos = model.get_oos_predictions()
            scored = ~np.isnan(model.predict_proba(X)[:, 1])
            assert oos.index.equals(X.index[scored])
            np.testing.assert_allclose(
                oos["probability_1"], model.predict_proba(X.loc[oos.index])[:, 1]
            )

    def test_array_input_uses_positions(self):
        rng = np.random.RandomState(0)
        X, y = rng.randn(60, 2), rng.randn(60)
        oos = OOSRegressor(LinearRegression(), id_col=None, cv=3).fit(X, y).get_oos_predictions()
        np.testing.assert_array_equal(oos.index, np.arange(60))
