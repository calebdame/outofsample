"""Tests for OOSConformalQuantileRegressor (conformalized quantile regression)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSConformalQuantileRegressor,
    OOSPipeline,
    load_model,
    save_model,
)
from outofsample._cqr import _quantile_params
from outofsample._intervals import conformal_quantile


def _hetero(n, seed, id_offset=0):
    """Heteroscedastic data: noise standard deviation grows with x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 4, n)
    sigma = 0.1 + x
    y = np.sin(x) + rng.normal(0, sigma)
    X = pd.DataFrame({"id": np.arange(n) + id_offset, "x": x})
    return X, y, sigma


def _gbr():
    return GradientBoostingRegressor(n_estimators=40, max_depth=2, random_state=0)


@pytest.fixture(scope="module")
def fitted():
    X, y, _ = _hetero(1500, 1)
    model = OOSConformalQuantileRegressor(_gbr(), cv=5, alpha=0.1, random_state=0)
    return model.fit(X, y), X, y


class TestCoverage:
    def test_coverage_on_new_data(self, fitted):
        model, _, _ = fitted
        X_new, y_new, _ = _hetero(4000, 2, id_offset=10**6)
        cov = model.coverage(X_new, y_new)
        assert 0.87 <= cov <= 0.95

    def test_coverage_on_training_rows_via_oos_routing(self, fitted):
        model, X, y = fitted
        assert 0.87 <= model.coverage(X, y) <= 0.95

    def test_adaptive_widths(self, fitted):
        model, _, _ = fitted
        X_new, _, sigma = _hetero(2000, 3, id_offset=10**6)
        widths = model.interval_width(X_new)
        assert np.corrcoef(widths, sigma)[0, 1] > 0.8

    def test_predict_time_alpha(self, fitted):
        model, _, _ = fitted
        X_new, y_new, _ = _hetero(4000, 4, id_offset=10**6)
        cov = model.coverage(X_new, y_new, alpha=0.3)
        assert 0.66 <= cov <= 0.75
        assert np.all(model.interval_width(X_new, alpha=0.3) <= model.interval_width(X_new))

    def test_asymmetric(self):
        X, y, _ = _hetero(1500, 5)
        model = OOSConformalQuantileRegressor(_gbr(), symmetric=False, random_state=0).fit(X, y)
        X_new, y_new, _ = _hetero(4000, 6, id_offset=10**6)
        assert 0.87 <= model.coverage(X_new, y_new) <= 0.96
        assert model.conformal_scores_ is None
        # Each end has its own margin, from the scores of its own side
        lower, upper = model.predict_interval(X_new).T
        q_lo, q_hi = (m.predict(X_new) for m in (model.lower_regressor_, model.upper_regressor_))
        for margin, scores in (
            (q_lo - lower, model.lower_scores_),
            (upper - q_hi, model.upper_scores_),
        ):
            np.testing.assert_allclose(np.median(margin), conformal_quantile(scores, 0.05))

    def test_predict_is_interval_midpoint(self, fitted):
        model, X, _ = fitted
        intervals = model.predict_interval(X)
        np.testing.assert_allclose(model.predict(X), intervals.mean(axis=1))


class TestOOSRouting:
    def test_folds_shared_and_scores_out_of_sample(self, fitted):
        model, X, _ = fitted
        lower, upper = model.lower_regressor_, model.upper_regressor_
        assert lower.id_to_fold_ == upper.id_to_fold_
        # Training rows use the fold models that held them out
        fold0 = lower.oos_index_[0]
        X0 = X.iloc[fold0]
        np.testing.assert_allclose(
            lower.predict(X0), lower.models_[0].predict(X0.drop(columns="id"))
        )

    def test_training_rows_use_cross_fold_margin(self, fitted):
        model, X, _ = fitted
        fold0 = model.lower_regressor_.oos_index_[0]
        X0 = X.iloc[fold0[:5]]
        width = model.interval_width(X0)
        raw = model.upper_regressor_.predict(X0) - model.lower_regressor_.predict(X0)
        np.testing.assert_allclose(width, raw + 2 * model.quantiles_[0])

    def test_unseen_rows_use_general_margin(self, fitted):
        model, _, _ = fitted
        X_new, _, _ = _hetero(5, 7, id_offset=10**6)
        width = model.interval_width(X_new)
        raw = model.upper_regressor_.predict(X_new) - model.lower_regressor_.predict(X_new)
        np.testing.assert_allclose(width, raw + 2 * model.general_quantile_)

    def test_small_calibration_set_is_infinite(self):
        X, y, _ = _hetero(60, 8)
        model = OOSConformalQuantileRegressor(_gbr(), alpha=0.01, cv=3, random_state=0)
        with pytest.warns(UserWarning, match="infinite"):
            model.fit(X, y)
        assert np.all(np.isinf(model.interval_width(X)))


class TestConfiguration:
    @pytest.mark.parametrize(
        ("estimator", "expected"),
        [
            (GradientBoostingRegressor(), {"loss": "quantile", "alpha": 0.05}),
            (HistGradientBoostingRegressor(), {"loss": "quantile", "quantile": 0.05}),
            (QuantileRegressor(), {"quantile": 0.05}),
        ],
    )
    def test_auto_quantile_params(self, estimator, expected):
        assert _quantile_params(estimator, 0.05, "auto") == expected

    def test_auto_quantile_params_pipeline(self):
        pipe = make_pipeline(StandardScaler(), GradientBoostingRegressor())
        params = _quantile_params(pipe, 0.95, "auto")
        assert params == {
            "gradientboostingregressor__loss": "quantile",
            "gradientboostingregressor__alpha": 0.95,
        }
        clone(pipe).set_params(**params)

    @pytest.mark.extras
    def test_lightgbm_params(self):
        lgb = pytest.importorskip("lightgbm")
        params = _quantile_params(lgb.LGBMRegressor(), 0.05, "auto")
        assert params == {"objective": "quantile", "alpha": 0.05}

    def test_unknown_estimator_raises(self):
        X, y, _ = _hetero(100, 9)
        with pytest.raises(ValueError, match="quantile_param"):
            OOSConformalQuantileRegressor(LinearRegression()).fit(X, y)

    def test_explicit_quantile_param(self):
        assert _quantile_params(GradientBoostingRegressor(), 0.9, "alpha") == {"alpha": 0.9}

    def test_explicit_lower_upper(self):
        X, y, _ = _hetero(600, 10)
        lo = GradientBoostingRegressor(loss="quantile", alpha=0.05, n_estimators=30)
        hi = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=30)
        model = OOSConformalQuantileRegressor(
            lower_estimator=lo, upper_estimator=hi, random_state=0
        ).fit(X, y)
        assert model.predict_interval(X).shape == (600, 2)
        assert model.lower_estimator.alpha == 0.05  # not mutated

    def test_lower_without_upper_raises(self):
        X, y, _ = _hetero(100, 11)
        with pytest.raises(ValueError, match="together"):
            OOSConformalQuantileRegressor(lower_estimator=_gbr()).fit(X, y)

    @pytest.mark.parametrize("alpha", [0, 1, True, 1.5])
    def test_invalid_alpha(self, alpha):
        X, y, _ = _hetero(100, 12)
        with pytest.raises(ValueError, match="alpha"):
            OOSConformalQuantileRegressor(_gbr(), alpha=alpha).fit(X, y)

    def test_does_not_mutate_estimator(self):
        X, y, _ = _hetero(200, 13)
        est = _gbr()
        OOSConformalQuantileRegressor(est, cv=3).fit(X, y)
        assert est.loss == "squared_error"

    def test_group_col(self):
        X, y, _ = _hetero(400, 14)
        X["grp"] = np.arange(400) // 4
        model = OOSConformalQuantileRegressor(_gbr(), group_col="grp", cv=4, random_state=0)
        model.fit(X, y)
        fold_of = model.id_to_fold_
        for _g, rows in X.groupby("grp"):
            assert len({fold_of[i] for i in rows["id"]}) == 1
        assert model.n_features_in_ == 1


class TestIntegration:
    def test_persistence_roundtrip(self, tmp_path, fitted):
        model, X, _ = fitted
        X_new, _, _ = _hetero(50, 15, id_offset=10**6)
        save_model(model, tmp_path, name="cqr")
        loaded = load_model(tmp_path, name="cqr", version="v1")
        both = pd.concat([X.head(50), X_new])
        np.testing.assert_allclose(loaded.predict_interval(both), model.predict_interval(both))
        np.testing.assert_allclose(
            loaded.predict_interval(both, alpha=0.2), model.predict_interval(both, alpha=0.2)
        )

    def test_persistence_asymmetric_and_default_root(self, tmp_path):
        X, y, _ = _hetero(300, 16)
        model = OOSConformalQuantileRegressor(_gbr(), symmetric=False, cv=3, random_state=0)
        model.fit(X, y)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        np.testing.assert_allclose(loaded.predict_interval(X), model.predict_interval(X))

    def test_pipeline_final_step(self):
        X, y, _ = _hetero(600, 17)
        pipe = OOSPipeline(
            [("scale", StandardScaler()), ("cqr", OOSConformalQuantileRegressor(_gbr()))],
            cv=4,
            random_state=0,
        ).fit(X, y)
        assert pipe.predict_interval(X).shape == (600, 2)
        assert 0.8 <= pipe.coverage(X, y) <= 1.0


class TestCrossingQuantiles:
    """Two separate quantile models can cross; the band uses them in order."""

    class Shifted(RegressorMixin, BaseEstimator):
        """Predicts ``x + level``, upside down for x > 1."""

        def __init__(self, level=0.5):
            self.level = level

        def fit(self, X, y):
            self.fitted_ = True
            return self

        def predict(self, X):
            x = np.asarray(X)[:, 0]
            return x + np.where(x > 1, -1, 1) * 2 * (self.level - 0.5)

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_band_and_coverage(self, symmetric):
        rng = np.random.RandomState(0)
        X = rng.randn(2000, 1)
        y = X[:, 0] + 0.5 * rng.randn(2000)
        model = OOSConformalQuantileRegressor(
            self.Shifted(), id_col=None, quantile_param="level", symmetric=symmetric, random_state=0
        ).fit(X, y)
        width = np.diff(model.predict_interval(X), axis=1)[:, 0]
        crossing = X[:, 0] > 1
        assert crossing.sum() > 200
        # The same errors, so the same widths; crossed rows had a width of 0 before
        assert width[crossing].mean() == pytest.approx(width[~crossing].mean(), rel=0.02)
        covered = np.abs(y - X[:, 0]) <= width / 2
        assert covered[crossing].mean() == pytest.approx(0.9, abs=0.04)
        assert covered[~crossing].mean() == pytest.approx(0.9, abs=0.02)
