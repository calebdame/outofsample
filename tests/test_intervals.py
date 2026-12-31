"""Tests for OOSConformalRegressor."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from outofsample import OOSConformalRegressor
from outofsample._intervals import _shifted_order_stat
from outofsample._rows import predict_rows


class TestBasicConformal:
    def test_fit_predict_interval(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, alpha=0.1
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_point_predict(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=5, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_coverage_method(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, alpha=0.1
        )
        model.fit(X, y)
        cov = model.coverage(X, y)
        assert 0 <= cov <= 1

    def test_interval_width(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, alpha=0.1
        )
        model.fit(X, y)
        widths = model.interval_width(X)
        assert widths.shape == (len(X),)
        assert np.all(widths >= 0)


class TestCoverageGuarantee:
    def test_coverage_at_90_percent(self, regression_data):
        """Empirical coverage should be >= 1 - alpha."""
        X, y = regression_data
        model = OOSConformalRegressor(
            GradientBoostingRegressor(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
        )
        model.fit(X, y)
        cov = model.coverage(X, y)
        # Coverage should be at least 1 - alpha (with small tolerance for finite sample)
        assert cov >= 0.85, f"Coverage {cov:.3f} too low for alpha=0.1"

    def test_higher_alpha_gives_narrower_intervals(self, regression_data):
        X, y = regression_data
        model_wide = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.05,
        )
        model_wide.fit(X, y)

        model_narrow = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.3,
        )
        model_narrow.fit(X, y)

        wide_widths = model_wide.interval_width(X)
        narrow_widths = model_narrow.interval_width(X)
        assert np.mean(wide_widths) > np.mean(narrow_widths)


class TestConformalCV:
    def test_cross_mode(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv="cross",
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)

    def test_cv_calibrate_mode(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv=3,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)

    def test_hybrid_mode(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv="hybrid",
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        cov = model.coverage(X, y)
        assert cov >= 0.85

    def test_hybrid_custom_weight(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv="hybrid",
            hybrid_cv_weight=5.0,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)

    def test_hybrid_unseen_ids(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv="hybrid",
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        intervals = model.predict_interval(X_new)
        assert np.all(np.isfinite(intervals))

    def test_invalid_conformal_cv_raises(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), conformal_cv="invalid")
        with pytest.raises(ValueError, match="conformal_cv"):
            model.fit(X, y)

    @pytest.mark.parametrize(
        ("params", "match"),
        [
            ({"conformal_cv": 1}, "conformal_cv"),
            ({"conformal_cv": True}, "conformal_cv"),
            ({"alpha": 1.5}, "alpha"),
            ({"alpha": 0.0}, "alpha"),
        ],
    )
    def test_invalid_params_rejected_at_fit_even_via_set_params(
        self, regression_data, params, match
    ):
        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3)
        model.set_params(**params)
        with pytest.raises(ValueError, match=match):
            model.fit(X, y)


class TestNormalized:
    def test_normalized_intervals(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            normalize=True,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_normalized_coverage(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            GradientBoostingRegressor(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            normalize=True,
        )
        model.fit(X, y)
        cov = model.coverage(X, y)
        assert cov >= 0.85, f"Normalized coverage {cov:.3f} too low"

    def test_normalized_has_variable_widths(self, regression_data):
        """Normalized intervals should have varying widths unlike constant conformal."""
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            normalize=True,
        )
        model.fit(X, y)
        widths = model.interval_width(X)
        # Widths should vary (std > 0) when normalized
        assert np.std(widths) > 0.01, "Normalized widths should vary across samples"

    def test_normalized_with_hybrid(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            conformal_cv="hybrid",
            normalize=True,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)


class TestAsymmetric:
    def test_asymmetric_intervals(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            normalize=True,
            symmetric=False,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_asymmetric_coverage(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            GradientBoostingRegressor(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            normalize=True,
            symmetric=False,
        )
        model.fit(X, y)
        cov = model.coverage(X, y)
        assert cov >= 0.85, f"Asymmetric coverage {cov:.3f} too low"

    def test_asymmetric_has_different_margins(self, regression_data):
        """Upper and lower margins should differ for asymmetric mode."""
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            normalize=True,
            symmetric=False,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        preds = model.predict(X)
        upper_margin = intervals[:, 1] - preds
        lower_margin = preds - intervals[:, 0]
        # Margins should not be identical (would indicate symmetric behavior)
        assert not np.allclose(upper_margin, lower_margin, atol=1e-4)

    def test_symmetric_true_gives_equal_margins(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            normalize=True,
            symmetric=True,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        preds = model.predict(X)
        upper_margin = intervals[:, 1] - preds
        lower_margin = preds - intervals[:, 0]
        np.testing.assert_allclose(upper_margin, lower_margin, rtol=1e-10)


class TestUnseenIDs:
    def test_unseen_ids_use_general_quantile(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        intervals = model.predict_interval(X_new)
        assert intervals.shape == (len(X), 2)
        assert np.all(np.isfinite(intervals))


class TestSklearnAttributes:
    def test_is_fitted(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3)
        assert not model.__sklearn_is_fitted__()
        model.fit(X, y)
        assert model.__sklearn_is_fitted__()

    def test_score(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        score = model.score(X, y)
        assert isinstance(score, float)

    def test_n_features_in(self, regression_data):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        assert model.n_features_in_ == 2


class TestBoostedTrees:
    def test_xgboost_conformal(self, regression_data):
        xgb = pytest.importorskip("xgboost")
        X, y = regression_data
        model = OOSConformalRegressor(
            xgb.XGBRegressor(n_estimators=10, random_state=0, verbosity=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        cov = model.coverage(X, y)
        assert cov >= 0.80

    def test_lightgbm_conformal(self, regression_data):
        lgb = pytest.importorskip("lightgbm")
        X, y = regression_data
        model = OOSConformalRegressor(
            lgb.LGBMRegressor(n_estimators=10, random_state=0, verbosity=-1),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)


class TestMultiAlpha:
    """Any-alpha intervals at predict time from stored nonconformity scores."""

    def _fit(self, regression_data, **kw):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, alpha=0.1, **kw
        )
        model.fit(X, y)
        return model, X, y

    def test_alpha_override_no_longer_raises(self, regression_data):
        model, X, _y = self._fit(regression_data)
        intervals = model.predict_interval(X, alpha=0.05)
        assert intervals.shape == (len(X), 2)

    def test_fitted_alpha_matches_default_path(self, regression_data):
        model, X, _y = self._fit(regression_data)
        default = model.predict_interval(X)
        explicit = model.predict_interval(X, alpha=0.1)
        np.testing.assert_array_almost_equal(default, explicit)

    def test_widths_nested_across_alphas(self, regression_data):
        model, X, _y = self._fit(regression_data)
        w95 = model.interval_width(X, alpha=0.05).mean()
        w90 = model.interval_width(X, alpha=0.10).mean()
        w70 = model.interval_width(X, alpha=0.30).mean()
        assert w95 >= w90 >= w70

    def test_coverage_ordered_across_alphas(self, regression_data):
        model, X, y = self._fit(regression_data)
        assert model.coverage(X, y, alpha=0.05) >= model.coverage(X, y, alpha=0.30)
        assert model.coverage(X, y, alpha=0.05) >= 0.90

    def test_multi_alpha_cv_mode(self, regression_data):
        model, X, _y = self._fit(regression_data, conformal_cv=2)
        w95 = model.interval_width(X, alpha=0.05).mean()
        w70 = model.interval_width(X, alpha=0.30).mean()
        assert w95 >= w70
        np.testing.assert_array_almost_equal(
            model.predict_interval(X), model.predict_interval(X, alpha=0.1)
        )

    def test_multi_alpha_hybrid_mode(self, regression_data):
        model, X, _y = self._fit(regression_data, conformal_cv="hybrid")
        w95 = model.interval_width(X, alpha=0.05).mean()
        w70 = model.interval_width(X, alpha=0.30).mean()
        assert w95 >= w70
        np.testing.assert_array_almost_equal(
            model.predict_interval(X), model.predict_interval(X, alpha=0.1)
        )

    def test_multi_alpha_normalized(self, regression_data):
        model, X, y = self._fit(regression_data, normalize=True)
        assert model.coverage(X, y, alpha=0.05) >= model.coverage(X, y, alpha=0.30)

    def test_invalid_alpha_raises(self, regression_data):
        model, X, _y = self._fit(regression_data)
        with pytest.raises(ValueError, match="alpha"):
            model.predict_interval(X, alpha=1.5)
        with pytest.raises(ValueError, match="alpha"):
            model.predict_interval(X, alpha=0.0)

    def test_unseen_ids_multi_alpha(self, regression_data):
        model, X, _y = self._fit(regression_data)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 100000
        w95 = (lambda iv: iv[:, 1] - iv[:, 0])(model.predict_interval(X_new, alpha=0.05)).mean()
        w70 = (lambda iv: iv[:, 1] - iv[:, 0])(model.predict_interval(X_new, alpha=0.30)).mean()
        assert w95 >= w70


class TestCVPlus:
    """CV+/jackknife+ interval construction (Barber et al. 2019)."""

    @staticmethod
    def _data(n=600, seed=0):
        rng = np.random.RandomState(seed)
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "f0": rng.randn(n),
                "f1": rng.randn(n),
            }
        )
        y = 2 * X["f0"].to_numpy() + X["f1"].to_numpy() + rng.randn(n) * 0.5
        return X, y

    def _fit(self, n=600, seed=0, **kw):
        from outofsample import OOSConformalRegressor

        X, y = self._data(n=n, seed=seed)
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            interval_method="cv_plus",
            **kw,
        )
        model.fit(X, y)
        return model, X, y

    def test_marginal_coverage(self):
        model, X, y = self._fit()
        assert model.coverage(X, y) >= 0.85  # target 0.90, slack 0.05

    def test_interval_shape_and_order(self):
        model, X, _y = self._fit()
        iv = model.predict_interval(X)
        assert iv.shape == (len(X), 2)
        assert np.all(iv[:, 0] <= iv[:, 1])

    def test_multi_alpha_nested(self):
        model, X, _y = self._fit()
        w95 = model.interval_width(X, alpha=0.05).mean()
        w70 = model.interval_width(X, alpha=0.30).mean()
        assert w95 >= w70

    def test_normalize_does_not_change_cv_plus(self):
        m1, X, _y = self._fit()
        m2, _, _ = self._fit(normalize=True)
        np.testing.assert_array_almost_equal(m1.predict_interval(X), m2.predict_interval(X))

    def test_loo_small_n(self):
        from outofsample import OOSConformalRegressor

        X, y = self._data(n=150, seed=1)
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv="loo",
            random_state=0,
            alpha=0.1,
            interval_method="cv_plus",
        )
        model.fit(X, y)
        assert len(model.oos_regressor_.models_) == 150
        assert model.coverage(X, y) >= 0.85

    def test_loo_cost_guard(self):
        from outofsample import OOSConformalRegressor

        X, y = self._data(n=2100, seed=2)
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv="loo",
            interval_method="cv_plus",
        )
        with pytest.raises(ValueError, match="loo"):
            model.fit(X, y)

    def test_conformal_cv_ignored_warns(self):
        from outofsample import OOSConformalRegressor

        X, y = self._data()
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            alpha=0.1,
            interval_method="cv_plus",
            conformal_cv="hybrid",
        )
        with pytest.warns(UserWarning, match="conformal_cv"):
            model.fit(X, y)

    def test_invalid_interval_method(self):
        from outofsample import OOSConformalRegressor

        X, y = self._data()
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            interval_method="nope",
        )
        with pytest.raises(ValueError, match="interval_method"):
            model.fit(X, y)


class TestMondrian:
    """Bin-conditional (Mondrian) conformal coverage."""

    @staticmethod
    def _hetero_data(n=1500, seed=0):
        # Noise scales sharply with f0 -> plain conformal undercovers high-f0 bins
        rng = np.random.RandomState(seed)
        f0 = rng.uniform(0, 1, n)
        f1 = rng.randn(n)
        y = 3 * f0 + f1 + rng.randn(n) * (0.2 + 3.0 * f0**2)
        X = pd.DataFrame({"id": np.arange(n), "f0": f0, "f1": f1})
        return X, y

    def _per_bin_coverage(self, model, X, y, var, n_bins=5):
        iv = model.predict_interval(X)
        covered = (y >= iv[:, 0]) & (y <= iv[:, 1])
        edges = np.quantile(var, np.linspace(0, 1, n_bins + 1))
        bins = np.clip(np.digitize(var, edges[1:-1]), 0, n_bins - 1)
        return np.array([covered[bins == b].mean() for b in range(n_bins)])

    def test_mondrian_fixes_conditional_coverage(self):
        X, y = self._hetero_data()
        f0 = X["f0"].to_numpy()
        shared = dict(id_col="id", cv=5, random_state=0, alpha=0.1)
        est = GradientBoostingRegressor(n_estimators=50, random_state=0)

        plain = OOSConformalRegressor(est, **shared)
        plain.fit(X, y)
        mond = OOSConformalRegressor(est, mondrian="f0", mondrian_bins=5, **shared)
        mond.fit(X, y)

        plain_bins = self._per_bin_coverage(plain, X, y, f0)
        mond_bins = self._per_bin_coverage(mond, X, y, f0)
        # Plain conformal undercovers the noisiest bin; Mondrian must not
        assert plain_bins.min() < 0.86
        assert mond_bins.min() >= 0.83  # 0.90 target - 0.07 slack

    def test_mondrian_difficulty_binning(self):
        X, y = self._hetero_data()
        model = OOSConformalRegressor(
            GradientBoostingRegressor(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            mondrian="difficulty",
            mondrian_bins=5,
        )
        model.fit(X, y)
        assert hasattr(model, "residual_predictor_")  # fitted for binning
        assert model.coverage(X, y) >= 0.85
        bins_cov = self._per_bin_coverage(model, X, y, X["f0"].to_numpy())
        assert bins_cov.min() >= 0.80

    def test_mondrian_categorical_column_dropped_from_features(self):
        rng = np.random.RandomState(0)
        n = 900
        seg = rng.choice(["a", "b", "c"], n)
        noise = np.where(seg == "c", 3.0, 0.3)
        X = pd.DataFrame({"id": np.arange(n), "f1": rng.randn(n), "seg": seg})
        y = X["f1"].to_numpy() + rng.randn(n) * noise
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            mondrian="seg",
        )
        # String column must be dropped from the estimator's features
        model.fit(X, y)
        assert model.mondrian_categories_ is not None
        assert model.coverage(X, y) >= 0.85
        # per-category coverage holds even for the noisy segment
        iv = model.predict_interval(X)
        covered = (y >= iv[:, 0]) & (y <= iv[:, 1])
        for cat in ("a", "b", "c"):
            assert covered[seg == cat].mean() >= 0.82

    def test_mondrian_requires_cross_mode(self):
        X, y = self._hetero_data(n=300)
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", mondrian="f0", conformal_cv=2
        )
        with pytest.raises(ValueError, match="mondrian"):
            model.fit(X, y)

    def test_mondrian_rejects_cv_plus(self):
        X, y = self._hetero_data(n=300)
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", mondrian="f0", interval_method="cv_plus"
        )
        with pytest.raises(ValueError, match="mondrian"):
            model.fit(X, y)

    def test_small_bin_fallback_warns(self):
        rng = np.random.RandomState(0)
        n = 300
        seg = np.array(["common"] * (n - 8) + ["rare"] * 8)
        X = pd.DataFrame({"id": np.arange(n), "f1": rng.randn(n), "seg": seg})
        y = X["f1"].to_numpy() + rng.randn(n) * 0.5
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, mondrian="seg"
        )
        with pytest.warns(UserWarning, match="fewer than"):
            model.fit(X, y)
        assert model.coverage(X, y) >= 0.80

    def test_unknown_category_uses_global(self):
        rng = np.random.RandomState(0)
        n = 300
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "f1": rng.randn(n),
                "seg": rng.choice(["a", "b"], n),
            }
        )
        y = X["f1"].to_numpy() + rng.randn(n) * 0.5
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, mondrian="seg"
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10_000
        X_new["seg"] = "zzz_unseen"
        iv = model.predict_interval(X_new)
        assert np.allclose(iv[:, 1] - iv[:, 0], 2 * model.general_quantile_)

    def test_mondrian_multi_alpha_nested(self):
        X, y = self._hetero_data(n=800)
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            mondrian="f0",
            mondrian_bins=4,
        )
        model.fit(X, y)
        w95 = model.interval_width(X, alpha=0.05).mean()
        w70 = model.interval_width(X, alpha=0.30).mean()
        assert w95 >= w70
        np.testing.assert_array_almost_equal(
            model.predict_interval(X), model.predict_interval(X, alpha=0.1)
        )

    def test_mondrian_with_normalize(self):
        X, y = self._hetero_data(n=800)
        model = OOSConformalRegressor(
            GradientBoostingRegressor(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            alpha=0.1,
            mondrian="difficulty",
            normalize=True,
        )
        model.fit(X, y)
        assert model.coverage(X, y) >= 0.85


class TestDiagnostics:
    def _fit(self, regression_data, **kw):
        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=5, random_state=0, alpha=0.1, **kw
        )
        model.fit(X, y)
        return model, X, y

    def test_coverage_curve(self, regression_data):
        model, X, y = self._fit(regression_data)
        df = model.coverage_curve(X, y)
        assert list(df.columns) == ["alpha", "target_coverage", "empirical_coverage", "mean_width"]
        assert len(df) == 6  # default alphas
        # coverage decreases as alpha grows
        assert df["empirical_coverage"].iloc[0] >= df["empirical_coverage"].iloc[-1]
        assert (df["target_coverage"] == 1 - df["alpha"]).all()

    def test_coverage_curve_custom_alphas(self, regression_data):
        model, X, y = self._fit(regression_data)
        df = model.coverage_curve(X, y, alphas=(0.05, 0.2))
        assert len(df) == 2

    def test_conditional_coverage_by_prediction(self, regression_data):
        model, X, y = self._fit(regression_data)
        df = model.conditional_coverage(X, y, bins=4)
        assert list(df.columns) == [
            "bin",
            "bin_lower",
            "bin_upper",
            "n",
            "coverage",
            "mean_width",
        ]
        assert df["n"].sum() == len(X)
        assert ((df["coverage"] >= 0) & (df["coverage"] <= 1)).all()

    def test_conditional_coverage_by_column(self, regression_data):
        model, X, y = self._fit(regression_data)
        df = model.conditional_coverage(X, y, by="feat1", bins=3)
        assert len(df) == 3
        assert df["n"].sum() == len(X)

    def test_conditional_coverage_by_difficulty_requires_predictor(self, regression_data):
        model, X, y = self._fit(regression_data)  # normalize=False, no mondrian
        with pytest.raises(ValueError, match="difficulty"):
            model.conditional_coverage(X, y, by="difficulty")

    def test_conditional_coverage_difficulty_with_normalize(self, regression_data):
        model, X, y = self._fit(regression_data, normalize=True)
        df = model.conditional_coverage(X, y, by="difficulty", bins=4)
        assert df["n"].sum() == len(X)

    def test_by_none_uses_mondrian_variable(self, regression_data):
        model, X, y = self._fit(regression_data, mondrian="feat1", mondrian_bins=3)
        df = model.conditional_coverage(X, y)
        assert df["n"].sum() == len(X)

    def test_coverage_curve_works_with_cv_plus(self, regression_data):
        model, X, y = self._fit(regression_data, interval_method="cv_plus")
        df = model.coverage_curve(X, y, alphas=(0.1, 0.3))
        assert len(df) == 2
        assert df["empirical_coverage"].iloc[0] >= df["empirical_coverage"].iloc[1]


def _grouped_regression(n=120, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
            "grp": np.repeat([f"g{i}" for i in range(n // 10)], 10),
        }
    )
    y = X["feat1"].to_numpy() * 2 + rng.randn(n) * (0.2 + np.abs(X["feat2"].to_numpy()))
    return X, y


class TestResidualPredictorFolds:
    def test_normalize_with_string_group_col(self):
        """The residual predictor must drop group_col, not treat it as a feature."""
        X, y = _grouped_regression()
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, group_col="grp", normalize=True
        )
        model.fit(X, y)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        assert model.residual_predictor_.n_features_in_ == 2

    def test_residual_predictor_respects_groups(self):
        X, y = _grouped_regression()
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, group_col="grp", normalize=True
        )
        model.fit(X, y)
        folds = pd.Series(model.residual_predictor_.id_to_fold_).reindex(X["id"]).to_numpy()
        assert (pd.Series(folds).groupby(X["grp"].to_numpy()).nunique() == 1).all()

    @pytest.mark.parametrize("mondrian", [None, "difficulty"])
    def test_normalize_with_loo(self, mondrian):
        """cv='loo' is resolved before the residual predictor is fitted."""
        X, y = _grouped_regression(n=40)
        X = X.drop(columns="grp")
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv="loo",
            normalize=True,
            mondrian=mondrian,
            mondrian_bins=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(X, y)
            intervals = model.predict_interval(X)
        assert len(model.residual_predictor_.models_) == len(X)
        assert np.all(intervals[:, 1] >= intervals[:, 0])


class TestCVPlusTrainingRows:
    """All fold models but one were trained on a training row."""

    @staticmethod
    def _data(n, seed):
        rng = np.random.RandomState(seed)
        X = pd.DataFrame(rng.randn(n, 3), columns=list("abc")).assign(id=np.arange(n))
        return X, X["a"].to_numpy() + rng.randn(n)

    @pytest.mark.parametrize("normalize", [False, True])
    @pytest.mark.parametrize("alpha", [0.1, 0.4])
    def test_coverage_of_training_rows(self, alpha, normalize):
        coverage = []
        for seed in range(6):
            X, y = self._data(300, seed)
            model = OOSConformalRegressor(
                DecisionTreeRegressor(random_state=0),  # fits its training rows exactly
                interval_method="cv_plus",
                alpha=alpha,
                normalize=normalize,
                random_state=seed,
            ).fit(X, y)
            coverage.append(model.coverage(X, y))
        assert np.mean(coverage) == pytest.approx(1 - alpha, abs=0.03)

    def test_bound_holds_with_as_many_features_as_rows(self):
        """The default method covers about 0.66 or less here; README and docstring say so."""
        coverage = {"quantile": [], "cv_plus": []}
        for seed in range(8):
            rng = np.random.RandomState(seed)
            beta = rng.randn(100)
            X, X_new = rng.randn(100, 100), rng.randn(400, 100)
            y, y_new = X @ beta + rng.randn(100), X_new @ beta + rng.randn(400)
            for method, values in coverage.items():
                model = OOSConformalRegressor(
                    LinearRegression(), id_col=None, interval_method=method, random_state=seed
                ).fit(X, y)
                values.append(model.coverage(X_new, y_new))
        assert np.mean(coverage["quantile"]) < 0.77
        assert np.mean(coverage["cv_plus"]) > 0.8

    def test_training_and_new_rows_in_one_call(self):
        X, y = self._data(300, 0)
        kwargs = {"alpha": 0.2, "random_state": 0}
        tree = DecisionTreeRegressor(max_depth=3, random_state=0)
        plus = OOSConformalRegressor(tree, interval_method="cv_plus", **kwargs).fit(X, y)
        cross = OOSConformalRegressor(tree, **kwargs).fit(X, y)
        both = pd.concat([X, X.assign(id=X["id"] + 1000)]).sample(frac=1, random_state=0)
        out = pd.DataFrame(plus.predict_interval(both), index=both["id"])
        np.testing.assert_allclose(out.loc[X["id"]], cross.predict_interval(X))
        new = plus.predict_interval(X.assign(id=X["id"] + 1000))
        np.testing.assert_allclose(out.loc[X["id"] + 1000], new)
        assert not np.allclose(new, cross.predict_interval(X))
        assert plus.last_routing_["n_general"] == 300


class TestCVPlusReference:
    """The CV+ endpoints must match a direct sort-based reference implementation."""

    @staticmethod
    def _reference(model, X, alpha):
        X_features = predict_rows(model.oos_regressor_, X, None).features
        fold_preds = np.column_stack([m.predict(X_features) for m in model.oos_regressor_.models_])
        scores = model.raw_abs_residuals_
        k_i = model._score_fold_indices_
        n = len(scores)
        lo_k = int(np.floor(alpha * (n + 1)))  # 1-based order statistics
        hi_k = int(np.ceil((1 - alpha) * (n + 1)))
        yhat = fold_preds[:, k_i]
        lower = np.sort(yhat - scores, axis=1)[:, max(lo_k, 1) - 1]
        upper = np.sort(yhat + scores, axis=1)[:, min(hi_k, n) - 1]
        return np.column_stack([lower, upper])

    @pytest.mark.parametrize("decimals", [0, 1, 6])
    @pytest.mark.parametrize("cv", [2, 5, 60])
    @pytest.mark.parametrize("alpha", [0.001, 0.05, 0.5, 0.97])
    def test_search_over_sorted_residuals(self, alpha, cv, decimals):
        """Larger sets use a rank search (up to 50 folds); it must be exact."""
        rng = np.random.RandomState(cv)
        X = pd.DataFrame({"id": np.arange(700), "f0": rng.randn(700)})
        y = np.round(2 * X["f0"].to_numpy() + rng.randn(700) ** 3, decimals)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = OOSConformalRegressor(
                LinearRegression(), cv=cv, random_state=0, interval_method="cv_plus"
            ).fit(X, y)
        new = X.assign(id=X["id"] + 10_000)
        expected = self._reference(model, new, alpha)
        if alpha == 0.001:
            expected[:, 0], expected[:, 1] = -np.inf, np.inf
        np.testing.assert_allclose(
            model.predict_interval(new, alpha=alpha), expected, rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("seed", range(8))
    def test_many_equal_residuals(self, seed):
        """Exact fits and integer targets: hundreds of residuals are 0 or 1."""
        rng = np.random.RandomState(seed)
        lists = [np.sort(rng.randint(0, 3, rng.randint(1, 400)).astype(float)) for _ in range(5)]
        shifts = rng.choice([0.0, 1.0, -1.0, 0.3, 1e-9], (60, 5))
        sums = np.concatenate([shifts[:, [j]] + values for j, values in enumerate(lists)], axis=1)
        sums.sort(axis=1)
        for k in [0, 1, sums.shape[1] // 3, sums.shape[1] // 2, sums.shape[1] - 1]:
            np.testing.assert_allclose(
                _shifted_order_stat(shifts, lists, k), sums[:, k], rtol=0, atol=1e-12
            )

    def test_coverage_curve_equals_single_calls(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"id": np.arange(300), "f0": rng.randn(300)})
        y = X["f0"].to_numpy() + rng.randn(300)
        for kwargs in (
            {},
            {"interval_method": "cv_plus"},
            {"normalize": True},
            {"normalize": True, "symmetric": False},
            {"mondrian": "difficulty", "mondrian_bins": 2},
            {"conformal_cv": 2},
        ):
            model = OOSConformalRegressor(LinearRegression(), random_state=0, **kwargs).fit(X, y)
            curve = model.coverage_curve(X, y, alphas=[0.1, 0.4])
            for alpha, width in zip([0.1, 0.4], curve["mean_width"], strict=True):
                assert width == model.interval_width(X, alpha=alpha).mean()

    @pytest.mark.parametrize("alpha", [0.05, 0.1, 0.3])
    def test_matches_reference(self, alpha):

        rng = np.random.RandomState(3)
        n = 150
        X = pd.DataFrame({"id": np.arange(n), "f0": rng.randn(n)})
        # Rounded targets + shallow trees create many tied residuals
        y = np.round(2 * X["f0"].to_numpy() + rng.randn(n), 1)
        model = OOSConformalRegressor(
            DecisionTreeRegressor(max_depth=2, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            interval_method="cv_plus",
        ).fit(X, y)
        X_new = X.assign(id=X["id"] + 10_000)
        np.testing.assert_array_equal(
            model.predict_interval(X_new, alpha=alpha), self._reference(model, X_new, alpha)
        )


class TestConditionalCoverageCategorical:
    def test_string_column_bins_by_category(self):
        rng = np.random.RandomState(0)
        n = 150
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "region": np.array(["north", "south", "east"])[np.arange(n) % 3],
            }
        )
        y = X["feat1"].to_numpy() + rng.randn(n) * 0.3
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, mondrian="region"
        ).fit(X, y)
        df = model.conditional_coverage(X, y, by="region")
        assert sorted(df["bin"]) == ["east", "north", "south"]
        assert df["n"].sum() == n
        assert df["bin_lower"].isna().all()
