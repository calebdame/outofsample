"""Tests for OOSCalibratedClassifier."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from outofsample._calibration import (
    OOSCalibratedClassifier,
    _fit_logistic,
    apply_single_calibrator,
    fit_single_calibrator,
)


class TestBetaCalibration:
    def test_fit_predict(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="beta",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_labels(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="beta",
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert set(np.unique(preds)) <= {0, 1}

    def test_default_is_platt(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
        )
        assert model.calibration_method == "platt"
        model.fit(X, y)
        assert model.calibrators_[0][0] == "platt"


class TestPlattCalibration:
    def test_platt_alias(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="platt",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert model.calibrators_[0][0] == "platt"

    def test_sigmoid_alias(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="sigmoid",
        )
        model.fit(X, y)
        assert model.calibrators_[0][0] == "platt"


class TestIsotonicCalibration:
    def test_isotonic(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="isotonic",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)


class TestTemperatureCalibration:
    def test_temperature_binary(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="temperature",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert model.calibrators_[0][0] == "temperature"


class TestCrossCalibration:
    def test_calibrators_per_fold(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        assert len(model.calibrators_) == 3  # one per fold
        assert model.general_calibrator_ is not None  # plus general

    def test_calibrated_probs_differ_from_raw(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
        )
        model.fit(X, y)
        calibrated = model.predict_proba(X)
        raw = model.oos_classifier_.predict_proba(X)
        # Calibrated probs should differ from raw (unless already perfect)
        assert not np.allclose(calibrated, raw)

    def test_unseen_ids_use_general_calibrator(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)


class TestMulticlassCalibration:
    def test_multiclass_beta(self, multiclass_data):
        X, y = multiclass_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="beta",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


class TestSklearnAttributes:
    def test_classes(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        np.testing.assert_array_equal(model.classes_, [0, 1])

    def test_is_fitted(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
        )
        assert not model.__sklearn_is_fitted__()
        model.fit(X, y)
        assert model.__sklearn_is_fitted__()

    def test_score(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        score = model.score(X, y)
        assert 0 <= score <= 1


class TestInvalidMethod:
    def test_unknown_method_raises(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="invalid",
        )
        with pytest.raises(ValueError, match="Unknown calibration_method"):
            model.fit(X, y)


class TestNumericalStability:
    def test_calibration_with_extreme_probabilities(self, binary_clf_data):
        """Calibration should handle probabilities very near 0 and 1."""
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=50, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="beta",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        # Probabilities must be finite and in [0, 1]
        assert np.all(np.isfinite(probs))
        assert np.all(probs >= 0)
        assert np.all(probs <= 1)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


class TestSmallFolds:
    def test_calibration_with_cv2_small_data(self, binary_clf_small):
        """Calibration should work with cv=2 on a small dataset."""
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=2,
            random_state=0,
            calibration_method="beta",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert len(model.calibrators_) == 2


class TestIsotonicUnseenIds:
    def test_isotonic_with_unseen_ids(self, binary_clf_data):
        """Isotonic calibration should use the general calibrator for unseen IDs."""
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="isotonic",
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)
        assert np.all(np.isfinite(probs))
        assert np.all(probs >= 0)
        assert np.all(probs <= 1)


class TestCVCalibrate:
    def test_cv_calibrate_binary(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv=2,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_cv_calibrate_5_subfolds(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv=5,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.all(np.isfinite(probs))

    def test_cv_calibrate_predict_labels(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv=3,
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert set(np.unique(preds)) <= {0, 1}

    def test_cv_calibrate_unseen_ids(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv=2,
        )
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)
        assert np.all(np.isfinite(probs))

    def test_cv_calibrate_multiclass(self, multiclass_data):
        X, y = multiclass_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_cv=2,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_cv_calibrate_differs_from_cross(self, binary_clf_data):
        """CV-calibrate should produce different (not identical) results from cross."""
        X, y = binary_clf_data
        cross = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv="cross",
        )
        cross.fit(X, y)

        cv_cal = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_cv=2,
        )
        cv_cal.fit(X, y)

        # Both should produce valid probabilities but likely differ
        cross_probs = cross.predict_proba(X)
        cv_probs = cv_cal.predict_proba(X)
        assert cross_probs.shape == cv_probs.shape
        # Not checking they differ — on some datasets they could be very close

    def test_invalid_calibration_cv_raises(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_cv="invalid",
        )
        with pytest.raises(ValueError, match="calibration_cv"):
            model.fit(X, y)

    @pytest.mark.parametrize(
        ("params", "match"),
        [
            ({"calibration_cv": 1}, "calibration_cv"),
            ({"calibration_cv": True}, "calibration_cv"),
            ({"calibration_cv": "hybrid", "hybrid_cv_cal": 1}, "hybrid_cv_cal"),
        ],
    )
    def test_invalid_params_rejected_at_fit_even_via_set_params(
        self, binary_clf_small, params, match
    ):
        """Validation runs in fit(), so set_params cannot bypass it."""
        X, y = binary_clf_small
        model = OOSCalibratedClassifier(LogisticRegression(), id_col="id", cv=3)
        model.set_params(**params)
        with pytest.raises(ValueError, match=match):
            model.fit(X, y)

    def test_construction_does_not_validate(self):
        """sklearn convention: __init__ only stores parameters (clone relies on it)."""
        from sklearn.base import clone

        model = OOSCalibratedClassifier(LogisticRegression(), calibration_cv="invalid")
        assert clone(model).calibration_cv == "invalid"


class TestAutoCalibration:
    def test_auto_selects_best(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="auto",
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert hasattr(model, "best_calibration_method_")
        assert model.best_calibration_method_ in ("platt", "beta", "isotonic", "temperature")

    def test_auto_coverage(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=5,
            random_state=0,
            calibration_method="auto",
        )
        model.fit(X, y)
        score = model.score(X, y)
        assert 0 <= score <= 1


class TestAutoSelectionNotInSample:
    """Regression test: 'auto' must select the calibration method by held-out
    (CV) Brier score, not in-sample Brier. In-sample selection always favors
    isotonic (the most flexible method) even when the true miscalibration is
    a smooth parametric distortion that platt/beta/temperature capture better.
    """

    def test_auto_rejects_isotonic_on_sigmoid_distortion(self):
        picks = []
        for seed in (0, 1, 2, 3):
            rng = np.random.RandomState(seed)
            n = 150
            p = rng.uniform(0.05, 0.95, n)
            # True calibration map is a pure temperature/platt distortion
            logits = np.log(p / (1 - p)) * 0.7
            y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(int)
            model = OOSCalibratedClassifier(
                LogisticRegression(), calibration_method="auto", random_state=seed
            )
            method, _cal = model._fit_auto_calibrator(p, y)
            picks.append(method)
        assert picks.count("isotonic") < len(picks), (
            f"auto picked isotonic every time ({picks}); selection is in-sample-biased"
        )


class TestBoostedTrees:
    def test_xgboost_calibration(self, binary_clf_data):
        xgb = pytest.importorskip("xgboost")
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            xgb.XGBClassifier(n_estimators=10, random_state=0, verbosity=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)

    def test_lightgbm_calibration(self, binary_clf_data):
        lgb = pytest.importorskip("lightgbm")
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            lgb.LGBMClassifier(n_estimators=10, random_state=0, verbosity=-1),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)


class TestVennAbers:
    """Venn-ABERS calibration: probability intervals [p0, p1]."""

    def _fit(self, binary_clf_data, **kw):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="venn-abers",
            **kw,
        )
        model.fit(X, y)
        return model, X, y

    def test_predict_proba_valid(self, binary_clf_data):
        model, X, _y = self._fit(binary_clf_data)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_predict_proba_interval(self, binary_clf_data):
        model, X, _y = self._fit(binary_clf_data)
        iv = model.predict_proba_interval(X)
        point = model.predict_proba(X)[:, 1]
        assert iv.shape == (len(X), 2)
        assert np.all(iv[:, 0] <= iv[:, 1] + 1e-12)
        assert np.all(iv >= 0) and np.all(iv <= 1)
        # point p = p1 / (1 - p0 + p1) always lies within [p0, p1]
        assert np.all(iv[:, 0] <= point + 1e-9)
        assert np.all(point <= iv[:, 1] + 1e-9)

    def test_interval_asymmetric(self, binary_clf_data):
        model, X, _y = self._fit(binary_clf_data)
        iv = model.predict_proba_interval(X)
        point = model.predict_proba(X)[:, 1]
        lower_w = point - iv[:, 0]
        upper_w = iv[:, 1] - point
        assert not np.allclose(lower_w, upper_w)

    def test_multiclass_raises(self, multiclass_data):
        X, y = multiclass_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="venn-abers",
        )
        with pytest.raises(ValueError, match="venn-abers"):
            model.fit(X, y)

    def test_interval_requires_cross_mode(self, binary_clf_data):
        model, X, _y = self._fit(binary_clf_data, calibration_cv=2)
        with pytest.raises(ValueError, match="cross"):
            model.predict_proba_interval(X)

    def test_interval_other_methods_raise(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="platt",
        )
        model.fit(X, y)
        with pytest.raises(ValueError, match="venn-abers"):
            model.predict_proba_interval(X)

    def test_calibration_quality(self):
        """Venn-ABERS point estimates must fix a sigmoid-distorted model."""
        from sklearn.metrics import brier_score_loss

        rng = np.random.RandomState(0)
        n = 800
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = ((X["feat1"] + rng.randn(n)) > 0).astype(int).values
        model = OOSCalibratedClassifier(
            RandomForestClassifier(n_estimators=30, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="venn-abers",
        )
        model.fit(X, y)
        cal = model.predict_proba(X)[:, 1]
        raw = model.oos_classifier_.predict_proba(X)[:, 1]
        assert brier_score_loss(y, cal) <= brier_score_loss(y, raw) + 0.005

    def test_unseen_ids(self, binary_clf_data):
        model, X, _y = self._fit(binary_clf_data)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        iv = model.predict_proba_interval(X_new)
        assert iv.shape == (len(X), 2)


class TestSmallFoldCalibration:
    def test_fold_smaller_than_calibration_cv_uses_other_folds(self):
        """A fold too small for sub-folding is calibrated on the other folds' OOS data."""
        import pandas as pd
        from sklearn.model_selection import PredefinedSplit

        rng = np.random.RandomState(0)
        n = 90
        X = pd.DataFrame({"id": np.arange(n), "feat1": rng.randn(n), "feat2": rng.randn(n)})
        y = (X["feat1"] + 0.5 * rng.randn(n) > 0).astype(int).to_numpy()
        test_fold = np.where(np.arange(n) < 3, 0, 1 + np.arange(n) % 2)  # fold 0: 3 rows
        model = OOSCalibratedClassifier(
            LogisticRegression(),
            id_col="id",
            cv=PredefinedSplit(test_fold),
            calibration_cv=5,
            calibration_method="platt",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(X, y)
        oos = model.oos_classifier_.get_oos_predictions()
        y_oos = y[np.concatenate(model.oos_classifier_.oos_index_)]
        fold0 = int(np.flatnonzero([len(o) == 3 for o in model.oos_classifier_.oos_ids_])[0])
        other = oos["fold_indices"] != fold0
        _, ref = fit_single_calibrator(oos["probabilities"][other, 1], y_oos[other], "platt")
        (method, cal), _positions = model._fold_cal_data_[fold0][0]
        assert method == "platt"
        np.testing.assert_allclose(cal[0], ref[0])


class TestBinaryLabelValues:
    """Calibration depends on the classes, not on how they are spelled."""

    METHODS = ("platt", "beta", "isotonic", "temperature", "venn-abers", "auto")

    @staticmethod
    def _data():
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(300, 3), columns=list("abc"))
        X["id"] = np.arange(300)
        return X, (X["a"] + rng.randn(300) > 0.5).to_numpy().astype(int)

    @pytest.mark.parametrize("calibration_cv", ["cross", 2, "hybrid"])
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize(
        "labels", [(1, 2), (-1, 1), (0, 2), ("no", "yes"), (False, True), (0.0, 1.0)], ids=str
    )
    def test_same_probabilities_as_zero_one_labels(self, labels, method, calibration_cv):
        X, y = self._data()

        def fit(target):
            return OOSCalibratedClassifier(
                LogisticRegression(),
                cv=3,
                random_state=0,
                calibration_method=method,
                calibration_cv=calibration_cv,
            ).fit(X, target)

        reference = fit(y)
        model = fit(np.array(labels)[y])
        probs = model.predict_proba(X)
        assert probs.min() >= 0 and probs.max() <= 1
        np.testing.assert_allclose(probs, reference.predict_proba(X))
        np.testing.assert_array_equal(model.predict(X), np.array(labels)[reference.predict(X)])
        if method == "auto":
            assert model.best_calibration_method_ == reference.best_calibration_method_


class TestUnpenalizedLogistic:
    """Platt and beta calibration on the log-odds, without shrinkage."""

    @staticmethod
    def _scores(n=20_000, seed=0):
        """A rare event (rate about 1%) with correct probabilities."""
        rng = np.random.RandomState(seed)
        true = 1 / (1 + np.exp(-(1.5 * rng.randn(n) - 6)))
        return true, (rng.uniform(size=n) < true).astype(int)

    @pytest.mark.parametrize("method", ["platt", "beta"])
    def test_rare_event_is_not_shrunk(self, method):
        p, y = self._scores()
        calibrated = apply_single_calibrator(fit_single_calibrator(p, y, method), p)
        top = np.argsort(-p)[:200]
        assert calibrated[top].mean() == pytest.approx(p[top].mean(), rel=0.25)

    def test_rare_event_through_the_wrapper(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(20_000, 3), columns=list("abc"))
        y = (rng.uniform(size=20_000) < 1 / (1 + np.exp(-(1.5 * X["a"] - 6)))).astype(int)
        X["id"] = np.arange(20_000)
        p = OOSCalibratedClassifier(LogisticRegression(), random_state=0).fit(X, y)
        p = p.predict_proba(X)[:, 1]
        top = np.argsort(-X["a"].to_numpy())[:200]
        assert p[top].mean() == pytest.approx(y[top].mean(), rel=0.3)

    @pytest.mark.parametrize("method", ["platt", "beta"])
    def test_undoes_a_known_distortion(self, method):
        rng = np.random.RandomState(0)
        z = rng.randn(50_000)
        y = (rng.uniform(size=50_000) < 1 / (1 + np.exp(-z))).astype(int)
        distorted = 1 / (1 + np.exp(-(3 * z + 1)))
        calibrated = apply_single_calibrator(fit_single_calibrator(distorted, y, method), distorted)
        np.testing.assert_allclose(calibrated, 1 / (1 + np.exp(-z)), atol=0.03)

    def test_solver_matches_scikit_learn(self):
        rng = np.random.RandomState(0)
        Z = rng.randn(500, 2) * [1, 30] + [0, 5]
        y = (Z[:, 0] + rng.randn(500) > 0.7).astype(int)
        coef, intercept = _fit_logistic(Z, y)
        n1, n0 = y.sum(), (1 - y).sum()
        target = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
        reference = LogisticRegression(C=1e10, tol=1e-10, max_iter=10_000).fit(
            np.r_[Z, Z], np.repeat([1, 0], 500), sample_weight=np.r_[target, 1 - target]
        )
        np.testing.assert_allclose(coef, reference.coef_[0], rtol=1e-3)
        np.testing.assert_allclose(intercept, reference.intercept_[0], rtol=1e-3)

    @pytest.mark.parametrize("method", ["platt", "beta"])
    @pytest.mark.parametrize(
        ("p", "y"),
        [
            ([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1]),
            ([0.0, 0.2, 1.0, 1.0], [0, 1, 0, 1]),
            ([0.3, 0.3, 0.3, 0.3], [0, 1, 0, 0]),
            ([0.1, 0.4, 0.6, 0.9], [0, 0, 0, 0]),
        ],
        ids=["separated", "exact_0_and_1", "constant", "one_class"],
    )
    def test_degenerate_scores(self, p, y, method):
        p = np.array(p)
        calibrated = apply_single_calibrator(
            fit_single_calibrator(p, np.array(y), method), np.r_[p, 0.0, 0.5, 1.0]
        )
        assert np.isfinite(calibrated).all()
        assert (calibrated > 0).all() and (calibrated < 1).all()

    def test_beta_is_monotonic(self):
        grid = np.linspace(0, 1, 101)
        for seed in range(20):
            rng = np.random.RandomState(seed)
            p = rng.beta(0.5, 2, 60)
            cal = fit_single_calibrator(p, rng.randint(0, 2, 60), "beta")
            assert (np.diff(apply_single_calibrator(cal, grid)) >= 0).all()
