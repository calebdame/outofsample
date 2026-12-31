"""Weights in calibrators, several outputs, rare classes, odd outputs and saved scoring."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, r2_score
from sklearn.model_selection import PredefinedSplit, TimeSeriesSplit
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalQuantileRegressor,
    OOSRegressor,
    OOSTransformer,
    load_model,
    predict_oos,
    save_model,
)
from outofsample._calibration import apply_single_calibrator, fit_single_calibrator
from outofsample._intervals import conformal_quantile, conformal_ranks

METHODS = ["platt", "beta", "isotonic", "temperature", "venn-abers"]


def _frame(n=300, k=4, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, k), columns=[f"f{i}" for i in range(k)])
    X["id"] = np.arange(n)
    return X, rng


class TestCalibratorWeights:
    @pytest.mark.parametrize("method", METHODS)
    def test_integer_weights_equal_repeated_rows(self, method):
        rng = np.random.RandomState(0)
        p = rng.uniform(size=200)
        y = (rng.uniform(size=200) < p).astype(int)
        # Mean 1, because Platt's smoothing and Venn-ABERS count rows
        w = np.tile([0, 1, 2, 1], 50)
        weighted = fit_single_calibrator(p, y, method, w * 200 / w.sum())
        repeated = fit_single_calibrator(np.repeat(p, w), np.repeat(y, w), method)
        grid = np.linspace(0.05, 0.95, 40)
        np.testing.assert_allclose(
            apply_single_calibrator(weighted, grid),
            apply_single_calibrator(repeated, grid),
            atol=0.04,
        )

    @pytest.mark.parametrize("method", [*METHODS, "auto"])
    def test_calibration_keeps_the_weighted_prevalence(self, method):
        X, rng = _frame(2000)
        y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-(X["f0"] - 2)))).astype(int).to_numpy()
        weight = np.where(y == 1, 5.0, 1.0)
        for calibration_cv in ("cross", 2)[: 2 if method == "beta" else 1]:
            model = OOSCalibratedClassifier(
                LogisticRegression(),
                calibration_method=method,
                calibration_cv=calibration_cv,
                random_state=0,
            ).fit(X, y, sample_weight=weight)
            mean = np.average(model.predict_proba(X)[:, 1], weights=weight)
            assert mean == pytest.approx(np.average(y, weights=weight), abs=0.03)


class TestSeveralOutputs:
    @staticmethod
    def _data(n=103):
        X, rng = _frame(n)
        first = np.where(X["f0"] > 0.5, 2, (X["f0"] > -0.5).astype(int))
        return X, np.column_stack([first, (X["f1"] + 0.3 * rng.randn(n) > 0).astype(int)])

    def test_classifier_with_uneven_folds(self, tmp_path):
        X, y = self._data()
        model = OOSClassifier(MultiOutputClassifier(LogisticRegression()), cv=5, random_state=0)
        model.fit(X, y)
        assert [c.tolist() for c in model.classes_] == [[0, 1, 2], [0, 1]]
        probs = model.predict_proba(X)
        oos = model.get_oos_predictions()
        np.testing.assert_array_equal(oos[["prediction_0", "prediction_1"]], model.predict(X))
        for k, (expected, n_classes) in enumerate(zip(probs, (3, 2), strict=True)):
            assert expected.shape == (103, n_classes)
            stored = oos[[f"probability_{k}_{c}" for c in range(n_classes)]]
            np.testing.assert_allclose(stored, expected)
        overall = model.cv_results_["overall"]["accuracy"]
        assert overall == pytest.approx((model.predict(X) == y).mean())
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        assert [c.tolist() for c in loaded.classes_] == [[0, 1, 2], [0, 1]]
        np.testing.assert_allclose(loaded.predict_proba(X)[0], probs[0])

    def test_regressor_metrics(self):
        X, rng = _frame()
        y = np.column_stack([X["f0"], 2 * X["f1"]]) + 0.1 * rng.randn(300, 2)
        scoring = {"r2": "r2", "own": lambda a, b: float(np.abs(a - b).max())}
        model = OOSRegressor(LinearRegression(), random_state=0, scoring=scoring).fit(X, y)
        overall = model.cv_results_["overall"]
        assert overall["r2"] == pytest.approx(r2_score(y, model.predict(X)))
        assert overall["own"] == pytest.approx(np.abs(y - model.predict(X)).max())
        assert "r2" in OOSRegressor(LinearRegression()).fit(X, y).cv_results_["overall"]

    def test_predict_oos_and_refresh(self):
        X, y = self._data(150)
        estimator = MultiOutputClassifier(LogisticRegression())
        result = predict_oos(estimator, X, y, cv=3, random_state=0)
        assert [p.shape for p in result["probabilities"]] == [(150, 3), (150, 2)]
        model = OOSClassifier(estimator, cv=3, random_state=0).fit(X[:120], y[:120])
        model.refresh(X, y)
        assert len(model.get_oos_predictions()) == 150


class TestRareClasses:
    @staticmethod
    def _fold_without_a_class():
        X, _rng = _frame(300)
        y = np.digitize(X["f0"], [-0.3, 0.7])
        # Every row of class 1 is in fold 0, so its model does not know the class
        fold = np.where(y == 1, 0, 1 + np.arange(300) % 2)
        fold[:20] = 0
        return X, y, PredefinedSplit(fold)

    def test_decision_function(self):
        X, y, cv = self._fold_without_a_class()
        model = OOSClassifier(LinearSVC(), cv=cv).fit(X, y)
        values = model.decision_function(X)
        assert values.shape == (300, 3)
        lacking = model.id_to_fold_
        in_fold_0 = np.array([lacking[i] == 0 for i in X["id"]])
        assert (values[in_fold_0, 1] == np.finfo(float).min).all()
        np.testing.assert_array_equal(values.argmax(axis=1), model.predict(X))

    def test_ovo_is_refused_clearly(self):
        """Five classes have ten pairs, four have six: no way to match them."""
        X, _rng = _frame(300)
        y = np.digitize(X["f0"], [-0.8, -0.2, 0.3, 0.9])
        fold = np.where(y == 4, 0, 1 + np.arange(300) % 2)
        model = OOSClassifier(SVC(decision_function_shape="ovo"), cv=PredefinedSplit(fold))
        with pytest.raises(ValueError, match="no column per class"):
            model.fit(X, y).decision_function(X)

    @pytest.mark.parametrize("calibration_cv", ["cross", 3])
    @pytest.mark.parametrize("method", [*METHODS, "auto"])
    def test_calibration_with_four_positives(self, method, calibration_cv):
        X, _rng = _frame(200)
        y = np.zeros(200, dtype=int)
        y[np.argsort(-X["f0"].to_numpy())[:4]] = 1
        model = OOSCalibratedClassifier(
            LogisticRegression(),
            cv=4,
            random_state=0,
            calibration_method=method,
            calibration_cv=calibration_cv,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            probs = model.fit(X, y).predict_proba(X)
        assert np.isfinite(probs).all()
        np.testing.assert_allclose(probs.sum(axis=1), 1)


class TestTransformerOutput:
    def test_strings(self):
        X = pd.DataFrame({"id": np.arange(60), "c": np.tile(["a", "long value", np.nan], 20)})
        X["c"] = X["c"].astype(object).where(X["c"] != "nan", np.nan)
        model = OOSTransformer(SimpleImputer(strategy="most_frequent"), random_state=0)
        out = model.fit_transform(X)
        assert set(out[:, 0]) == {"a", "long value"}
        np.testing.assert_array_equal(model.transform(X), out)

    def test_frames(self):
        X, _rng = _frame(60)
        model = OOSTransformer(StandardScaler().set_output(transform="pandas"), random_state=0)
        out = model.fit_transform(X)
        expected = OOSTransformer(StandardScaler(), random_state=0).fit_transform(X)
        np.testing.assert_allclose(out, expected)
        np.testing.assert_allclose(model.transform(X), expected)
        assert model.set_output(transform="pandas").transform(X).shape == (60, 4)

    def test_rows_never_held_out_are_missing(self):
        X, _rng = _frame(60)
        model = OOSTransformer(StandardScaler(), cv=TimeSeriesSplit(2), strict=False)
        with pytest.warns(UserWarning, match="never held out"):
            out = model.fit_transform(X)
        assert np.isnan(out[:20]).all() and np.isfinite(out[20:]).all()

    def test_folds_with_different_columns(self):
        X = pd.DataFrame({"id": np.arange(60), "c": ["rare", *["x", "y"] * 29, "x"]})
        model = OOSTransformer(OneHotEncoder(handle_unknown="ignore"), random_state=0)
        with pytest.raises(ValueError, match="different numbers of columns"):
            model.fit(X)


class TestSavedModels:
    def test_version_and_reserved_names(self, tmp_path):
        X, _rng = _frame(60)
        y = (X["f0"] > 0).astype(int)
        model = OOSCalibratedClassifier(LogisticRegression(), cv=3).fit(X, y)
        for name in ("final", "step_1", "RF"):
            save_model(model, tmp_path / name, name=name)
            assert load_model(tmp_path / name).score(X, y) == model.score(X, y)
            load_model(tmp_path / name, name=name)
        save_model(model, tmp_path / "RF", name="RF", version="v2")
        with pytest.raises(ValueError, match="Multiple models"):
            load_model(tmp_path / "RF", name="RF")
        load_model(tmp_path / "RF", name="RF", version="v2")
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "RF", name="other")

    @pytest.mark.parametrize("fmt", ["joblib", "skops"])
    def test_scoring_is_kept(self, tmp_path, fmt):
        if fmt == "skops":
            pytest.importorskip("skops")
        X, _rng = _frame(90)
        y = (X["f0"] > 0).astype(int).to_numpy()
        model = OOSClassifier(LogisticRegression(), scoring=["roc_auc"], random_state=0)
        save_model(model.fit(X[:60], y[:60]), tmp_path, format=fmt)
        loaded = load_model(tmp_path)
        assert list(loaded.refresh(X, y).cv_results_["overall"]) == ["roc_auc"]

    def test_scoring_functions(self, tmp_path):
        X, _rng = _frame(60)
        y = (X["f0"] > 0).astype(int).to_numpy()
        model = OOSClassifier(LogisticRegression(), scoring={"acc": accuracy_score}).fit(X, y)
        save_model(model, tmp_path)
        assert load_model(tmp_path).scoring == {"acc": accuracy_score}


class TestSmallNumbers:
    @pytest.mark.parametrize(("n", "alpha", "rank"), [(9, 0.7, 3), (19, 0.05, 19), (9, 0.1, 9)])
    def test_conformal_rank_without_rounding_error(self, n, alpha, rank):
        assert conformal_quantile(np.arange(1, n + 1), alpha) == rank
        assert conformal_ranks(n, alpha)[1] == rank

    def test_ranks_for_many_sizes(self):
        from fractions import Fraction
        from math import ceil, floor

        for n in range(1, 400):
            for percent in (1, 5, 10, 20, 30, 70):
                exact = Fraction(percent, 100) * (n + 1)
                expected = (floor(exact), ceil(n + 1 - exact))
                assert conformal_ranks(n, percent / 100) == expected

    def test_log_loss_has_its_usual_sign(self):
        X, rng = _frame()
        y = (X["f0"] + rng.randn(300) > 0).astype(int).to_numpy()
        model = OOSClassifier(
            LogisticRegression(), random_state=0, scoring=["log_loss", "neg_log_loss"]
        ).fit(X, y)
        overall = model.cv_results_["overall"]
        assert overall["log_loss"] == pytest.approx(log_loss(y, model.predict_proba(X)))
        assert overall["neg_log_loss"] == -overall["log_loss"]

    def test_cqr_point_prediction_with_infinite_margins(self):
        X, _rng = _frame(40)
        model = OOSConformalQuantileRegressor(
            lower_estimator=LinearRegression(), upper_estimator=LinearRegression(), alpha=0.01
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(X, 2 * X["f0"])
        assert np.isinf(model.predict_interval(X)).all()
        np.testing.assert_allclose(model.predict(X), 2 * X["f0"], atol=1e-8)

    def test_id_column_is_no_feature_with_explicit_ids(self):
        X, _rng = _frame(60)
        y = (X["f0"] > 0).astype(int)
        forest = RandomForestClassifier(5, random_state=0)
        model = OOSClassifier(forest, random_state=0).fit(X, y, ids=X["id"])
        assert list(model.feature_names_in_) == ["f0", "f1", "f2", "f3"]
        np.testing.assert_array_equal(model.predict(X, ids=X["id"]), model.predict(X))
