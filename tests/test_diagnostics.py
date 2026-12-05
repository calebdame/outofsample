"""Tests for routing and distribution-shift diagnostics."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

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
    OOSTransformer,
    classifier_two_sample_test,
    drift_report,
    load_model,
    routing_report,
    save_model,
)
from outofsample._prediction import routing_stats

N_SEEN = 50
N_NEW = 30


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    n = 200
    X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n), "b": rng.randn(n)})
    y = (X["a"] + 0.5 * rng.randn(n) > 0).astype(int).to_numpy()
    return X, y


@pytest.fixture
def mixed(data):
    """First N_SEEN training rows plus N_NEW rows with unseen IDs."""
    X, _ = data
    new = X.iloc[:N_NEW].assign(id=np.arange(10_000, 10_000 + N_NEW))
    return pd.concat([X.iloc[:N_SEEN], new], ignore_index=True)


def _expected_fold_counts(id_to_fold, ids, n_folds):
    counts = dict.fromkeys(range(n_folds), 0)
    for id_ in ids:
        if id_ in id_to_fold:
            counts[id_to_fold[id_]] += 1
    return counts


def _check_report(report, model_id_to_fold, ids, n_folds):
    assert report["n_rows"] == N_SEEN + N_NEW
    assert report["n_seen"] == N_SEEN
    assert report["n_general"] == N_NEW
    assert report["share_general"] == pytest.approx(N_NEW / (N_SEEN + N_NEW))
    assert report["fold_counts"] == _expected_fold_counts(model_id_to_fold, ids, n_folds)


class TestRoutingStats:
    def test_counts(self):
        stats = routing_stats(np.array([-1, 0, 0, 2, -1, -1]), 3)
        assert stats == {
            "n_rows": 6,
            "n_seen": 3,
            "n_general": 3,
            "share_general": 0.5,
            "fold_counts": {0: 2, 1: 0, 2: 1},
        }

    def test_no_folds(self):
        stats = routing_stats(np.array([0, -1]), None)
        assert stats["fold_counts"] == {}
        assert stats["n_general"] == 1


class TestRoutingReport:
    def test_classifier_exact(self, data, mixed):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        report = routing_report(model, mixed)
        _check_report(report, model.id_to_fold_, mixed["id"].tolist(), 4)

    def test_does_not_predict(self, data, mixed):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        routing_report(model, mixed)
        assert not hasattr(model, "last_routing_")

    def test_explicit_ids(self, data, mixed):
        X, y = data
        model = OOSRegressor(LinearRegression(), id_col=None, cv=3).fit(
            X.drop(columns="id"), y, ids=X["id"]
        )
        report = routing_report(model, mixed.drop(columns="id"), ids=mixed["id"])
        _check_report(report, model.id_to_fold_, mixed["id"].tolist(), 3)

    def test_all_seen_and_all_new(self, data):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=5, random_state=0).fit(X, y)
        assert routing_report(model, X)["share_general"] == 0.0
        assert routing_report(model, X.assign(id=X["id"] + 10**6))["share_general"] == 1.0

    def test_id_type_mismatch_strict(self, data):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=3).fit(X, y)
        with pytest.raises(ValueError, match="Prediction IDs are string"):
            routing_report(model, X.assign(id=X["id"].astype(str)))

    def test_not_a_wrapper(self, data):
        X, y = data
        with pytest.raises(TypeError, match="not a fitted outofsample wrapper"):
            routing_report(LogisticRegression().fit(X, y), X)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: OOSCalibratedClassifier(LogisticRegression(), cv=4, random_state=0),
            lambda: OOSTransformer(StandardScaler(), cv=4, random_state=0),
            lambda: OOSPipeline(
                [("scale", StandardScaler()), ("clf", LogisticRegression())],
                cv=4,
                random_state=0,
            ),
            lambda: OOSPUClassifier(LogisticRegression(), cv=4, random_state=0),
            lambda: OOSPUClassifier(
                LogisticRegression(), cv=4, method="weighted", c_estimator="e1", random_state=0
            ),
        ],
    )
    def test_composites(self, data, mixed, make):
        X, y = data
        model = make().fit(X, y)
        report = routing_report(model, mixed)
        assert report["n_general"] == N_NEW
        assert report["n_seen"] == N_SEEN
        assert sum(report["fold_counts"].values()) == N_SEEN
        assert len(report["fold_counts"]) == 4

    def test_conformal(self, data, mixed):
        X, _ = data
        model = OOSConformalRegressor(LinearRegression(), cv=4, random_state=0)
        model.fit(X, X["a"] * 2)
        report = routing_report(model, mixed)
        _check_report(report, model.id_to_fold_, mixed["id"].tolist(), 4)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: OOSConformalClassifier(LogisticRegression(), cv=4, random_state=0),
            lambda: OOSStackingClassifier(
                estimators=[("lr", LogisticRegression())], cv=4, random_state=0
            ),
            lambda: OOSConformalQuantileRegressor(
                GradientBoostingRegressor(n_estimators=10, max_depth=2), cv=4, random_state=0
            ),
        ],
        ids=["sets", "stacking", "cqr"],
    )
    def test_newer_wrappers(self, data, mixed, make):
        X, y = data
        model = make()
        target = X["a"].to_numpy() if isinstance(model, OOSConformalQuantileRegressor) else y
        model.fit(X, target)
        assert not hasattr(model, "last_routing_")  # fit does not record
        report = routing_report(model, mixed)
        _check_report(report, model.id_to_fold_, mixed["id"].tolist(), 4)
        if isinstance(model, OOSConformalQuantileRegressor):
            model.predict_interval(mixed)
        elif isinstance(model, OOSConformalClassifier):
            model.predict_set(mixed)
        else:
            model.predict_proba(mixed)
        assert model.last_routing_ == report

    def test_bagging_pu(self, data, mixed):
        X, y = data
        model = OOSPUClassifier(LogisticRegression(), cv=3, method="bagging", random_state=0)
        model.fit(X, y)
        report = routing_report(model, mixed)
        assert report["n_general"] == N_NEW
        assert report["n_seen"] == N_SEEN
        assert report["fold_counts"] == {}

    def test_loaded_model(self, data, mixed, tmp_path):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        save_model(model, tmp_path, name="m", version="v1")
        loaded = load_model(tmp_path, name="m", version="v1")
        assert routing_report(loaded, mixed) == routing_report(model, mixed)
        loaded.predict(mixed)
        assert loaded.last_routing_ == routing_report(model, mixed)


class TestLastRouting:
    def test_predict_methods(self, data, mixed):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        assert not hasattr(model, "last_routing_")  # fit does not record
        expected = routing_report(model, mixed)
        for method in ("predict", "predict_proba", "decision_function"):
            vars(model).pop("last_routing_", None)
            getattr(model, method)(mixed)
            assert model.last_routing_ == expected

    def test_reflects_latest_call(self, data, mixed):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        model.predict(mixed)
        model.predict(X)
        assert model.last_routing_["n_general"] == 0
        assert model.last_routing_["n_rows"] == len(X)

    def test_predictions_unchanged(self, data, mixed):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        oos = model.get_oos_predictions()
        order = np.argsort(oos["ids"])
        np.testing.assert_array_equal(model.predict(X), oos["predictions"][order])

    def test_transform(self, data, mixed):
        X, y = data
        model = OOSTransformer(StandardScaler(), cv=4, random_state=0).fit(X, y)
        model.transform(mixed)
        assert model.last_routing_ == routing_report(model, mixed)

    def test_composites(self, data, mixed):
        X, y = data
        cal = OOSCalibratedClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        cal.predict_proba(mixed)
        assert cal.last_routing_ == routing_report(cal, mixed)

        conf = OOSConformalRegressor(LinearRegression(), cv=4, random_state=0)
        conf.fit(X, X["a"] * 2)
        conf.predict_interval(mixed)
        assert conf.last_routing_ == routing_report(conf, mixed)

        pipe = OOSPipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression())], cv=4, random_state=0
        ).fit(X, y)
        pipe.predict(mixed)
        assert pipe.last_routing_ == routing_report(pipe, mixed)
        step = pipe.transformers_[0][1]
        assert step.last_routing_["n_general"] == N_NEW

    @pytest.mark.parametrize("method", ["elkan-noto", "bagging"])
    def test_pu(self, data, mixed, method):
        X, y = data
        model = OOSPUClassifier(LogisticRegression(), cv=3, method=method, random_state=0)
        model.fit(X, y)
        assert not hasattr(model, "last_routing_")  # fit's internal scoring is not recorded
        model.predict_proba(mixed)
        assert model.last_routing_ == routing_report(model, mixed)

    def test_refit_clears_and_clone_pickle(self, data, mixed, tmp_path):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        model.predict(mixed)
        restored = pickle.loads(pickle.dumps(model))
        assert restored.last_routing_ == model.last_routing_
        assert not hasattr(clone(model), "last_routing_")
        save_model(model, tmp_path, name="m", version="v1")  # not persisted, does not break saving
        assert not hasattr(load_model(tmp_path, name="m", version="v1"), "last_routing_")
        model.fit(X, y)
        assert not hasattr(model, "last_routing_")


class TestDriftReport:
    def _frame(self, n, rng, shift=0.0, cat_probs=(0.5, 0.3, 0.2)):
        return pd.DataFrame(
            {
                "id": np.arange(n),
                "x": rng.randn(n) + shift,
                "z": rng.randn(n),
                "cat": rng.choice(["a", "b", "c"], size=n, p=list(cat_probs)),
            }
        )

    def test_same_distribution(self):
        rng = np.random.RandomState(1)
        ref, cur = self._frame(4000, rng), self._frame(4000, rng)
        report = drift_report(ref, cur, id_col="id")
        assert list(report["feature"]) == ["x", "z", "cat"]
        assert list(report["kind"]) == ["numeric", "numeric", "categorical"]
        assert (report["psi"] < 0.02).all()
        assert (report["p_value"] > 0.001).all()
        assert (report["severity"] == "none").all()
        assert list(report["test"]) == ["ks", "ks", "chi2"]

    def test_numeric_shift_flagged(self):
        rng = np.random.RandomState(2)
        ref, cur = self._frame(3000, rng), self._frame(3000, rng, shift=1.0)
        report = drift_report(ref, cur, id_col="id").set_index("feature")
        assert report.loc["x", "severity"] == "major"
        assert report.loc["x", "p_value"] < 1e-10
        assert report.loc["z", "severity"] == "none"

    def test_categorical_shift_flagged(self):
        rng = np.random.RandomState(3)
        ref = self._frame(3000, rng)
        cur = self._frame(3000, rng, cat_probs=(0.1, 0.3, 0.6))
        report = drift_report(ref, cur, id_col="id").set_index("feature")
        assert report.loc["cat", "severity"] == "major"
        assert report.loc["cat", "p_value"] < 1e-10
        assert report.loc["x", "severity"] == "none"

    def test_new_category_and_missing(self):
        ref = pd.DataFrame({"c": ["a", "b"] * 500, "v": np.arange(1000.0)})
        cur = ref.copy()
        cur.loc[:299, "c"] = "new"
        cur.loc[:199, "v"] = np.nan
        report = drift_report(ref, cur).set_index("feature")
        assert report.loc["c", "psi"] > 0.25
        assert report.loc["v", "missing_reference"] == 0.0
        assert report.loc["v", "missing_current"] == pytest.approx(0.2)
        assert report.loc["v", "missing_delta"] == pytest.approx(0.2)
        assert report.loc["v", "psi"] > 0.25

    def test_psi_known_value(self):
        # Two bins (median split), proportions 0.5/0.5 vs 0.8/0.2
        ref = pd.DataFrame({"v": np.r_[np.zeros(50), np.ones(50)]})
        cur = pd.DataFrame({"v": np.r_[np.zeros(80), np.ones(20)]})
        report = drift_report(ref, cur, bins=2)
        expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
        assert report.loc[0, "psi"] == pytest.approx(expected)

    def test_model_drops_id_and_group(self, data):
        X, y = data
        X = X.assign(g=np.arange(len(X)) % 20)
        model = OOSClassifier(LogisticRegression(), cv=4, group_col="g", random_state=0)
        model.fit(X, y)
        report = drift_report(X, X, model=model)
        assert list(report["feature"]) == ["a", "b"]

    def test_ndarray_and_datetime(self):
        rng = np.random.RandomState(4)
        report = drift_report(rng.randn(500, 2), rng.randn(500, 2) + np.array([0, 2]))
        assert list(report["severity"]) == ["none", "major"]
        dates = pd.date_range("2024-01-01", periods=400, freq="D")
        ref = pd.DataFrame({"d": dates[:200]})
        cur = pd.DataFrame({"d": dates[200:]})
        assert drift_report(ref, cur).loc[0, "severity"] == "major"

    def test_missing_column_and_bins(self):
        ref = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]})
        with pytest.raises(ValueError, match="missing reference columns"):
            drift_report(ref, ref[["a"]])
        with pytest.raises(ValueError, match="bins"):
            drift_report(ref, ref, bins=1)


class TestClassifierTwoSampleTest:
    def test_null_auc_near_half(self):
        rng = np.random.RandomState(5)
        ref = pd.DataFrame({"x": rng.randn(1500), "z": rng.randn(1500)})
        cur = pd.DataFrame({"x": rng.randn(1500), "z": rng.randn(1500)})
        result = classifier_two_sample_test(ref, cur, random_state=0)
        assert abs(result["auc"] - 0.5) < 0.05
        assert result["p_value"] > 0.001
        assert result["n_reference"] == result["n_current"] == 1500
        assert result["top_features"] is None

    def test_shift_detected(self):
        rng = np.random.RandomState(6)
        ref = pd.DataFrame({"x": rng.randn(1000), "z": rng.randn(1000)})
        cur = pd.DataFrame({"x": rng.randn(1000) + 1.5, "z": rng.randn(1000)})
        result = classifier_two_sample_test(ref, cur, random_state=0)
        assert result["auc"] > 0.8
        assert result["p_value"] < 1e-10

    def test_interaction_shift_missed_by_marginals(self):
        # Same marginals, flipped correlation: only a joint test sees it
        rng = np.random.RandomState(7)
        x1 = rng.randn(2000)
        ref = pd.DataFrame({"x": x1, "z": x1 + 0.1 * rng.randn(2000)})
        x2 = rng.randn(2000)
        cur = pd.DataFrame({"x": x2, "z": -x2 + 0.1 * rng.randn(2000)})
        assert (drift_report(ref, cur)["severity"] == "none").all()
        assert classifier_two_sample_test(ref, cur, random_state=0)["auc"] > 0.9

    def test_deterministic(self):
        rng = np.random.RandomState(8)
        ref = pd.DataFrame({"x": rng.randn(400), "c": rng.choice(["a", "b"], 400)})
        cur = pd.DataFrame({"x": rng.randn(400) + 0.3, "c": rng.choice(["a", "b"], 400)})
        r1 = classifier_two_sample_test(ref, cur, random_state=3)
        r2 = classifier_two_sample_test(ref, cur, random_state=3)
        assert r1["auc"] == r2["auc"]
        assert r1["p_value"] == r2["p_value"]

    def test_custom_estimator_importances_and_model(self, data):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=4, random_state=0).fit(X, y)
        cur = X.assign(a=X["a"] + 3, id=X["id"] + 10_000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = classifier_two_sample_test(
                X,
                cur,
                model=model,
                estimator=RandomForestClassifier(n_estimators=50, random_state=0),
                random_state=0,
            )
        assert result["auc"] > 0.95
        assert list(result["top_features"].index) == ["a", "b"]

    def test_decision_function_estimator(self):
        from sklearn.svm import LinearSVC

        rng = np.random.RandomState(9)
        ref = pd.DataFrame({"x": rng.randn(300)})
        cur = pd.DataFrame({"x": rng.randn(300) + 2})
        result = classifier_two_sample_test(ref, cur, estimator=LinearSVC(), random_state=0)
        assert result["auc"] > 0.85
        assert list(result["top_features"].index) == ["x"]
