"""Tests for routing and distribution-shift diagnostics."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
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
            "n_unscored": 0,
            "new_rows": "global",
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
        np.testing.assert_array_equal(model.predict(X), oos["prediction"])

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
