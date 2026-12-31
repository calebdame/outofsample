"""``new_rows``: one global model, or the average of the fold models."""

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSSearch,
    OOSStackingClassifier,
    OOSStackingRegressor,
    OOSTransformer,
    TimeFolds,
    get_untrusted_types,
    load_model,
    routing_report,
    save_model,
)

TREE = DecisionTreeClassifier(max_depth=4, random_state=0)
TREE_REG = DecisionTreeRegressor(max_depth=4, random_state=0)
STACK = [("t", TREE), ("lr", LogisticRegression())]
WRAPPERS = {
    "classifier": (OOSClassifier(TREE), "predict_proba"),
    "labels": (OOSClassifier(TREE), "predict"),
    "votes": (OOSClassifier(LinearSVC(random_state=0)), "predict"),
    "decision": (OOSClassifier(LinearSVC(random_state=0)), "decision_function"),
    "regressor": (OOSRegressor(TREE_REG), "predict"),
    "calibrated": (OOSCalibratedClassifier(TREE), "predict_proba"),
    "calibrated_sub_folds": (OOSCalibratedClassifier(TREE, calibration_cv=2), "predict_proba"),
    "sets": (OOSConformalClassifier(TREE, alpha=0.2), "predict_set"),
    "conformal": (OOSConformalRegressor(TREE_REG, alpha=0.2), "predict_interval"),
    "normalized": (OOSConformalRegressor(TREE_REG, normalize=True), "predict_interval"),
    "cv_plus": (OOSConformalRegressor(TREE_REG, interval_method="cv_plus"), "predict_interval"),
    "cqr": (
        OOSConformalQuantileRegressor(QuantileRegressor(alpha=0, solver="highs")),
        "predict_interval",
    ),
    "stacking": (OOSStackingClassifier(STACK), "predict_proba"),
    "stacking_labels": (OOSStackingClassifier(STACK), "predict"),
    "stacking_regressor": (OOSStackingRegressor([("t", TREE_REG)]), "predict"),
    "pu": (OOSPUClassifier(TREE), "predict_proba"),
    "pu_weighted": (OOSPUClassifier(TREE, method="weighted"), "predict_proba"),
    "pipeline": (OOSPipeline([("s", StandardScaler()), ("t", TREE)]), "predict_proba"),
    "pipeline_calibrated": (
        OOSPipeline([("s", StandardScaler()), ("t", OOSCalibratedClassifier(TREE))]),
        "predict_proba",
    ),
}
REGRESSION = {"regressor", "conformal", "normalized", "cv_plus", "cqr", "stacking_regressor"}


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(400, 3), columns=list("abc"))
    X["id"] = np.arange(400)
    signal = (X["a"] + X["b"] ** 2 + 0.5 * rng.randn(400)).to_numpy()
    return X, np.digitize(signal, [0.5, 2.0]), signal


_CACHE = {}


def _fit(name, data, **kwargs):
    """A fitted copy of the wrapper, fitted once per setting."""
    method = WRAPPERS[name][1]
    key = (name, *kwargs.items())
    if key not in _CACHE:
        _CACHE[key] = _fit_once(name, data, **kwargs)
    model = copy.deepcopy(_CACHE[key])
    return model, lambda frame: np.asarray(getattr(model, method)(frame), dtype=float)


def _fit_once(name, data, **kwargs):
    model, _method = WRAPPERS[name]
    X, y, signal = data
    target = signal if name in REGRESSION else y
    if name.startswith("pu"):
        target = (y > 0) & (np.arange(len(y)) % 2 == 0)
    return clone(model).set_params(cv=4, random_state=0, **kwargs).fit(X, target)


def _new(X):
    return X.assign(id=X["id"] + 10_000)


@pytest.mark.parametrize("name", WRAPPERS)
class TestEveryWrapper:
    def test_same_as_switching_a_global_model(self, data, name):
        X = data[0]
        _average, score = _fit(name, data, new_rows="average")
        switched, score_switched = _fit(name, data)
        by_global = score_switched(_new(X))
        switched.set_params(new_rows="average")
        np.testing.assert_array_equal(score(_new(X)), score_switched(_new(X)))
        assert switched.last_routing_["new_rows"] == "average"
        assert routing_report(switched, _new(X)) == switched.last_routing_
        assert switched.last_routing_["n_general"] == 400
        # Training rows do not depend on the setting
        known = score(X)
        np.testing.assert_array_equal(known, score_switched(X))
        switched.set_params(new_rows="global")
        np.testing.assert_array_equal(score_switched(_new(X)), by_global)
        np.testing.assert_array_equal(score_switched(X), known)
        assert switched.last_routing_["new_rows"] == "global"
        if name != "cv_plus":  # always uses all fold models
            assert not np.array_equal(score(_new(X)), by_global)

    def test_save_and_load(self, data, name, tmp_path):
        fmt = ("joblib", "skops", "pickle")[list(WRAPPERS).index(name) % 3]
        if fmt == "skops":
            pytest.importorskip("skops")
        both = pd.concat([data[0], _new(data[0])])
        model, score = _fit(name, data, new_rows="average")
        if fmt == "pickle":
            joblib.dump(model, tmp_path / "m")
            loaded = joblib.load(tmp_path / "m")
        else:
            path = save_model(model, tmp_path, format=fmt)
            assert not list(path.rglob("general_model.*"))
            trusted = get_untrusted_types(tmp_path) if fmt == "skops" else None
            loaded = load_model(tmp_path, trusted=trusted)
        out = np.asarray(getattr(loaded, WRAPPERS[name][1])(both), dtype=float)
        np.testing.assert_array_equal(out, score(both))

    def test_no_general_model_to_switch_to(self, data, name):
        model, score = _fit(name, data, new_rows="average")
        model.set_params(new_rows="global")
        with pytest.raises(ValueError, match="Fit it again with new_rows='global'"):
            score(_new(data[0]))

    def test_known_groups_keep_their_fold(self, data, name):
        X, y, signal = data
        rng = np.random.RandomState(0)
        X = X.assign(grp=rng.randint(0, 60, 400))
        model, score = _fit(name, (X, y, signal), new_rows="average", group_col="grp")
        if name == "cv_plus":
            pytest.skip("CV+ does not route")
        known = score(X)
        np.testing.assert_array_equal(score(_new(X)), known)
        assert model.last_routing_["n_general"] == 0


class TestAverages:
    def test_probabilities_labels_and_values(self, data):
        X, y, signal = data
        features = X.drop(columns="id")
        model = OOSClassifier(TREE, random_state=0, new_rows="average").fit(X, y)
        mean = np.mean([m.predict_proba(features) for m in model.models_], axis=0)
        np.testing.assert_allclose(model.predict_proba(_new(X)), mean)
        np.testing.assert_array_equal(model.predict(_new(X)), mean.argmax(axis=1))
        reg = OOSRegressor(TREE_REG, random_state=0, new_rows="average").fit(X, signal)
        mean = np.mean([m.predict(features) for m in reg.models_], axis=0)
        np.testing.assert_allclose(reg.predict(_new(X)), mean)

    def test_every_fold_score_is_calibrated_before_averaging(self, data):
        X, y, _ = data
        y = (y > 0).astype(int)
        model = OOSCalibratedClassifier(TREE, random_state=0, new_rows="average").fit(X, y)
        calibrated = [
            model._apply_calibrator(
                model.general_calibrator_, m.predict_proba(X.drop(columns="id")), True
            )
            for m in model.oos_classifier_.models_
        ]
        np.testing.assert_allclose(model.predict_proba(_new(X)), np.mean(calibrated, axis=0))

    def test_class_missing_from_a_fold(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(90, 2), columns=["a", "b"])
        X["id"] = np.arange(90)
        y = np.where(np.arange(90) < 2, 2, np.arange(90) % 2)
        splits = [(np.setdiff1d(np.arange(90), t), t) for t in np.split(np.arange(90), 3)]
        model = OOSClassifier(KNeighborsClassifier(), cv=splits, new_rows="average").fit(X, y)
        probs = model.predict_proba(_new(X))
        assert probs.shape == (90, 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1)

    def test_several_outputs(self, data):
        X, y, _ = data
        Y = np.column_stack([y, y > 0])
        estimator = MultiOutputClassifier(TREE)
        model = OOSClassifier(estimator, random_state=0, new_rows="average").fit(X, Y)
        probs = model.predict_proba(_new(X))
        assert [p.shape for p in probs] == [(400, 3), (400, 2)]
        labels = np.column_stack([p.argmax(axis=1) for p in probs])
        np.testing.assert_array_equal(model.predict(_new(X)), labels)

    @pytest.mark.parametrize("alpha", [0.1, 0.3])
    def test_coverage_of_new_rows(self, alpha):
        """The average errs less than one fold model, so coverage holds."""
        rng = np.random.RandomState(0)
        coverage = {"conformal": [], "cqr": [], "sets": []}
        for _ in range(6):
            X = pd.DataFrame(rng.randn(1200, 3), columns=list("abc"))
            X["id"] = np.arange(1200)
            signal = (X["a"] + X["b"] ** 2 + rng.randn(1200)).to_numpy()
            for name, values in coverage.items():
                model = clone(WRAPPERS[name][0]).set_params(
                    alpha=alpha, new_rows="average", random_state=0
                )
                y = np.digitize(signal, [0.5, 2.0]) if name == "sets" else signal
                values.append(model.fit(X[:400], y[:400]).coverage(X[400:], y[400:]))
        for name, values in coverage.items():
            # The mean of six runs has a standard error of about 0.01
            assert np.mean(values) > 1 - alpha - 0.03, name


class TestRefusedAndSpecial:
    def test_unknown_value(self, data):
        with pytest.raises(ValueError, match="new_rows must be"):
            _fit("classifier", data, new_rows="mean")

    def test_time_folds(self, data):
        X, y, _ = data
        model = OOSClassifier(TREE, cv=TimeFolds("a"), new_rows="average")
        with pytest.raises(ValueError, match="does not support cv=TimeFolds"):
            model.fit(X, y)

    def test_transformer_and_search(self, data):
        X, y, _ = data
        with pytest.raises(TypeError, match="new_rows"):
            OOSTransformer(StandardScaler(), new_rows="average")
        search = OOSSearch(TREE, {"max_depth": [1, 3]}, random_state=0, new_rows="average")
        with pytest.raises(ValueError, match="needs new_rows='global' in fit"):
            search.fit(X, y)
        search.set_params(new_rows=None).fit(X, y)
        by_global = search.predict_proba(_new(X))
        search.new_rows = "average"
        assert not np.array_equal(search.predict_proba(_new(X)), by_global)

    def test_venn_abers_interval(self, data):
        X, y, _ = data
        model = OOSCalibratedClassifier(TREE, calibration_method="venn-abers", new_rows="average")
        model.fit(X, (y > 0).astype(int))
        with pytest.raises(ValueError, match="predict_proba_interval is not available"):
            model.predict_proba_interval(X)

    def test_refresh(self, data):
        X, y, _ = data
        model = OOSClassifier(TREE, random_state=0, new_rows="average").fit(X[:300], y[:300])
        with pytest.raises(ValueError, match="Use strategy='assign'"):
            model.refresh(X, y)
        model.refresh(X, y, strategy="assign")
        assert model.general_model_ is None and not model.refresh_info_["general_refit"]
        model.predict(pd.concat([X, _new(X)]))
        assert model.last_routing_["n_general"] == 400
        assert model.last_routing_["new_rows"] == "average"

    def test_attributes_of_the_general_model(self, data):
        model, _score = _fit("classifier", data, new_rows="average")
        assert not hasattr(model, "feature_importances_")
        with pytest.raises(AttributeError, match="new_rows='average' does not train"):
            _ = model.feature_importances_

    def test_pipeline_keeps_the_setting_of_its_last_step(self, data):
        X, y, _ = data
        last = OOSCalibratedClassifier(TREE, new_rows="average")
        pipe = OOSPipeline([("s", StandardScaler()), ("t", last)], random_state=0).fit(X, y)
        assert pipe.final_estimator_.oos_classifier_.general_model_ is None
        pipe.predict(_new(X))
        assert pipe.last_routing_["new_rows"] == "average"
