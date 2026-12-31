"""``OOSRepeated``: several splits, every one of them out-of-sample for the row."""

import warnings
from functools import cache

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone, is_classifier
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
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
    OOSRepeated,
    OOSSearch,
    OOSStackingClassifier,
    OOSTransformer,
    TimeFolds,
    get_untrusted_types,
    load_model,
    routing_report,
    save_model,
)

TREE = DecisionTreeClassifier(random_state=0)
TREE_REG = DecisionTreeRegressor(random_state=0)
WRAPPERS = {
    "plain": (TREE, "predict_proba"),
    "plain_regressor": (TREE_REG, "predict"),
    "classifier": (OOSClassifier(TREE), "predict_proba"),
    "votes": (OOSClassifier(LinearSVC(random_state=0)), "predict"),
    "regressor": (OOSRegressor(TREE_REG), "predict"),
    "calibrated": (OOSCalibratedClassifier(TREE, calibration_method="isotonic"), "predict_proba"),
    "sets": (OOSConformalClassifier(TREE), "predict_set"),
    "conformal": (OOSConformalRegressor(TREE_REG), "predict_interval"),
    "cqr": (
        OOSConformalQuantileRegressor(QuantileRegressor(alpha=0, solver="highs")),
        "predict_interval",
    ),
    "stacking": (OOSStackingClassifier([("t", TREE)]), "predict_proba"),
    "pu": (OOSPUClassifier(TREE, calibration_method="isotonic"), "predict_proba"),
    "pu_bagging": (OOSPUClassifier(TREE, method="bagging", n_bags=10), "predict_proba"),
    "pipeline": (OOSPipeline([("s", StandardScaler()), ("t", TREE)]), "predict_proba"),
    "search": (OOSSearch(TREE, {"max_depth": [2, None]}, inner_cv=2), "predict_proba"),
}
REGRESSION = {"plain_regressor", "regressor", "conformal", "cqr"}


def _data(n=200, seed=0, noise=True):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, 3), columns=list("abc"))
    X["id"] = np.arange(n)
    y = rng.randn(n) if noise else X["a"].to_numpy() + 0.7 * rng.randn(n)
    return X, y


@cache
def _fitted(name):
    """Model on data with a signal; for tests that do not change it."""
    X, y = _data(noise=False)
    return X, y, *_fit(name, X, y)


def _fit(name, X, y, **kwargs):
    estimator, method = WRAPPERS[name]
    target = y if name in REGRESSION else (y > 0).astype(int)
    model = OOSRepeated(estimator, 3, **{"cv": 4, "random_state": 0, **kwargs})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(X, target)
    return model, lambda frame: np.asarray(getattr(model, method)(frame), dtype=float)


def _new(X):
    return X.assign(id=X["id"] + 10_000)


# Plain estimators become an OOSClassifier or OOSRegressor, and the PU models share their
# folds with it
@pytest.mark.parametrize(
    "name", [n for n in WRAPPERS if n not in ("classifier", "regressor", "votes", "pu")]
)
def test_training_rows_of_a_noise_target(name):
    values = []
    for seed in range(2):
        X, y = _data(300, seed=seed)
        model, score = _fit(name, X, y)
        out = score(X)
        assert model.last_routing_["n_general"] == 0
        assert routing_report(model, X)["n_seen"] == 300
        if name == "sets":
            values.append(model.coverage(X, (y > 0).astype(int)) - 0.4)
        elif out.ndim == 1 or name in REGRESSION:
            centre = out if out.ndim == 1 else out.mean(axis=1)
            values.append(roc_auc_score(y > 0, centre))
        else:
            values.append(roc_auc_score(y > 0, out[:, 1]))
    assert abs(np.mean(values) - 0.5) < 0.1


@pytest.mark.parametrize("name", WRAPPERS)
class TestEveryWrapper:
    def test_mean_of_the_repeats(self, name):
        X, _y, model, score = _fitted(name)
        method = WRAPPERS[name][1]
        single = model.predict_repeats(X, method=method).astype(float)
        assert len(single) == 3 == len(model.repeats_)
        if name != "sets":  # both labels nearly always
            assert not np.array_equal(single[0], single[1])
        for i, repeat in enumerate(model.repeats_):
            np.testing.assert_array_equal(
                single[i], np.asarray(getattr(repeat, method)(X, ids=X["id"]), dtype=float)
            )
        combine = {"predict_interval": np.median}.get(method, np.mean)
        expected = combine(single, axis=0)
        if method == "predict_set" or name == "votes":
            expected = (expected > 0.5).astype(float)
            if method == "predict_set":
                expected[~expected.any(axis=1).astype(bool)] = np.nan
        out = score(X)
        known = ~np.isnan(expected)
        np.testing.assert_allclose(out[known], expected[known])

    def test_new_rows(self, name):
        X, _y, model, score = _fitted(name)
        method = WRAPPERS[name][1]
        new = _new(X)
        first = getattr(model.repeats_[0], method)(new, ids=new["id"])
        np.testing.assert_allclose(score(new), np.asarray(first, dtype=float))
        # Known and new rows in one call
        both = pd.concat([X, new]).sample(frac=1, random_state=0)
        joint = pd.Series(list(score(both)), index=both["id"])
        for frame in (X, new):
            np.testing.assert_allclose(np.stack(joint.loc[frame["id"]]), score(frame))

    def test_save_and_load(self, name, tmp_path):
        fmt = ("joblib", "skops", "pickle")[list(WRAPPERS).index(name) % 3]
        if fmt == "skops":
            pytest.importorskip("skops")
        X, _y, model, score = _fitted(name)
        both = pd.concat([X, _new(X)])
        if fmt == "pickle":
            joblib.dump(model, tmp_path / "m")
            loaded = joblib.load(tmp_path / "m")
        else:
            save_model(model, tmp_path, format=fmt)
            trusted = get_untrusted_types(tmp_path) if fmt == "skops" else None
            loaded = load_model(tmp_path, trusted=trusted)
        out = np.asarray(getattr(loaded, WRAPPERS[name][1])(both), dtype=float)
        np.testing.assert_array_equal(out, score(both))
        assert loaded.cv_results_ == model.cv_results_


class TestNewRowsAverage:
    @pytest.mark.parametrize("name", ["classifier", "calibrated", "stacking", "pipeline"])
    def test_all_fold_models_of_all_repeats(self, name):
        X, y = _data(noise=False)
        model, score = _fit(name, X, y, new_rows="average")
        single = model.predict_repeats(_new(X), method="predict_proba")
        assert not np.array_equal(single[0], single[1])
        np.testing.assert_allclose(score(_new(X)), single.mean(axis=0))
        assert model.last_routing_["new_rows"] == "average"

    def test_switch_after_the_fit(self):
        X, y = _data(noise=False)
        model, score = _fit("classifier", X, y)
        # Only the first repeat has a general model
        assert [r.general_model_ is None for r in model.repeats_] == [False, True, True]
        by_global = score(_new(X))
        average, score_average = _fit("classifier", X, y, new_rows="average")
        assert all(r.general_model_ is None for r in average.repeats_)
        model.set_params(new_rows="average")
        np.testing.assert_array_equal(score(_new(X)), score_average(_new(X)))
        model.set_params(new_rows="global")
        np.testing.assert_array_equal(score(_new(X)), by_global)


class TestStatistics:
    def test_less_random_than_one_split(self):
        X, y = _data(250, noise=False)
        target = (y > 0).astype(int)

        def scores(model):
            return model.fit(X, target).predict_proba(X)[:, 1]

        one = [scores(OOSClassifier(TREE, random_state=s)) for s in range(4)]
        many = [scores(OOSRepeated(TREE, 6, random_state=s)) for s in range(4)]
        assert np.std(many, axis=0).mean() < 0.6 * np.std(one, axis=0).mean()
        auc_one = np.mean([roc_auc_score(target, p) for p in one])
        assert np.mean([roc_auc_score(target, p) for p in many]) > auc_one + 0.02

    @pytest.mark.parametrize("name", ["conformal", "sets", "cqr"])
    def test_coverage(self, name, alpha=0.2):
        known, new = [], []
        for seed in range(3):
            X, y = _data(1000, seed, noise=False)
            y = y if name in REGRESSION else np.digitize(y, [-0.7, 0.7])
            estimator = clone(WRAPPERS[name][0]).set_params(alpha=alpha)
            if name != "cqr":
                estimator.set_params(estimator__max_depth=3)
            model = OOSRepeated(estimator, 3, random_state=seed, new_rows="average")
            model.fit(X[:400], y[:400])
            known.append(model.coverage(X[:400], y[:400]))
            new.append(model.coverage(X[400:], y[400:]))
        assert np.mean(known) > 1 - alpha - 0.025
        assert np.mean(new) > 1 - alpha - 0.025

    def test_spread_and_metrics(self):
        X, y = _data(noise=False)
        target = (y > 0).astype(int)
        model = OOSRepeated(TREE, 4, random_state=0).fit(X, target)
        single = model.predict_repeats(X, method="predict_proba")
        np.testing.assert_allclose(model.spread(X), single.std(axis=0))
        assert np.isnan(model.spread(_new(X))).all()
        accuracy = accuracy_score(target, model.predict(X))
        assert model.cv_results_["overall"]["accuracy"] == accuracy == model.score(X, target)
        assert len(model.cv_results_["repeats"]) == 4
        assert accuracy >= np.mean([r["accuracy"] for r in model.cv_results_["repeats"]])
        oos = model.get_oos_predictions()
        np.testing.assert_array_equal(oos.filter(like="probability_"), model.predict_proba(X))
        np.testing.assert_array_equal(oos["id"], X["id"])
        assert oos.index.equals(X.index)


class TestTies:
    class Fixed(ClassifierMixin, BaseEstimator):
        """Half of the seeds rank class 0 first, the others class 1."""

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            p = 0.9 - 0.8 * (np.asarray(X)[:, 0] > 0)
            return np.column_stack([p, 1 - p])

        def predict(self, X):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def test_half_of_the_sets_is_no_majority(self, monkeypatch):
        X, y = _data()
        model = OOSRepeated(OOSConformalClassifier(self.Fixed()), 2, random_state=0)
        model.fit(X, (y > 0).astype(int))
        # Row 0: both labels once. Row 1: label 0 twice, label 1 once
        sets = np.array([[[1, 0], [1, 1]], [[0, 1], [1, 0]]], dtype=bool)
        monkeypatch.setattr(OOSRepeated, "predict_repeats", lambda *a, **k: sets)
        np.testing.assert_array_equal(model.predict_set(X[:2]), [[True, True], [True, False]])


class TestDetails:
    @pytest.mark.parametrize("name", ["plain", "calibrated", "conformal", "pu_bagging", "pipeline"])
    def test_without_ids(self, name):
        """Training rows are recognized by their content in every repeat."""
        X, y = _data()
        X = X.drop(columns="id")
        model, score = _fit(name, X, y, id_col=None)
        order = np.random.RandomState(1).permutation(len(X))
        shuffled = X.iloc[order].reset_index(drop=True)
        np.testing.assert_array_equal(score(shuffled), score(X)[order])
        assert model.last_routing_["n_seen"] == len(X)
        score(X + 1)
        assert model.last_routing_["n_seen"] == 0

    def test_seeds_differ_and_results_are_reproducible(self):
        X, y = _data(noise=False)
        target = (y > 0).astype(int)
        maps = []
        for _ in range(2):
            model = OOSRepeated(TREE, 3, random_state=5).fit(X, target)
            maps.append([r.id_to_fold_ for r in model.repeats_])
        assert maps[0] == maps[1]
        assert maps[0][0] != maps[0][1] != maps[0][2]

    def test_groups_and_index_ids(self):
        rng = np.random.RandomState(0)
        code = np.repeat(np.arange(60), 4)
        X = pd.DataFrame(rng.randn(60, 3)[code] + 1e-3 * rng.randn(240, 3), columns=list("abc"))
        X["grp"], X.index = code, [f"r{i}" for i in range(240)]
        y = rng.permutation(np.arange(60) % 2)[code]
        model = OOSRepeated(TREE, 3, id_col=None, group_col="grp", random_state=0).fit(X, y)
        assert model.score(X, y) < 0.65
        order = rng.permutation(240)
        np.testing.assert_array_equal(
            model.predict_proba(X.iloc[order]), model.predict_proba(X)[order]
        )
        renamed = X.set_axis([f"new{i}" for i in range(240)])
        np.testing.assert_array_equal(model.predict_proba(renamed), model.predict_proba(X))

    def test_api(self):
        model = OOSRepeated(OOSConformalRegressor(LinearRegression()))
        assert hasattr(model, "predict_interval") and not hasattr(model, "predict_proba")
        assert not is_classifier(model) and is_classifier(OOSRepeated(LogisticRegression()))
        assert clone(model).n_repeats == 5
        with pytest.raises(AttributeError):
            _ = model.final_estimator_

    def test_step_settings_are_kept(self):
        X, y = _data(noise=False)
        inner = OOSCalibratedClassifier(TREE, calibration_method="isotonic", new_rows="average")
        model = OOSRepeated(inner, 2, random_state=0, n_jobs=2).fit(X, (y > 0).astype(int))
        assert model.repeats_[0].calibration_method == "isotonic"
        assert model.repeats_[0].oos_classifier_.general_model_ is None
        assert model.repeats_[0].n_jobs == 2
        single = model.predict_repeats(_new(X), method="predict_proba")
        assert not np.array_equal(single[0], single[1])

    @pytest.mark.parametrize(
        ("estimator", "kwargs", "match"),
        [
            (OOSTransformer(StandardScaler()), {}, "does not support OOSTransformer"),
            (OOSRepeated(TREE), {}, "does not support OOSRepeated"),
            (TREE, {"cv": KFold(3)}, "integer cv"),
            (TREE, {"cv": TimeFolds("a")}, "integer cv"),
            (TREE, {"n_repeats": 0}, "n_repeats must be"),
            (TREE, {"new_rows": "mean"}, "new_rows must be"),
        ],
    )
    def test_errors(self, estimator, kwargs, match):
        X, y = _data()
        with pytest.raises(ValueError, match=match):
            OOSRepeated(estimator, **kwargs).fit(X, (y > 0).astype(int))
