"""``OOSSearch``: the search runs inside each fold, so its scores are honest."""

import inspect
from functools import cache, partial
from itertools import cycle

import numpy as np
import pandas as pd
import pytest
from scipy.stats import loguniform
from sklearn.base import clone, is_classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalRegressor,
    OOSPipeline,
    OOSRegressor,
    OOSSearch,
    OOSStackingClassifier,
    TimeFolds,
    get_untrusted_types,
    load_model,
    routing_report,
    save_model,
)

K = {"cv": 4, "inner_cv": 3, "random_state": 0}


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(300, 4), columns=list("abcd"))
    X["id"] = np.arange(300)
    signal = np.sin(2 * X["a"]) + X["b"]
    return X, (signal + 0.5 * rng.randn(300) > 0).astype(int).to_numpy(), signal.to_numpy()


def _new(X):
    return X.assign(id=X["id"] + 10_000)


class TestHonesty:
    def test_noise(self):
        """15 random trees on noise: the best one looks good, but only by luck."""
        optimistic, honest, routed = [], [], []
        for seed in range(6):
            rng = np.random.RandomState(seed)
            X = pd.DataFrame(rng.randn(100, 4), columns=list("abcd"))
            X["id"] = np.arange(100)
            y = rng.permutation(np.arange(100) % 2)
            search = OOSSearch(
                ExtraTreeClassifier(max_depth=3),
                {"random_state": list(range(15))},
                scoring="roc_auc",
                cv=3,
                inner_cv=3,
                random_state=seed,
            ).fit(X, y)
            optimistic.append(search.optimistic_score_)
            honest.append(search.honest_score_)
            routed.append(roc_auc_score(y, search.predict_proba(X)[:, 1]))
        assert np.mean(optimistic) > 0.56
        assert abs(np.mean(honest) - 0.5) < 0.055
        assert abs(np.mean(routed) - 0.5) < 0.055

    @pytest.mark.parametrize("unit", ["id", "group"])
    def test_repeated_rows_stay_together_in_the_inner_folds(self, unit):
        """Near copies split over inner folds would always favour one neighbour."""
        rng = np.random.RandomState(0)
        code = np.repeat(np.arange(100), 4)
        X = pd.DataFrame(rng.randn(100, 3)[code] + 1e-3 * rng.randn(400, 3), columns=list("abc"))
        X["id"] = code if unit == "id" else np.arange(400)
        if unit == "group":
            X["grp"] = code
        y = (rng.uniform(size=100) < 0.85).astype(int)[code]
        search = OOSSearch(
            KNeighborsClassifier(),
            {"n_neighbors": [1, 60]},
            group_col="grp" if unit == "group" else None,
            **K,
        )
        if unit == "id":
            with pytest.warns(UserWarning, match="Duplicate IDs"):
                search.fit(X, y)
        else:
            search.fit(X, y)
        assert search.best_params_ == {"n_neighbors": 60}
        assert search.fold_params_.count({"n_neighbors": 60}) >= 3
        assert search.optimistic_score_ < 0.95


class TestSameAsSearchInsideTheWrapper:
    def test_grid(self, data):
        X, y, _ = data
        grid = {"max_depth": [1, 3, 6], "min_samples_leaf": [1, 10]}
        tree = DecisionTreeClassifier(random_state=0)
        inner = StratifiedKFold(3, shuffle=True, random_state=0)
        expected = OOSClassifier(GridSearchCV(tree, grid, cv=inner), cv=4, random_state=0)
        expected.fit(X, y)
        search = OOSSearch(tree, grid, **K).fit(X, y)
        both = pd.concat([X, _new(X)])
        np.testing.assert_array_equal(search.predict_proba(both), expected.predict_proba(both))
        assert search.fold_params_ == [m.best_params_ for m in expected.models_]
        assert search.best_params_ == expected.general_model_.best_params_
        assert search.optimistic_score_ == expected.general_model_.best_score_
        scores = [
            model.score(X.drop(columns="id").iloc[rows], y[rows])
            for model, rows in zip(expected.models_, expected.oos_index_, strict=True)
        ]
        np.testing.assert_allclose(search.honest_scores_, scores)

    def test_random_search_and_regression(self, data):
        X, _, y = data
        search = OOSSearch(
            KNeighborsRegressor(),
            {"n_neighbors": list(range(1, 40)), "weights": ["uniform", "distance"]},
            n_iter=8,
            scoring="neg_mean_absolute_error",
            **K,
        ).fit(X, y)
        assert len(search.candidates_) == 8
        assert search.honest_score_ < 0
        search = OOSSearch(Ridge(), {"alpha": loguniform(1e-3, 1e3)}, n_iter=5, **K).fit(X, y)
        assert 1e-3 < search.best_params_["alpha"] < 1e3
        assert search.final_estimator_.coef_.shape == (4,)

    def test_summary(self, data):
        X, y, _ = data
        search = OOSSearch(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 3]}, **K)
        table = search.fit(X, y).summary()
        assert list(table.index) == [0, 1, 2, 3, "general"]
        assert list(table.columns) == ["max_depth", "inner_score", "held_out_score"]
        assert table["held_out_score"].iloc[:4].mean() == pytest.approx(search.honest_score_)
        assert table.loc["general", "inner_score"] == search.optimistic_score_


FOREST = RandomForestClassifier(10, random_state=0)
SPACE = {"max_depth": [1, 5]}
WRAPPED = {
    "classifier": (FOREST, SPACE, "predict_proba"),
    "oos_classifier": (OOSClassifier(FOREST), SPACE, "predict_proba"),
    "calibrated": (OOSCalibratedClassifier(FOREST), SPACE, "predict_proba"),
    "sets": (OOSConformalClassifier(FOREST), SPACE, "predict_set"),
    "conformal": (
        OOSConformalRegressor(KNeighborsRegressor(), normalize=True),
        {"n_neighbors": [1, 15]},
        "predict_interval",
    ),
    "oos_regressor": (OOSRegressor(KNeighborsRegressor()), {"n_neighbors": [1, 15]}, "predict"),
    "pipeline": (
        OOSPipeline([("s", StandardScaler()), ("rf", FOREST)]),
        {"rf__max_depth": [1, 5], "s__with_mean": [True, False]},
        "predict_proba",
    ),
    "pipeline_conformal": (
        OOSPipeline(
            [
                ("s", StandardScaler()),
                ("cf", OOSConformalRegressor(KNeighborsRegressor(), normalize=True)),
            ]
        ),
        {"cf__n_neighbors": [1, 15]},
        "predict_interval",
    ),
}


class TestEveryWrapper:
    @pytest.fixture(scope="class")
    def fitted(self, data):
        """Fits every search once; the tests do not change it."""
        return cache(partial(self._fit, data=data))

    @staticmethod
    def _fit(name, data, **kwargs):
        estimator, space, method = WRAPPED[name]
        X, y, signal = data
        search = OOSSearch(estimator, space, **{**K, **kwargs})
        return search.fit(X, y if is_classifier(estimator) else signal), method

    @pytest.mark.parametrize("name", WRAPPED)
    def test_fit_and_predict(self, data, fitted, name):
        search, method = fitted(name)
        X = data[0]
        out = getattr(search, method)(X)
        assert len(out) == 300 and np.isfinite(out).all()
        assert search.last_routing_["n_general"] == 0
        assert routing_report(search, _new(X))["n_general"] == 300
        assert len(search.fold_params_) == 4
        assert search.honest_score_ > 0.6

    @pytest.mark.parametrize(("name", "fmt"), zip(WRAPPED, cycle(["skops", "joblib"])))
    def test_save_and_load(self, data, fitted, name, fmt, tmp_path):
        if fmt == "skops":
            pytest.importorskip("skops")
        search, method = fitted(name)
        save_model(search, tmp_path, format=fmt)
        trusted = get_untrusted_types(tmp_path) if fmt == "skops" else None
        loaded = load_model(tmp_path, trusted=trusted)
        both = pd.concat([data[0], _new(data[0])])
        np.testing.assert_array_equal(getattr(loaded, method)(both), getattr(search, method)(both))
        assert loaded.fold_params_ == search.fold_params_
        pd.testing.assert_frame_equal(loaded.summary(), search.summary())
        pd.testing.assert_frame_equal(loaded.candidates_, search.candidates_)

    @pytest.mark.parametrize("name", ["classifier", "pipeline_conformal"])
    def test_parallel(self, data, fitted, name):
        search, method = fitted(name)
        parallel, _method = self._fit(name, data, n_jobs=3)
        np.testing.assert_array_equal(
            getattr(parallel, method)(data[0]), getattr(search, method)(data[0])
        )


def test_last_step_of_a_pipeline(data):
    """The other steps are part of the search: the inner folds refit them."""
    X, y, _ = data
    space = {"max_depth": [1, 5]}
    steps = [("s", StandardScaler()), ("rf", OOSSearch(FOREST, space, inner_cv=3))]
    pipe = OOSPipeline(steps, cv=4, random_state=0).fit(X, y)
    search = OOSSearch(OOSPipeline([steps[0], ("rf", FOREST)]), {"rf__max_depth": [1, 5]}, **K)
    np.testing.assert_array_equal(pipe.predict_proba(X), search.fit(X, y).predict_proba(X))
    assert pipe.final_estimator_.fold_params_ == search.fold_params_
    assert steps[1][1].param_space is space
    assert routing_report(pipe, X)["n_seen"] == 300


def test_time_folds(data):
    X, y, _ = data
    X = X.assign(t=pd.date_range("2024", periods=300))
    cv = TimeFolds("t", 3, gap="5D")
    search = OOSSearch(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 4]}, cv=cv,
                       inner_cv=2, random_state=0)  # fmt: skip
    changed = np.where(X.index >= 225, 1 - y, y)
    with pytest.warns(UserWarning, match="start of the training period"):
        before = search.fit(X, y).predict_proba(X)
        after = clone(search).fit(X, changed).predict_proba(X)
    # The last block decides nothing about earlier rows, not even the parameters
    np.testing.assert_array_equal(before[:225], after[:225])
    assert np.isnan(before[:75]).all() and np.isfinite(before[75:]).all()


class TestDetails:
    def test_api(self, data):
        search = OOSSearch(FOREST, {"max_depth": [1]})
        assert is_classifier(search) and hasattr(search, "predict_proba")
        assert not hasattr(search, "predict_interval")
        assert not hasattr(OOSSearch(Ridge(), {}), "predict_proba")
        assert clone(search).param_space == {"max_depth": [1]}
        parameters = inspect.signature(OOSSearch).parameters
        assert {"id_col", "group_col", "cv", "random_state", "strict", "n_jobs"} <= set(parameters)

    def test_sample_weight_and_custom_splitter(self, data):
        X, y, _ = data
        weight = np.where(y == 1, 20.0, 1.0)
        kwargs = {**K, "inner_cv": KFold(2)}
        search = OOSSearch(LogisticRegression(), {"fit_intercept": [True]}, **kwargs)
        plain = clone(search).fit(X, y).predict_proba(X)[:, 1].mean()
        assert search.fit(X, y, sample_weight=weight).predict_proba(X)[:, 1].mean() > plain + 0.1

    @pytest.mark.parametrize(
        ("estimator", "space", "match"),
        [
            (FOREST, None, "param_space is empty"),
            (OOSStackingClassifier([("rf", FOREST)]), SPACE, "does not support OOSStacking"),
            (OOSSearch(FOREST, SPACE), SPACE, "cannot tune another"),
            (FOREST, {"nonsense": [1]}, "nonsense"),
        ],
    )
    def test_errors(self, data, estimator, space, match):
        X, y, _ = data
        with pytest.raises(ValueError, match=match):
            OOSSearch(estimator, space, **K).fit(X, y)
