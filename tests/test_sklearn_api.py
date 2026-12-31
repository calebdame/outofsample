"""The wrappers work with scikit-learn's own tools."""

import inspect

import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy import sparse
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.estimator_checks import check_estimator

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
    OOSStackingRegressor,
    OOSTransformer,
    load_model,
    save_model,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(240, 3), columns=list("abc"))
    X["id"] = np.arange(240)
    return X, (X["a"] + 0.5 * rng.randn(240) > 0).astype(int).to_numpy()


class TestOptionalMethods:
    def test_methods_follow_the_estimator(self, data):
        X, y = data
        forest = OOSClassifier(RandomForestClassifier(5, random_state=0))
        svm = OOSClassifier(LinearSVC())
        for model in (forest, forest.fit(X, y), clone(forest)):
            assert hasattr(model, "predict_proba")
            assert not hasattr(model, "decision_function")
        for model in (svm, svm.fit(X, y)):
            assert hasattr(model, "decision_function")
            assert not hasattr(model, "predict_proba")
        assert not hasattr(OOSRegressor(LinearRegression()), "decision_function")
        assert not hasattr(OOSClassifier(), "predict_proba")

    def test_stacking_follows_the_final_estimator(self):
        base = [("lr", LogisticRegression())]
        assert hasattr(OOSStackingClassifier(base), "predict_proba")
        assert not hasattr(OOSStackingClassifier(base, LinearSVC()), "predict_proba")

    def test_pipeline_follows_the_final_step(self, data):
        X, y = data
        pipe = OOSPipeline([("s", StandardScaler()), ("svm", LinearSVC())])
        assert not hasattr(pipe, "predict_proba")
        assert not hasattr(pipe, "predict_interval")
        pipe.fit(X, y)
        assert pipe.decision_function(X).shape == (240,)
        pipe = OOSPipeline([("cf", OOSConformalRegressor(LinearRegression()))])
        assert hasattr(pipe, "predict_interval") and not hasattr(pipe, "predict_set")

    @pytest.mark.parametrize("estimator", [RandomForestClassifier(20, random_state=0), LinearSVC()])
    def test_roc_auc_scorer(self, data, estimator):
        X, y = data
        scores = cross_val_score(
            OOSClassifier(estimator, cv=3, random_state=0), X, y, scoring="roc_auc", cv=3
        )
        assert (scores > 0.8).all()

    def test_inside_a_scikit_learn_stack(self, data):
        X, y = data
        X = X.drop(columns="id")
        stack = StackingClassifier(
            [("svm", OOSClassifier(LinearSVC(), id_col=None, cv=3)), ("lr", LogisticRegression())]
        ).fit(X, y)
        assert stack.score(X, y) > 0.7


class TestCvParameter:
    def test_numpy_integer(self, data, tmp_path):
        X, y = data
        model = OOSClassifier(LogisticRegression(), cv=np.int64(3), random_state=0).fit(X, y)
        expected = OOSClassifier(LogisticRegression(), cv=3, random_state=0).fit(X, y)
        np.testing.assert_array_equal(model.predict_proba(X), expected.predict_proba(X))
        save_model(model, tmp_path)
        assert load_model(tmp_path).cv == 3

    @pytest.mark.parametrize("masks", [False, True])
    def test_list_of_splits(self, data, masks, tmp_path):
        X, y = data
        cv = KFold(4, shuffle=True, random_state=1)
        splits = list(cv.split(X))
        if masks:
            rows = np.arange(240)
            splits = [(np.isin(rows, a), np.isin(rows, b)) for a, b in splits]
        expected = OOSClassifier(LogisticRegression(), cv=cv).fit(X, y).predict_proba(X)
        model = clone(OOSClassifier(LogisticRegression(), cv=splits)).fit(X, y)
        np.testing.assert_array_equal(model.predict_proba(X), expected)
        save_model(model, tmp_path)
        np.testing.assert_array_equal(load_model(tmp_path).predict_proba(X), expected)
        for wrapper in (
            OOSCalibratedClassifier(LogisticRegression(), cv=splits),
            OOSStackingClassifier([("lr", LogisticRegression())], cv=splits),
            OOSPipeline([("s", StandardScaler()), ("lr", LogisticRegression())], cv=splits),
        ):
            wrapper.fit(X, y)
            assert wrapper.score(X, y) > 0.7

    def test_list_that_leaves_rows_out(self, data):
        X, y = data
        splits = [(np.arange(100, 240), np.arange(100)), (np.arange(100), np.arange(100, 200))]
        with pytest.raises(ValueError, match="never held out"):
            OOSClassifier(LogisticRegression(), cv=splits).fit(X, y)

    @pytest.mark.parametrize("cv", [1, 0, True, "five", 2.5, None])
    def test_invalid(self, data, cv):
        with pytest.raises(ValueError, match="cv must be"):
            OOSClassifier(LogisticRegression(), cv=cv).fit(*data)

    def test_generator_is_refused(self, data):
        X, y = data
        with pytest.raises(ValueError, match="list of splits"):
            OOSClassifier(LogisticRegression(), cv=KFold(3).split(X)).fit(X, y)


class TestPipelineParameters:
    @staticmethod
    def _pipe(**kwargs):
        steps = [("s", StandardScaler()), ("lr", LogisticRegression())]
        return OOSPipeline(steps, random_state=0, cv=3, **kwargs)

    def test_get_set_and_clone(self):
        pipe = self._pipe()
        params = pipe.get_params()
        assert (
            params["lr__max_iter"] == 100 and params["cv"] == 3 and params["s"] is pipe.steps[0][1]
        )
        copy = clone(pipe).set_params(lr__max_iter=5, cv=4, s=StandardScaler(with_mean=False))
        assert copy.steps[1][1].max_iter == 5 and copy.cv == 4
        assert copy.steps[0][1].with_mean is False
        assert pipe.steps[1][1].max_iter == 100 and pipe.steps[0][1].with_mean is True

    def test_grid_search(self, data):
        X, y = data
        search = GridSearchCV(
            self._pipe(), {"lr__fit_intercept": [True, False]}, cv=3, scoring="roc_auc"
        )
        search.fit(X, y)
        assert search.best_score_ > 0.9
        np.testing.assert_array_equal(search.classes_, [0, 1])

    def test_kind_of_estimator(self):
        assert is_classifier(self._pipe())
        assert is_regressor(OOSPipeline([("lr", LinearRegression())]))
        assert not is_classifier(OOSPipeline([("lr", LinearRegression())]))

    def test_fitted_attributes(self, data):
        X, y = data
        pipe = self._pipe().fit(X, y)
        assert pipe.n_features_in_ == 3
        assert list(pipe.feature_names_in_) == ["a", "b", "c"]
        assert "OOSPipeline" in repr(pipe)

    @pytest.mark.parametrize("steps", [[], [("a", StandardScaler()), ("a", LinearRegression())]])
    def test_invalid_steps(self, data, steps):
        with pytest.raises(ValueError, match=r"at least one step|not unique"):
            OOSPipeline(steps).fit(*data)


class TestPipelineFinalSteps:
    @pytest.mark.parametrize("position", ["id", None])
    @pytest.mark.parametrize("method", ["elkan-noto", "bagging"])
    def test_pu(self, data, method, position, tmp_path):
        X, y = data
        if position is None:
            X = X.drop(columns="id")
        s = np.where(np.arange(240) % 2, y, 0)
        final = OOSPUClassifier(LogisticRegression(), method=method)
        pipe = OOSPipeline(
            [("s", StandardScaler()), ("pu", final)], id_col=position, random_state=0
        ).fit(X, s)
        probs = pipe.predict_proba(X)
        assert roc_auc_score(y, probs[:, 1]) > 0.85
        assert pipe.last_routing_["n_general"] == 0
        save_model(pipe, tmp_path)
        np.testing.assert_allclose(load_model(tmp_path).predict_proba(X), probs)

    def test_stacking(self, data, tmp_path):
        X, y = data
        final = OOSStackingClassifier([("lr", LogisticRegression())])
        pipe = OOSPipeline([("s", StandardScaler()), ("st", final)], random_state=0).fit(X, y)
        assert pipe.score(X, y) > 0.8
        save_model(pipe, tmp_path)
        np.testing.assert_allclose(load_model(tmp_path).predict_proba(X), pipe.predict_proba(X))


FIT_WITH_WEIGHTS = [
    OOSClassifier(LogisticRegression()),
    OOSRegressor(Ridge()),
    OOSTransformer(StandardScaler()),
    OOSCalibratedClassifier(LogisticRegression()),
    OOSConformalClassifier(LogisticRegression()),
    OOSConformalRegressor(Ridge()),
    OOSConformalQuantileRegressor(lower_estimator=Ridge(), upper_estimator=Ridge()),
    OOSPipeline([("s", StandardScaler()), ("lr", LogisticRegression())]),
]


@pytest.mark.parametrize("model", FIT_WITH_WEIGHTS, ids=lambda m: type(m).__name__)
def test_sample_weight_is_a_named_parameter(data, model):
    X, y = data
    assert "sample_weight" in inspect.signature(model.fit).parameters
    weight = np.where(y == 1, 5.0, 1.0)
    fitted = clone(model).set_params(random_state=0).fit(X, y, sample_weight=weight.tolist())
    method = "transform" if hasattr(fitted, "transform") else "predict"
    assert len(getattr(fitted, method)(X)) == 240


@pytest.mark.skipif(
    not hasattr(LogisticRegression, "set_fit_request"), reason="needs metadata routing"
)
def test_metadata_routing(data):
    from sklearn import config_context

    X, y = data
    weight = np.where(y == 1, 1.0, 0.01)
    with config_context(enable_metadata_routing=True):
        model = OOSClassifier(LogisticRegression(), random_state=0)
        model.set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
        search = GridSearchCV(model, {"cv": [3]}, cv=3).fit(X, y, sample_weight=weight)
    expected = OOSClassifier(LogisticRegression(), cv=3, random_state=0)
    expected.fit(X, y, sample_weight=weight)
    np.testing.assert_allclose(search.predict_proba(X), expected.predict_proba(X))


class TestInputErrors:
    def test_sparse(self, data):
        X, y = data
        with pytest.raises(TypeError, match="Sparse X is not supported"):
            OOSClassifier(LogisticRegression(), id_col=None).fit(sparse.csr_matrix(X), y)

    @pytest.mark.parametrize("make", [np.asarray, pd.Series])
    def test_one_dimensional(self, data, make):
        X, y = data
        with pytest.raises(ValueError, match="Reshape your data"):
            OOSClassifier(LogisticRegression(), id_col=None).fit(make(X["a"]), y)

    def test_no_features(self, data):
        X, y = data
        with pytest.raises(ValueError, match=r"0 feature\(s\)"):
            OOSClassifier(LogisticRegression()).fit(X[["id"]], y)

    def test_no_target(self, data):
        with pytest.raises(ValueError, match="target y is None"):
            OOSClassifier(LogisticRegression()).fit(data[0], None)


POSITIONS = "id_col=None identifies array rows by position"
EXPECTED_FAILURES = {
    # Rows of an array are matched to the training rows by position, so
    # predictions depend on the order and the number of rows by design
    "check_methods_sample_order_invariance": POSITIONS,
    "check_methods_subset_invariance": POSITIONS,
    "check_fit_idempotent": POSITIONS,
    "check_decision_proba_consistency": POSITIONS,
    "check_sample_weight_equivalence_on_dense_data": POSITIONS,
    "check_sample_weights_invariance": POSITIONS,
    "check_dict_unchanged": "last_routing_ describes the latest prediction call",
    "check_dtype_object": "labels are checked by the wrapped estimator",
}


@pytest.mark.skipif(
    "expected_failed_checks" not in inspect.signature(check_estimator).parameters,
    reason="needs scikit-learn 1.6",
)
@pytest.mark.parametrize(
    "model",
    [
        OOSClassifier(LogisticRegression(), id_col=None, cv=3),
        OOSRegressor(Ridge(), id_col=None, cv=3),
        OOSTransformer(StandardScaler(), id_col=None, cv=3),
        OOSCalibratedClassifier(LogisticRegression(), id_col=None, cv=3),
        OOSConformalClassifier(LogisticRegression(), id_col=None, cv=3),
        OOSConformalRegressor(Ridge(), id_col=None, cv=3),
        OOSStackingClassifier([("lr", LogisticRegression())], id_col=None, cv=3),
        OOSStackingRegressor([("lr", Ridge())], id_col=None, cv=3),
    ],
    ids=lambda m: type(m).__name__,
)
@pytest.mark.filterwarnings("ignore")
def test_check_estimator(model):
    kwargs = {"on_skip": None} if "on_skip" in inspect.signature(check_estimator).parameters else {}
    check_estimator(model, expected_failed_checks=EXPECTED_FAILURES, **kwargs)


def test_probability_svm(data):
    X, y = data
    if tuple(map(int, sklearn.__version__.split(".")[:2])) >= (1, 9):
        pytest.skip("SVC(probability=True) is deprecated")
    assert not hasattr(OOSClassifier(SVC()), "predict_proba")
    assert hasattr(OOSClassifier(SVC(probability=True)).fit(X, y), "predict_proba")
