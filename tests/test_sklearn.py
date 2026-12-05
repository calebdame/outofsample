"""Tests for sklearn API compliance."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from outofsample import OOSClassifier, OOSRegressor


class TestClone:
    def test_clone_classifier(self):
        original = OOSClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=5, random_state=42
        )
        cloned = clone(original)
        # Estimator objects don't have __eq__, so compare wrapper params + inner params separately
        orig_p = original.get_params(deep=False)
        clone_p = cloned.get_params(deep=False)
        assert orig_p["id_col"] == clone_p["id_col"]
        assert orig_p["cv"] == clone_p["cv"]
        assert orig_p["random_state"] == clone_p["random_state"]
        assert type(orig_p["estimator"]) is type(clone_p["estimator"])
        assert orig_p["estimator"].get_params() == clone_p["estimator"].get_params()
        assert not cloned.__sklearn_is_fitted__()

    def test_clone_regressor(self):
        original = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        cloned = clone(original)
        assert type(cloned) is type(original)
        assert cloned.cv == original.cv
        assert cloned.random_state == original.random_state

    def test_clone_preserves_nested_params(self):
        original = OOSClassifier(LogisticRegression(C=0.5, max_iter=1000), id_col="id", cv=3)
        cloned = clone(original)
        assert cloned.estimator.C == 0.5


class TestGetSetParams:
    def test_get_params_shallow(self):
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=5)
        params = model.get_params(deep=False)
        assert "estimator" in params
        assert "id_col" in params
        assert "cv" in params
        assert "random_state" in params
        assert "stratified" in params
        assert "verbose" in params
        assert "scoring" in params

    def test_get_params_deep(self):
        model = OOSClassifier(LogisticRegression(C=0.5, max_iter=1000), id_col="id", cv=5)
        params = model.get_params(deep=True)
        assert "estimator__C" in params
        assert params["estimator__C"] == 0.5

    def test_set_params_nested(self):
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id")
        model.set_params(estimator__C=0.1)
        assert model.estimator.C == 0.1

    def test_set_params_wrapper(self):
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=5)
        model.set_params(cv=3)
        assert model.cv == 3


class TestPipeline:
    def test_as_final_step(self, binary_clf_small):
        X, y = binary_clf_small
        pipe = Pipeline(
            [
                ("oos", OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3)),
            ]
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)


class TestGridSearchCV:
    def test_tune_inner_estimator(self, binary_clf_small):
        X, y = binary_clf_small
        wrapper = OOSClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        search = GridSearchCV(
            wrapper,
            {"estimator__C": [0.1, 1.0, 10.0]},
            cv=2,
            scoring="accuracy",
        )
        search.fit(X, y)
        assert hasattr(search, "best_params_")
        assert "estimator__C" in search.best_params_


class TestSklearnIsFitted:
    def test_unfitted(self):
        model = OOSClassifier(LogisticRegression(), id_col="id")
        assert not model.__sklearn_is_fitted__()

    def test_fitted(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert model.__sklearn_is_fitted__()

    def test_check_is_fitted_raises(self):
        from sklearn.utils.validation import check_is_fitted

        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises((ValueError, AttributeError)):
            check_is_fitted(model)


class TestFeatureNames:
    def test_feature_names_in(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert hasattr(model, "feature_names_in_")
        np.testing.assert_array_equal(model.feature_names_in_, ["feat1", "feat2"])

    def test_n_features_in(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert model.n_features_in_ == 2

    def test_get_feature_names_out(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        names = model.get_feature_names_out()
        np.testing.assert_array_equal(names, ["feat1", "feat2"])


class TestEstimatorType:
    def _get_estimator_type(self, model):
        """Get type in a version-agnostic way."""
        if hasattr(model, "_estimator_type"):
            return model._estimator_type
        return model.__sklearn_tags__().estimator_type

    def test_classifier_type(self):
        model = OOSClassifier(LogisticRegression(), id_col="id")
        assert self._get_estimator_type(model) == "classifier"

    def test_regressor_type(self):
        model = OOSRegressor(LinearRegression(), id_col="id")
        assert self._get_estimator_type(model) == "regressor"


class TestFeatureNamesOnlyForStrings:
    """feature_names_in_ follows sklearn: set only when every column name is a string."""

    @staticmethod
    def _data(n=90):
        rng = np.random.RandomState(0)
        X = rng.randn(n, 2)
        y = (X[:, 0] + 0.3 * rng.randn(n) > 0).astype(int)
        return X, y

    def test_ndarray_input_sets_no_feature_names(self):
        X, y = self._data()
        model = OOSClassifier(LogisticRegression(), id_col=None, cv=3, random_state=0)
        model.fit(X, y)
        assert not hasattr(model, "feature_names_in_")
        assert model.n_features_in_ == 2
        # sklearn convention: generated names when no string names were seen
        np.testing.assert_array_equal(model.get_feature_names_out(), ["x0", "x1"])

    def test_integer_column_names_set_no_feature_names(self):
        import pandas as pd

        X, y = self._data()
        df = pd.DataFrame(X)  # columns 0, 1
        model = OOSRegressor(LinearRegression(), id_col=None, cv=3, random_state=0)
        model.fit(df, y.astype(float))
        assert not hasattr(model, "feature_names_in_")

    def test_string_names_are_kept_as_object_array(self):
        import pandas as pd

        X, y = self._data()
        df = pd.DataFrame(X, columns=["a", "b"])
        df.insert(0, "id", np.arange(len(df)))
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=3, random_state=0)
        model.fit(df, y)
        np.testing.assert_array_equal(model.feature_names_in_, ["a", "b"])
        assert model.feature_names_in_.dtype == object

    def test_composites_and_transformer(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        from outofsample import (
            OOSCalibratedClassifier,
            OOSConformalRegressor,
            OOSPUClassifier,
            OOSTransformer,
            SHAPWrapper,
        )

        X, y = self._data(n=150)
        for model in (
            OOSCalibratedClassifier(LogisticRegression(), id_col=None, cv=3, random_state=0),
            OOSConformalRegressor(LinearRegression(), id_col=None, cv=3, random_state=0),
            OOSTransformer(StandardScaler(), id_col=None, cv=3, random_state=0),
            OOSPUClassifier(LogisticRegression(), id_col=None, cv=3, random_state=0),
            OOSPUClassifier(
                LogisticRegression(), id_col=None, cv=3, random_state=0, method="bagging"
            ),
        ):
            model.fit(X, y)
            assert not hasattr(model, "feature_names_in_"), type(model).__name__

        rf = OOSClassifier(
            RandomForestClassifier(n_estimators=5, random_state=0), id_col=None, cv=3
        ).fit(X, y)
        assert SHAPWrapper(rf).feature_names is None

    def test_persistence_roundtrip_without_names(self, tmp_path):
        from outofsample import load_model, save_model

        X, y = self._data()
        model = OOSClassifier(LogisticRegression(), id_col=None, cv=3, random_state=0).fit(X, y)
        save_model(model, tmp_path, name="m", version="v1")
        loaded = load_model(tmp_path, name="m", version="v1")
        assert not hasattr(loaded, "feature_names_in_")
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
