"""Tests for OOSPipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import OOSPipeline


class TestBasicPipeline:
    def test_cv_results(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy"],
        )
        pipe.fit(X, y)
        assert "overall" in pipe.cv_results_
        assert "accuracy" in pipe.cv_results_["overall"]


class TestCompositeCvResults:
    """Regression tests: cv_results_ must be reachable when the final step
    is a calibrated or conformal wrapper."""

    def test_calibrated_final_step_cv_results(self, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", OOSCalibratedClassifier(LogisticRegression(max_iter=1000))),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        assert "overall" in pipe.cv_results_

    def test_conformal_final_step_cv_results(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", OOSConformalRegressor(LinearRegression(), alpha=0.1)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        assert "overall" in pipe.cv_results_

    def test_calibrated_direct_cv_results(self, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        model.fit(X, y)
        assert "overall" in model.cv_results_
        assert len(model.cv_results_["folds"]) == 3

    def test_conformal_direct_cv_results(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert "overall" in model.cv_results_


class TestPipelineStepObjects:
    def test_final_wrapper_step_not_mutated(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        final = OOSConformalRegressor(LinearRegression(), alpha=0.2, cv=7, id_col="other")
        before = {k: v for k, v in final.get_params(deep=False).items() if k != "estimator"}
        pipe = OOSPipeline(steps=[("scaler", StandardScaler()), ("reg", final)], id_col="id", cv=3)
        pipe.fit(X, y)
        after = {k: v for k, v in final.get_params(deep=False).items() if k != "estimator"}
        assert after == before
        assert not hasattr(final, "oos_regressor_")
        assert pipe.final_estimator_ is not final
        assert pipe.final_estimator_.alpha == 0.2
        assert len(pipe.final_estimator_.oos_regressor_.models_) == 3

    def test_refit_reuses_clean_step(self, regression_data):
        X, y = regression_data
        pipe = OOSPipeline(
            steps=[("scaler", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            cv=3,
            random_state=0,
        )
        first = pipe.fit(X, y).predict(X)
        np.testing.assert_allclose(pipe.fit(X, y).predict(X), first)


class TestPositionalIdColumn:
    @staticmethod
    def _data(as_frame, position):
        rng = np.random.RandomState(0)
        X = rng.randn(300, 3)
        y = (X[:, 0] > 0).astype(int)
        X = np.insert(X, position, rng.permutation(300), axis=1)
        return (pd.DataFrame(X, columns=list("wxyz")) if as_frame else X), y

    @pytest.mark.parametrize("position", [0, 2])
    @pytest.mark.parametrize("as_frame", [True, False], ids=["frame", "array"])
    def test_every_step_uses_the_id_column(self, as_frame, position):
        X, y = self._data(as_frame, position)
        steps = [
            ("a", StandardScaler()),
            ("b", StandardScaler()),
            ("tree", DecisionTreeClassifier(random_state=0)),
        ]
        pipe = OOSPipeline(steps, id_col=position, random_state=0).fit(X, y)
        ids = np.asarray(X)[:, position]
        assert set(pipe.final_estimator_.id_to_fold_) == set(ids)
        assert pipe.n_features_in_ == 3
        assert all(m[-1].n_features_in_ == 3 for m in pipe.final_estimator_.models_)
        order = np.random.RandomState(1).permutation(300)
        shuffled = X.iloc[order] if as_frame else X[order]
        np.testing.assert_array_equal(pipe.predict(shuffled), pipe.predict(X)[order])
        assert pipe.last_routing_["n_general"] == 0
        assert (pipe.predict(X) == y).mean() > 0.95
