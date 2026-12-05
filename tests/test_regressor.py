"""Tests for OOSRegressor."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from outofsample import OOSModel, OOSRegressor


class TestBasicRegression:
    def test_fit_predict(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(X)

    def test_no_predict_proba(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert not hasattr(model, "predict_proba")

    def test_score_is_r2(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        score = model.score(X, y)
        assert isinstance(score, float)

    def test_coef_passthrough(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert hasattr(model, "coef_")
        np.testing.assert_array_equal(model.coef_, model.general_model_.coef_)

    def test_cv_results(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert "overall" in model.cv_results_
        assert "folds" in model.cv_results_
        assert len(model.cv_results_["folds"]) == 3
        assert "r2" in model.cv_results_["overall"]

    def test_custom_scoring(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(
            LinearRegression(),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["r2", "neg_mean_squared_error"],
        )
        model.fit(X, y)
        assert "r2" in model.cv_results_["overall"]
        assert "neg_mean_squared_error" in model.cv_results_["overall"]


class TestRegressorDecisionFunction:
    def test_decision_function_not_available(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        with pytest.raises(AttributeError, match="does not implement decision_function"):
            model.decision_function(X)


class TestFactory:
    def test_oos_model_regressor(self, regression_data):
        X, y = regression_data
        model = OOSModel(LinearRegression(), id_col="id", cv=3, random_state=0)
        assert isinstance(model, OOSRegressor)
        model.fit(X, y)
        assert len(model.predict(X)) == len(X)
