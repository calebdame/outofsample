"""Tests for OOSRegressor."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from outofsample import OOSRegressor


class TestBasicRegression:
    def test_no_predict_proba(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert not hasattr(model, "predict_proba")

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
        with pytest.raises(AttributeError, match="has no attribute 'decision_function'"):
            model.decision_function(X)
