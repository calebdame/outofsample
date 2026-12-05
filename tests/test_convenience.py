"""Tests for predict_oos convenience function."""

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from outofsample import predict_oos


class TestPredictOOS:
    def test_basic_classification(self, binary_clf_data):
        X, y = binary_clf_data
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=5,
            random_state=0,
        )
        assert "predictions" in result
        assert "ids" in result
        assert "fold_indices" in result
        assert "cv_results" in result
        assert len(result["predictions"]) == len(X)
        assert len(result["ids"]) == len(X)

    def test_original_row_order(self, binary_clf_data):
        X, y = binary_clf_data
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=5,
            random_state=0,
        )
        # IDs should be in original order (0, 1, 2, ..., n-1)
        np.testing.assert_array_equal(result["ids"], X["id"].values)

    def test_probabilities_included(self, binary_clf_small):
        X, y = binary_clf_small
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=3,
            random_state=0,
        )
        assert result["probabilities"] is not None
        assert result["probabilities"].shape[0] == len(X)

    def test_regression_no_probabilities(self, regression_data):
        X, y = regression_data
        result = predict_oos(
            LinearRegression(),
            X,
            y,
            id_col="id",
            cv=3,
            random_state=0,
        )
        assert result["probabilities"] is None
        assert len(result["predictions"]) == len(X)

    def test_cv_results_present(self, binary_clf_small):
        X, y = binary_clf_small
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy"],
        )
        assert "overall" in result["cv_results"]
        assert "folds" in result["cv_results"]
        assert "accuracy" in result["cv_results"]["overall"]

    def test_fold_indices_present(self, binary_clf_small):
        X, y = binary_clf_small
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=3,
            random_state=0,
        )
        assert set(np.unique(result["fold_indices"])) == {0, 1, 2}

    def test_predict_oos_with_scoring(self, binary_clf_small):
        X, y = binary_clf_small
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X,
            y,
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy"],
        )
        assert "cv_results" in result
        assert "accuracy" in result["cv_results"]["overall"]
        assert len(result["cv_results"]["folds"]) == 3
        for fold_result in result["cv_results"]["folds"]:
            assert "accuracy" in fold_result

    def test_predict_oos_with_explicit_ids(self, binary_clf_small):
        X, y = binary_clf_small
        ids = X["id"].values.copy()
        X_noid = X.drop(columns=["id"])
        result = predict_oos(
            LogisticRegression(max_iter=1000),
            X_noid,
            y,
            id_col=None,
            ids=ids,
            cv=3,
            random_state=0,
        )
        assert len(result["predictions"]) == len(X)
        np.testing.assert_array_equal(result["ids"], ids)
