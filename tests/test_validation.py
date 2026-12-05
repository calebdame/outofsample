"""Tests for input validation and error handling."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from outofsample import OOSClassifier


class TestIdColErrors:
    def test_invalid_id_col_index(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=99, cv=3)
        with pytest.raises(ValueError, match="out of range"):
            model.fit(X, y)

    def test_invalid_id_col_name(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="nonexistent", cv=3)
        with pytest.raises(ValueError, match="not found"):
            model.fit(X, y)

    def test_ids_length_mismatch_fit(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=None, cv=3)
        with pytest.raises(ValueError, match="ids length"):
            model.fit(X, y, ids=np.arange(5))

    def test_ids_length_mismatch_predict(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=None, cv=3, random_state=0)
        model.fit(X, y)
        with pytest.raises(ValueError, match="ids length"):
            model.predict(X, ids=np.arange(5))

    def test_negative_id_col_index(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=-1, cv=3)
        with pytest.raises(ValueError, match="out of range"):
            model.fit(X, y)


class TestPredictBeforeFit:
    def test_predict_before_fit_raises(self, binary_clf_small):
        X, _y = binary_clf_small
        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises((ValueError, AttributeError)):
            model.predict(X)

    def test_predict_proba_before_fit_raises(self, binary_clf_small):
        X, _y = binary_clf_small
        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises((ValueError, AttributeError)):
            model.predict_proba(X)


class TestBadInput:
    def test_non_iterable_x_raises(self):
        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises(TypeError):
            model.fit(42, [1, 2])


class TestMultiOutput:
    def test_validate_target_2d_numpy(self):
        from outofsample._validation import validate_target

        y_2d = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        result = validate_target(y_2d)
        assert result.ndim == 2
        assert result.shape == (4, 2)
        np.testing.assert_array_equal(result, y_2d)

    def test_validate_target_dataframe(self):
        from outofsample._validation import validate_target

        y_df = pd.DataFrame({"a": [1, 0, 1], "b": [0, 1, 0]})
        result = validate_target(y_df)
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result, y_df.to_numpy())
