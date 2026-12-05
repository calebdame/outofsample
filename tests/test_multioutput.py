"""Tests for multi-output classification with OOSClassifier."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from outofsample import OOSClassifier


class TestMultiOutputClassifier:
    def test_multioutput_classifier_fit_predict(self):
        rng = np.random.RandomState(42)
        n = 60
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = np.column_stack(
            [
                (X["feat1"] > 0).astype(int).values,
                (X["feat2"] > 0).astype(int).values,
            ]
        )
        model = OOSClassifier(
            MultiOutputClassifier(LogisticRegression(max_iter=1000)),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (n, 2)

    def test_multioutput_predict_proba(self):
        rng = np.random.RandomState(42)
        n = 60
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = np.column_stack(
            [
                (X["feat1"] > 0).astype(int).values,
                (X["feat2"] > 0).astype(int).values,
            ]
        )
        model = OOSClassifier(
            MultiOutputClassifier(LogisticRegression(max_iter=1000)),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        # MultiOutputClassifier.predict_proba returns a list of arrays
        assert isinstance(probs, list)
        assert len(probs) == 2  # one per output
        for p in probs:
            assert p.shape == (n, 2)
