"""Shared test fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def binary_clf_data():
    """Binary classification dataset with an 'id' column."""
    rng = np.random.RandomState(42)
    n = 100
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y = (X["feat1"] + X["feat2"] > 0).astype(int).values
    return X, y


@pytest.fixture
def binary_clf_small():
    """Smaller binary classification dataset."""
    rng = np.random.RandomState(42)
    n = 30
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y = (X["feat1"] + X["feat2"] > 0).astype(int).values
    return X, y


@pytest.fixture
def regression_data():
    """Regression dataset with an 'id' column."""
    rng = np.random.RandomState(42)
    n = 100
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y = X["feat1"] * 2 + X["feat2"] + rng.randn(n) * 0.1
    return X, y.values


@pytest.fixture
def multiclass_data():
    """Multiclass classification dataset."""
    rng = np.random.RandomState(42)
    n = 120
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y = (X["feat1"] + X["feat2"]).apply(lambda v: 0 if v < -0.5 else (1 if v < 0.5 else 2)).values
    return X, y


@pytest.fixture
def duplicate_id_data():
    """Dataset with duplicate IDs."""
    rng = np.random.RandomState(0)
    n = 20
    ids = np.repeat(np.arange(n // 2), 2)
    X = pd.DataFrame(
        {
            "id": ids,
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y = (X["feat1"] + X["feat2"] > 0).astype(int).values
    return X, y
