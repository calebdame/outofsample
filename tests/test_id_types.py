"""Prediction IDs must be able to match training IDs (no silent in-sample fallback)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSPUClassifier,
    OOSRegressor,
    OOSTransformer,
    load_model,
    save_model,
)
from outofsample._validation import id_kind


def _frame(ids, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ids)
    X = pd.DataFrame({"id": ids, "feat1": rng.randn(n), "feat2": rng.randn(n)})
    y = X["feat1"].to_numpy() + rng.randn(n) * 0.3
    return X, y


class TestIdKind:
    @pytest.mark.parametrize(
        ("ids", "kind"),
        [
            (np.arange(3), "numeric"),
            (np.array([1.0, 2.5]), "numeric"),
            (np.array([1, 2.5], dtype=object), "numeric"),
            (np.array(["a", "b"]), "string"),
            (np.array(["a", "b"], dtype=object), "string"),
            (pd.Series(["a", "b"], dtype="string").to_numpy(), "string"),
            (pd.date_range("2020-01-01", periods=2).to_numpy(), "datetime"),
            (np.array([pd.Timestamp("2020-01-01")], dtype=object), "datetime"),
            (np.array([1, "a"], dtype=object), "mixed"),
        ],
    )
    def test_kinds(self, ids, kind):
        assert id_kind(ids) == kind


class TestPredictIdMismatch:
    def test_string_ids_for_int_model_raise(self):
        X, y = _frame(np.arange(60))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0).fit(X, y)
        X_str = X.assign(id=X["id"].astype(str))
        with pytest.raises(ValueError, match="trained with numeric IDs"):
            model.predict(X_str)

    def test_mismatch_warns_when_not_strict(self):
        X, y = _frame(np.arange(60))
        model = OOSRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, strict=False
        ).fit(X, y)
        X_str = X.assign(id=X["id"].astype(str))
        with pytest.warns(UserWarning, match="trained with numeric IDs"):
            preds = model.predict(X_str)
        np.testing.assert_allclose(preds, model.general_model_.predict(X[["feat1", "feat2"]]))

    def test_explicit_ids_argument_checked(self):
        X, y = _frame(np.arange(60))
        model = OOSRegressor(LinearRegression(), id_col=None, cv=3, random_state=0)
        model.fit(X.drop(columns="id"), y, ids=[f"r{i}" for i in range(60)])
        with pytest.raises(ValueError, match="trained with string IDs"):
            model.predict(X.drop(columns="id"), ids=np.arange(60))

    def test_float_ids_match_int_training_ids(self):
        """Numeric IDs of a different width still match: no error."""
        X, y = _frame(np.arange(60))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0).fit(X, y)
        np.testing.assert_allclose(
            model.predict(X.assign(id=X["id"].astype(float))), model.predict(X)
        )

    def test_unseen_ids_of_same_type_are_fine(self):
        X, y = _frame(np.arange(60))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0).fit(X, y)
        model.predict(X.assign(id=X["id"] + 1000))

    @pytest.mark.parametrize("wrapper", ["classifier", "calibrated", "conformal", "transformer"])
    def test_wrappers_check_ids(self, wrapper):
        X, y = _frame(np.arange(60))
        yc = (y > 0).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if wrapper == "classifier":
                model = OOSClassifier(LogisticRegression(), id_col="id", cv=3).fit(X, yc)
                call = model.predict_proba
            elif wrapper == "calibrated":
                model = OOSCalibratedClassifier(LogisticRegression(), id_col="id", cv=3)
                call = model.fit(X, yc).predict_proba
            elif wrapper == "conformal":
                model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3)
                call = model.fit(X, y).predict_interval
            else:
                model = OOSTransformer(StandardScaler(), id_col="id", cv=3).fit(X)
                call = model.transform
        with pytest.raises(ValueError, match="Prediction IDs are string"):
            call(X.assign(id=X["id"].astype(str)))

    @pytest.mark.parametrize("method", ["elkan-noto", "bagging"])
    def test_pu_checks_ids(self, method):
        X, y = _frame(np.arange(120))
        s = ((y > 0) & (np.random.RandomState(0).rand(120) < 0.6)).astype(int)
        model = OOSPUClassifier(
            LogisticRegression(), id_col="id", cv=3, method=method, n_bags=5, random_state=0
        ).fit(X, s)
        with pytest.raises(ValueError, match="Prediction IDs are string"):
            model.predict_proba(X.assign(id=X["id"].astype(str)))

    def test_loaded_model_still_checks(self, tmp_path):
        X, y = _frame(np.arange(60))
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0).fit(X, y)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        with pytest.raises(ValueError, match="trained with numeric IDs"):
            loaded.predict(X.assign(id=X["id"].astype(str)))


class TestMixedTrainingIds:
    def test_mixed_type_ids_rejected_at_fit(self):
        X, y = _frame(np.array([i if i % 2 else f"s{i}" for i in range(40)], dtype=object))
        with pytest.raises(ValueError, match="IDs mix several types"):
            OOSRegressor(LinearRegression(), id_col="id", cv=3).fit(X, y)


@pytest.mark.parametrize("dtype", [float, object])
def test_floats_that_skip_integers(dtype):
    """From 2^53 on, neighbouring integers become the same float."""
    X = pd.DataFrame({"a": np.arange(40.0)})
    ids = (2.0**53 + 2 * np.arange(40)).astype(dtype)
    with pytest.raises(ValueError, match="floats of 9007199254740992 or more"):
        OOSRegressor(LinearRegression()).fit(X, X["a"], ids=ids)
    OOSRegressor(LinearRegression()).fit(X, X["a"], ids=ids - 2.0**52)
