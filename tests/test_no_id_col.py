"""``id_col=None``: rows are identified by a unique index, else by position."""

import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from test_noise_matrix import WRAPPERS, noise_data

from outofsample import (
    OOSClassifier,
    OOSPipeline,
    OOSRegressor,
    OOSTransformer,
    load_model,
    routing_report,
    save_model,
)


def _fit(wrapper, X, y, **kwargs):
    make, score = WRAPPERS[wrapper]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return make(id_col=None, cv=5, random_state=0, **kwargs).fit(X, y), score


def _frame(index=None):
    X, y = noise_data("int", grouped=False)
    X = X.drop(columns="id")
    if index is not None:
        X.index = index
    return X, y


@pytest.mark.parametrize("wrapper", WRAPPERS)
class TestEveryWrapper:
    def test_index_identifies_reordered_rows_and_subsets(self, wrapper):
        X, y = _frame([f"row{i}" for i in range(240)])
        model, score = _fit(wrapper, X, y)
        full = score(model, X)
        order = np.random.RandomState(1).permutation(240)
        np.testing.assert_allclose(score(model, X.iloc[order]), full[order])
        assert model.last_routing_["n_general"] == 0
        np.testing.assert_allclose(score(model, X.iloc[100:]), full[100:])
        assert routing_report(model, X.iloc[100:])["n_general"] == 0

    def test_new_index_labels_are_new_rows(self, wrapper):
        X, y = _frame()
        model, score = _fit(wrapper, X, y)
        score(model, X.set_axis(np.arange(1000, 1240)))
        assert model.last_routing_["n_general"] == 240

    def test_positions_of_another_number_of_rows(self, wrapper):
        X, y = _frame()
        model, score = _fit(wrapper, X.to_numpy(), y)
        assert len(score(model, X.to_numpy())) == 240
        with pytest.raises(ValueError, match="X has 140 rows and the model was fitted on 240"):
            score(model, X.to_numpy()[100:])
        with pytest.raises(ValueError, match="X has 140 rows"):
            routing_report(model, X.to_numpy()[100:])

    @pytest.mark.parametrize("fmt", ["joblib", "pickle"])
    def test_saved_model_keeps_the_rule(self, wrapper, fmt, tmp_path):
        X, y = _frame([f"row{i}" for i in range(240)])
        model, score = _fit(wrapper, X, y)
        if fmt == "pickle":
            joblib.dump(model, tmp_path / "m")
            loaded = joblib.load(tmp_path / "m")
        else:
            save_model(model, tmp_path)
            loaded = load_model(tmp_path)
        np.testing.assert_allclose(score(loaded, X.iloc[::-1]), score(model, X)[::-1])
        with pytest.raises(ValueError, match="by their index labels"):
            score(loaded, X.to_numpy())


def _model(X, y, **kwargs):
    return OOSClassifier(LogisticRegression(), id_col=None, random_state=0, **kwargs).fit(X, y)


def test_default_index_and_array_are_interchangeable():
    X, y = _frame()
    model = _model(X.to_numpy(), y)
    expected = model.predict_proba(X.to_numpy())
    on_frame = _model(X.set_axis(range(4), axis=1), y)
    np.testing.assert_allclose(on_frame.predict_proba(X.to_numpy()), expected)


def test_repeated_index_labels_use_positions():
    X, y = _frame(np.repeat(np.arange(120), 2))
    model = _model(X, y)
    assert set(model.id_to_fold_) == set(range(240))
    model.predict(X)
    with pytest.raises(ValueError, match="Row positions cannot identify"):
        model.predict(X.iloc[:50])
    relaxed = _model(X, y, strict=False)
    with pytest.warns(UserWarning, match="Row positions cannot identify"):
        relaxed.predict(X.iloc[:50])


def test_explicit_ids_are_needed_again():
    X, y = _frame()
    model = OOSClassifier(LogisticRegression(), id_col=None).fit(X, y, ids=np.arange(240) + 7)
    model.predict(X, ids=np.arange(240) + 7)
    with pytest.raises(ValueError, match="fitted with explicit ids"):
        model.predict(X)


def test_time_zone_aware_index():
    X, y = _frame(pd.date_range("2024", periods=240, tz="Europe/Berlin"))
    model = _model(X, y)
    model.predict(X.iloc[::-1])
    assert model.last_routing_["n_general"] == 0


def test_refresh_adds_rows():
    X, y = _frame([f"row{i}" for i in range(240)])
    model = OOSRegressor(LinearRegression(), id_col=None, random_state=0)
    model.fit(X.iloc[:200], y[:200])
    # New rows first: only the labels tell which rows are known
    order = np.r_[200:240, 0:200]
    model.refresh(X.iloc[order], y[order])
    assert model.refresh_info_["n_new_ids"] == 40
    model.predict(X)
    assert model.last_routing_["n_general"] == 0

    model = OOSRegressor(LinearRegression(), id_col=None, random_state=0)
    model.fit(X.to_numpy()[:200], y[:200]).refresh(X.to_numpy(), y)
    model.predict(X.to_numpy())
    assert model.last_routing_["n_general"] == 0


def test_pipeline_of_several_steps():
    X, y = _frame([f"row{i}" for i in range(240)])
    steps = [("a", StandardScaler()), ("b", StandardScaler()), ("c", LogisticRegression())]
    for nested in ("auto", True):
        model = OOSPipeline(steps, id_col=None, random_state=0, nested=nested).fit(X, y)
        full = model.predict_proba(X)
        np.testing.assert_allclose(model.predict_proba(X.iloc[::-1]), full[::-1])


def test_transformer():
    X, _y = _frame([f"row{i}" for i in range(240)])
    model = OOSTransformer(StandardScaler(), id_col=None, random_state=0)
    out = model.fit_transform(X)
    np.testing.assert_allclose(model.transform(X.iloc[::-1]), out[::-1])


def test_cross_val_score_scores_new_rows_with_the_general_model():
    X, y = _frame()
    y = (X["a"] > 0).astype(int)
    scores = cross_val_score(OOSClassifier(LogisticRegression(), id_col=None, cv=3), X, y)
    np.testing.assert_allclose(scores, cross_val_score(LogisticRegression(), X, y))
