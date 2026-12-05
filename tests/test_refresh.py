"""Tests for refresh(): adding rows/IDs without a full retrain."""

import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingRegressor,
    OOSTransformer,
    load_model,
    save_model,
)
from outofsample._refresh import stable_fold


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


FIT_COUNT = {"n": 0}


class RecordingRegressor(RegressorMixin, BaseEstimator):
    """Remembers the ``tag`` column (a copy of the ID) of its training rows."""

    def fit(self, X, y, sample_weight=None):
        FIT_COUNT["n"] += 1
        self.seen_ = set(X["tag"].tolist())
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class RecordingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        FIT_COUNT["n"] += 1
        self.seen_ = set(X["tag"].tolist())
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])

    def predict_proba(self, X):
        p = np.zeros((len(X), len(self.classes_)))
        p[:, 0] = 1.0
        return p


class RecordingTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        FIT_COUNT["n"] += 1
        self.seen_ = set(X["tag"].tolist())
        return self

    def transform(self, X):
        return X[["x"]].to_numpy() * 2


def _data(n=120, seed=0, start=0, per_group=1):
    rng = np.random.RandomState(seed)
    ids = np.arange(start, start + n)
    X = pd.DataFrame({"id": ids, "tag": ids, "x": rng.randn(n), "grp": (ids // 4).astype(int)})
    y = X["x"].to_numpy() + rng.randn(n) * 0.1
    return X, y


def _grown(n_old=120, n_new=40):
    X_old, y_old = _data(n_old, seed=0)
    X_new, y_new = _data(n_new, seed=1, start=n_old)
    return X_old, y_old, pd.concat([X_old, X_new], ignore_index=True), np.r_[y_old, y_new]


def _assert_leak_free(model, X, group_col=None):
    """No row is routed to a fold model that trained on its ID (or group)."""
    for id_, grp in zip(X["id"].tolist(), X["grp"].tolist(), strict=True):
        fold = model.id_to_fold_[id_]
        seen = model.models_[fold].seen_
        assert id_ not in seen
        if group_col is not None:
            mates = set(X.loc[X["grp"] == grp, "tag"].tolist())
            assert not (mates & seen)


# ----------------------------------------------------------------------
# Leakage invariants
# ----------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["append", "assign"])
@pytest.mark.parametrize("group_col", [None, "grp"])
def test_refresh_routes_no_row_to_model_trained_on_it(strategy, group_col):
    X_old, y_old, X_all, y_all = _grown()
    kw = {"group_col": group_col} if group_col else {}
    X_fit = X_old if group_col else X_old.drop(columns="grp")
    X_ref = X_all if group_col else X_all.drop(columns="grp")
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0, **kw).fit(X_fit, y_old)
    model.refresh(X_ref, y_all, strategy=strategy)
    _assert_leak_free(model, X_all, group_col)
    # Unseen IDs still go to the general model, which saw every row
    assert model.general_model_.seen_ == set(X_all["tag"].tolist())


@pytest.mark.parametrize("strategy", ["append", "assign"])
def test_refresh_duplicate_ids_stay_together(strategy):
    X_old, y_old = _data(120)
    X_old["id"] = X_old["id"] // 3  # 40 IDs with three rows each
    X_new, y_new = _data(30, seed=1, start=120)
    X_new["id"] = np.r_[np.full(3, 5), X_new["id"].to_numpy()[3:] // 3]  # 3 rows of known ID 5
    X_all = pd.concat([X_old, X_new], ignore_index=True)
    y_all = np.r_[y_old, y_new]
    model = OOSRegressor(RecordingRegressor(), cv=4, random_state=0)
    model.fit(X_old.drop(columns="grp"), y_old)
    fold_of_5 = model.id_to_fold_[5]
    model.refresh(X_all.drop(columns="grp"), y_all, strategy=strategy)
    assert model.id_to_fold_[5] == fold_of_5
    for id_ in X_all["id"].unique().tolist():
        tags = set(X_all.loc[X_all["id"] == id_, "tag"].tolist())
        assert not (tags & model.models_[model.id_to_fold_[id_]].seen_)


def test_refresh_with_updated_label_of_known_id_is_leak_free():
    X, y = _data(100)
    X = X.drop(columns="grp")
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0).fit(X, y)
    y2 = y.copy()
    y2[7] += 10.0
    model.refresh(X, y2, strategy="assign")
    _assert_leak_free(model, X.assign(grp=0))
    # Every fold except the one holding ID 7 trains on row 7 and is refit
    fold_7 = model.id_to_fold_[7]
    assert sorted(model.refresh_info_["refit_folds"]) == [k for k in range(5) if k != fold_7]


# ----------------------------------------------------------------------
# Cost: only affected models are refit
# ----------------------------------------------------------------------


def test_append_trains_only_the_general_model():
    X_old, y_old, X_all, y_all = _grown()
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0)
    model.fit(X_old.drop(columns="grp"), y_old)
    old_general = model.general_model_
    FIT_COUNT["n"] = 0
    model.refresh(X_all.drop(columns="grp"), y_all)
    assert FIT_COUNT["n"] == 1
    assert len(model.models_) == 6
    assert model.models_[5] is old_general
    assert model.refresh_info_["new_fold"] == 5
    assert model.refresh_info_["n_new_ids"] == 40


def test_assign_refits_only_changed_folds():
    X, y = _data(100)
    X = X.drop(columns="grp")
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0).fit(X, y)
    before = list(model.models_)
    y2 = y.copy()
    y2[3] += 1.0
    FIT_COUNT["n"] = 0
    model.refresh(X, y2, strategy="assign")
    fold_3 = model.id_to_fold_[3]
    assert FIT_COUNT["n"] == 4 + 1  # four fold models + general
    assert model.models_[fold_3] is before[fold_3]


def test_refresh_with_unchanged_data_is_noop():
    X, y = _data(100)
    X = X.drop(columns="grp")
    for strategy in ("append", "assign"):
        model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0).fit(X, y)
        models, general = list(model.models_), model.general_model_
        FIT_COUNT["n"] = 0
        model.refresh(X, y, strategy=strategy)
        assert FIT_COUNT["n"] == 0
        assert model.models_ == models and model.general_model_ is general
        assert model.refresh_info_["general_refit"] is False


def test_sample_weight_change_triggers_refit():
    X, y = _data(100)
    X = X.drop(columns="grp")
    w = np.ones(100)
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0).fit(X, y, sample_weight=w)
    model.refresh(X, y, strategy="assign", sample_weight=w)
    assert model.refresh_info_["general_refit"] is False
    w2 = w.copy()
    w2[0] = 2.0
    model.refresh(X, y, strategy="assign", sample_weight=w2)
    assert len(model.refresh_info_["refit_folds"]) == 4


# ----------------------------------------------------------------------
# Predictions and bookkeeping
# ----------------------------------------------------------------------


def test_append_keeps_predictions_of_existing_rows():
    X_old, y_old, X_all, y_all = _grown()
    X_old, X_all = X_old.drop(columns=["grp", "tag"]), X_all.drop(columns=["grp", "tag"])
    model = OOSRegressor(LinearRegression(), cv=5, random_state=0).fit(X_old, y_old)
    before = model.predict(X_old)
    model.refresh(X_all, y_all)
    np.testing.assert_array_equal(model.predict(X_old), before)


def test_assign_keeps_predictions_of_untouched_folds():
    X, y = _data(100)
    X = X.drop(columns=["grp", "tag"])
    model = OOSRegressor(LinearRegression(), cv=5, random_state=0).fit(X, y)
    before = model.predict(X)
    y2 = y.copy()
    y2[3] += 1.0
    model.refresh(X, y2, strategy="assign")
    held = np.array([model.id_to_fold_[i] for i in X["id"]]) == model.id_to_fold_[3]
    np.testing.assert_array_equal(model.predict(X)[held], before[held])
    assert not np.allclose(model.predict(X)[~held], before[~held])


def test_oos_predictions_and_metrics_recomputed():
    X_old, y_old, X_all, y_all = _grown()
    X_all = X_all.drop(columns=["grp", "tag"])
    model = OOSRegressor(LinearRegression(), cv=5, random_state=0)
    model.fit(X_old.drop(columns=["grp", "tag"]), y_old).refresh(X_all, y_all, strategy="assign")
    oos = model.get_oos_predictions()
    assert len(oos["ids"]) == len(X_all)
    order = np.argsort(oos["ids"])
    np.testing.assert_allclose(oos["predictions"][order], model.predict(X_all))
    assert len(model.cv_results_["folds"]) == 5
    assert "r2" in model.cv_results_["overall"]


def test_refresh_with_new_class():
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"id": np.arange(150), "x": rng.randn(150), "z": rng.randn(150)})
    y = (X["x"] > 0).astype(int).to_numpy()
    X_new = pd.DataFrame({"id": np.arange(150, 180), "x": rng.randn(30) + 3, "z": rng.randn(30)})
    X_all = pd.concat([X, X_new], ignore_index=True)
    y_all = np.r_[y, np.full(30, 2)]
    model = OOSClassifier(LogisticRegression(), cv=5, random_state=0).fit(X, y)
    model.refresh(X_all, y_all)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    proba = model.predict_proba(X_all)
    assert proba.shape == (180, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba[:150, 2] == 0)  # old folds never saw class 2
    assert "probabilities" in model.get_oos_predictions()


def test_known_ids_keep_their_fold():
    X_old, y_old, X_all, y_all = _grown()
    X_old, X_all = X_old.drop(columns="grp"), X_all.drop(columns="grp")
    for strategy in ("append", "assign"):
        model = OOSRegressor(LinearRegression(), cv=5, random_state=0).fit(X_old, y_old)
        before = dict(model.id_to_fold_)
        model.refresh(X_all, y_all, strategy=strategy)
        assert all(model.id_to_fold_[k] == v for k, v in before.items())
        if strategy == "assign":
            for id_ in range(120, 160):
                assert model.id_to_fold_[id_] == stable_fold(id_, 5)


# ----------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------


def test_stable_fold_is_process_independent():
    values = ["a", "customer-17", 3, 4.0, 2.5]
    expected = [stable_fold(v, 7) for v in values]
    code = (
        "from outofsample._refresh import stable_fold;"
        f"print([stable_fold(v, 7) for v in {values!r}])"
    )
    for seed in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        assert json.loads(out.stdout) == expected
    # Equal dict keys hash equally (4 == 4.0 == np.int64(4))
    assert stable_fold(4, 7) == stable_fold(4.0, 7) == stable_fold(np.int64(4), 7)


def test_assign_is_deterministic_across_fits():
    X_old, y_old, X_all, y_all = _grown()
    X_old, X_all = X_old.drop(columns="grp"), X_all.drop(columns="grp")
    maps = []
    for seed in (0, 1):
        model = OOSRegressor(LinearRegression(), cv=5, random_state=seed).fit(X_old, y_old)
        model.refresh(X_all, y_all, strategy="assign")
        maps.append({i: model.id_to_fold_[i] for i in range(120, 160)})
    assert maps[0] == maps[1]


# ----------------------------------------------------------------------
# Persistence, transformer, splitters, errors
# ----------------------------------------------------------------------


@pytest.mark.parametrize("group_col", [None, "grp"])
def test_refresh_after_load(tmp_path, group_col):
    X_old, y_old, X_all, y_all = _grown()
    if group_col is None:
        X_old, X_all = X_old.drop(columns="grp"), X_all.drop(columns="grp")
    model = OOSRegressor(RecordingRegressor(), cv=5, random_state=0, group_col=group_col)
    model.fit(X_old, y_old)
    save_model(model, tmp_path, name="m", version="v1")
    loaded = load_model(tmp_path, name="m", version="v1")
    loaded.refresh(X_old, y_old, strategy="assign")
    assert loaded.refresh_info_["general_refit"] is False  # fingerprints survived
    loaded.refresh(X_all, y_all, strategy="append")
    _assert_leak_free(loaded, X_all if group_col else X_all.assign(grp=0), group_col)
    save_model(loaded, tmp_path, name="m", version="v2")
    again = load_model(tmp_path, name="m", version="v2")
    assert len(again.models_) == 6
    assert again.group_to_fold_ == loaded.group_to_fold_


def test_refresh_after_skops_load(tmp_path):
    pytest.importorskip("skops")
    X_old, y_old, X_all, y_all = _grown()
    # Tuple group keys cannot be packed into an npz array
    X_old = X_old.assign(grp=[("g", int(g)) for g in X_old["grp"]])
    X_all = X_all.assign(grp=[("g", int(g)) for g in X_all["grp"]])
    model = OOSRegressor(LinearRegression(), cv=5, random_state=0, group_col="grp")
    model.fit(X_old, y_old)
    path = save_model(model, tmp_path, name="m", format="skops")
    assert not list(path.rglob("*.joblib"))
    loaded = load_model(tmp_path, name="m", version="v1")
    assert loaded.group_to_fold_ == model.group_to_fold_
    loaded.refresh(X_all, y_all, strategy="append")
    assert len(loaded.models_) == 6


def test_legacy_artifact_cannot_be_refreshed(tmp_path):
    X, y = _data(60)
    X = X.drop(columns="grp")
    model = OOSRegressor(LinearRegression(), cv=3).fit(X, y)
    save_model(model, tmp_path, name="m", version="v1")
    meta_path = next(tmp_path.rglob("metadata.json"))
    meta = json.loads(meta_path.read_text())
    del meta["refresh_state"]
    meta_path.write_text(json.dumps(meta))
    loaded = load_model(tmp_path, name="m", version="v1")
    with pytest.raises(ValueError, match="Call fit instead"):
        loaded.refresh(X, y)


@pytest.mark.parametrize("strategy", ["append", "assign"])
def test_transformer_refresh(strategy):
    X_old, _, X_all, _ = _grown()
    X_old, X_all = X_old.drop(columns="grp"), X_all.drop(columns="grp")
    t = OOSTransformer(RecordingTransformer(), cv=4, random_state=0).fit(X_old)
    t.refresh(X_all, strategy=strategy)
    _assert_leak_free(t, X_all.assign(grp=0))
    np.testing.assert_allclose(t._oos_transforms_, t.transform(X_all))

    s = OOSTransformer(StandardScaler(), cv=4, random_state=0).fit(X_old)
    s.refresh(X_all, strategy=strategy)
    assert s.transform(X_all).shape == (len(X_all), 2)


def test_complete_custom_splitter_is_supported():
    X_old, y_old, X_all, y_all = _grown()
    X_old, X_all = X_old.drop(columns="grp"), X_all.drop(columns="grp")
    model = OOSRegressor(RecordingRegressor(), cv=KFold(4, shuffle=True, random_state=0))
    model.fit(X_old, y_old).refresh(X_all, y_all, strategy="assign")
    _assert_leak_free(model, X_all.assign(grp=0))


def test_partial_splitter_cannot_be_refreshed():
    X, y = _data(100)
    X = X.drop(columns="grp")
    model = OOSRegressor(LinearRegression(), cv=TimeSeriesSplit(4), strict=False).fit(X, y)
    with pytest.raises(ValueError, match="held every"):
        model.refresh(X, y)


def test_refresh_validates_inputs():
    X, y = _data(100)
    X = X.drop(columns="grp")
    model = OOSRegressor(LinearRegression(), cv=5).fit(X, y)
    with pytest.raises(ValueError, match="strategy"):
        model.refresh(X, y, strategy="bogus")
    with pytest.raises(ValueError, match="same feature columns"):
        model.refresh(X.rename(columns={"x": "w"}), y)
    with pytest.raises(ValueError, match="trained with numeric"):
        model.refresh(X.assign(id=X["id"].astype(str)), y)


def test_group_conflict_raises():
    X, y = _data(100)
    model = OOSRegressor(LinearRegression(), cv=5, group_col="grp", random_state=0).fit(X, y)
    # Move ID 0 into a group that lives in another fold
    other = next(g for g, f in model.group_to_fold_.items() if f != model.id_to_fold_[0])
    X2 = X.copy()
    X2.loc[0, "grp"] = other
    with pytest.raises(ValueError, match="refresh cannot keep both"):
        model.refresh(X2, y)


@pytest.mark.parametrize(
    "wrapper",
    [
        OOSCalibratedClassifier(LogisticRegression()),
        OOSConformalRegressor(LinearRegression()),
        OOSPUClassifier(LogisticRegression()),
        OOSPipeline([("s", StandardScaler()), ("m", LinearRegression())]),
        OOSConformalQuantileRegressor(LinearRegression()),
        OOSConformalClassifier(LogisticRegression()),
        OOSStackingRegressor(estimators=[("lin", LinearRegression())]),
    ],
    ids=["calibrated", "conformal", "pu", "pipeline", "cqr", "sets", "stacking"],
)
def test_composite_wrappers_refuse_refresh(wrapper):
    X, y = _data(40)
    with pytest.raises(NotImplementedError, match="full updated data"):
        wrapper.refresh(X, y)
