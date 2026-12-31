"""Tests for OOSStackingClassifier / OOSStackingRegressor."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSStackingClassifier,
    OOSStackingRegressor,
    load_model,
    save_model,
)

# ----------------------------------------------------------------------
# Recording estimators: every fitted instance registers the row IDs it
# trained on and predicts its own serial number, so the provenance of
# every meta-feature can be traced back to the model that produced it.
# ----------------------------------------------------------------------

_REGISTRY: list[set] = []
_TRAINING_Z: dict[int, np.ndarray] = {}


class _RecordingRegressor(RegressorMixin, BaseEstimator):
    """Records the training IDs (column ``rid``) and predicts its serial number."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.serial_ = len(_REGISTRY)
        # Base models see the features [rid, x]; meta-models with
        # passthrough see [z..., rid, x]: the ID is always second to last
        _REGISTRY.append(set(X[:, -2].astype(int).tolist()))
        # Leading columns (meta-features, for a meta-model) as seen in training
        _TRAINING_Z[self.serial_] = X[:, :-2]
        return self

    def predict(self, X):
        return np.full(len(X), float(self.serial_))


def _ids_seen_by(serials):
    seen = set()
    for s in np.unique(serials).astype(int):
        seen |= _REGISTRY[s]
    return seen


def _regression_data(n=60, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n), "rid": np.arange(n), "x": rng.randn(n)})
    y = X["x"].to_numpy() * 2 + rng.randn(n) * 0.1
    return X, y


def _clf_data(n=150, seed=0, n_classes=2):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n), "f1": rng.randn(n), "f2": rng.randn(n)})
    score = X["f1"] + 0.5 * X["f2"]
    if n_classes == 2:
        y = (score > 0).to_numpy().astype(int)
    else:
        y = np.digitize(score, np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    return X, y


# ----------------------------------------------------------------------
# Leakage invariants
# ----------------------------------------------------------------------


@pytest.mark.parametrize("nested", [True, False])
def test_no_model_in_a_rows_path_saw_its_fold(nested):
    _REGISTRY.clear()
    _TRAINING_Z.clear()
    X, y = _regression_data()
    stack = OOSStackingRegressor(
        estimators=[("a", _RecordingRegressor()), ("b", _RecordingRegressor())],
        final_estimator=_RecordingRegressor(),
        cv=4,
        random_state=0,
        passthrough=True,
        nested=nested,
        strict=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        stack.fit(X, y)

    folds = np.array([stack.id_to_fold_[i] for i in X["id"]])
    leaks = 0
    for k in range(4):
        fold_ids = set(X["id"][folds == k].tolist())
        # Base fold models and the meta fold model never trained on fold k
        for b in range(2):
            assert not (_REGISTRY[stack.base_models_[b][k].serial_] & fold_ids)
        meta = stack.meta_models_[k]
        assert not (_REGISTRY[meta.serial_] & fold_ids)
        # The meta-features the fold-k meta-model trained on were produced by
        # models (identified by their serial numbers) that never saw fold k
        Z_train = _TRAINING_Z[meta.serial_]
        assert Z_train.shape == (int((folds != k).sum()), 2)
        leaks += len(_ids_seen_by(Z_train.ravel()) & fold_ids)
        # predict() routes fold-k rows through the fold-k path
        Z_pred = stack.transform(X[folds == k])
        assert not (_ids_seen_by(Z_pred[:, :2].ravel()) & fold_ids)
        np.testing.assert_array_equal(stack.predict(X[folds == k]), float(meta.serial_))
    if nested:
        assert leaks == 0
    else:
        assert leaks > 0  # the same check flags the naive (leaky) scheme


def test_meta_features_of_meta_training_are_cross_fitted():
    """Direct check: inner meta-features never come from a model that saw fold k."""
    from outofsample._stacking import _OOSStackingBase

    _REGISTRY.clear()
    X, y = _regression_data()
    stack = OOSStackingRegressor(
        estimators=[("a", _RecordingRegressor())],
        final_estimator=LinearRegression(),
        cv=4,
        random_state=0,
    ).fit(X, y)
    folds = np.array([stack.id_to_fold_[i] for i in X["id"]])
    feats = X.drop(columns=["id"])
    n_before = len(_REGISTRY)
    fold_rows = [np.flatnonzero(folds == k) for k in range(4)]
    features = _OOSStackingBase._inner_meta_features(stack, feats, y, fold_rows)
    assert len(_REGISTRY) == n_before + 6  # one model per pair of folds
    for k, Z in enumerate(features):
        fold_ids = set(X["id"][folds == k].tolist())
        assert not (_ids_seen_by(Z.ravel()) & fold_ids)
        # and each row's meta-feature comes from a model that never saw it
        own = X["id"][folds != k].to_numpy()
        for id_, s in zip(own, Z[:, 0], strict=True):
            assert id_ not in _REGISTRY[int(s)]


def test_pure_noise_target_scores_at_chance():
    rng = np.random.RandomState(1)
    n = 300
    X = pd.DataFrame({"id": np.arange(n), **{f"f{i}": rng.randn(n) for i in range(5)}})
    y = rng.randint(0, 2, n)
    bases = [
        ("knn", KNeighborsClassifier(n_neighbors=1)),
        ("tree", DecisionTreeClassifier(random_state=0)),
    ]
    stack = OOSStackingClassifier(estimators=bases, cv=5, random_state=0).fit(X, y)
    oos_auc = roc_auc_score(y, stack.get_oos_predictions()["probabilities"][:, 1])
    assert abs(oos_auc - 0.5) < 0.1

    # Naive stacking: meta-model trained on in-sample base predictions
    feats = X.drop(columns=["id"])
    Z = np.column_stack([clone(e).fit(feats, y).predict_proba(feats)[:, 1] for _, e in bases])
    naive_auc = roc_auc_score(y, LogisticRegression().fit(Z, y).predict_proba(Z)[:, 1])
    assert naive_auc > 0.95


def test_pure_noise_regression_near_zero_r2():
    rng = np.random.RandomState(2)
    n = 300
    X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n), "b": rng.randn(n)})
    y = rng.randn(n)
    stack = OOSStackingRegressor(
        estimators=[("knn", KNeighborsRegressor(n_neighbors=1)), ("lin", Ridge())],
        cv=5,
        random_state=0,
    ).fit(X, y)
    assert r2_score(y, stack.predict(X)) < 0.05


# ----------------------------------------------------------------------
# Prediction path
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n_classes", [2, 3])
def test_predict_on_training_rows_matches_oos(n_classes):
    X, y = _clf_data(n_classes=n_classes)
    stack = OOSStackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=20, random_state=0)),
            ("lr", LogisticRegression()),
        ],
        cv=4,
        random_state=0,
    ).fit(X, y)
    oos = stack.get_oos_predictions()
    np.testing.assert_array_equal(oos["ids"], X["id"].to_numpy())
    np.testing.assert_array_equal(stack.predict(X), oos["predictions"])
    np.testing.assert_allclose(stack.predict_proba(X), oos["probabilities"])
    assert stack.predict_proba(X).shape == (len(X), n_classes)
    np.testing.assert_array_equal(stack.classes_, np.arange(n_classes))
    # binary probabilities contribute one column per base estimator
    assert stack.transform(X).shape[1] == (1 if n_classes == 2 else n_classes) * 2
    assert stack.cv_results_["overall"]["accuracy"] > 0.7
    assert len(stack.cv_results_["folds"]) == 4
    # rows in shuffled order are routed by ID, not position
    perm = np.random.RandomState(0).permutation(len(X))
    np.testing.assert_array_equal(stack.predict(X.iloc[perm]), oos["predictions"][perm])


def test_unseen_ids_use_general_path():
    X, y = _clf_data()
    stack = OOSStackingClassifier(
        estimators=[("lr", LogisticRegression()), ("tree", DecisionTreeClassifier(max_depth=3))],
        cv=4,
        random_state=0,
    ).fit(X, y)
    X_new = X.copy()
    X_new["id"] = X_new["id"] + 10_000
    feats = X.drop(columns=["id"])
    Z = np.column_stack([m.predict_proba(feats)[:, 1] for m in stack.base_general_models_])
    expected = stack.final_estimator_.predict_proba(Z)
    np.testing.assert_allclose(stack.predict_proba(X_new), expected)
    np.testing.assert_allclose(stack.transform(X_new), Z)
    assert set(stack.named_estimators_) == {"lr", "tree"}


def test_string_labels_and_stack_method_predict():
    X, y = _clf_data(n_classes=3)
    labels = np.array(["a", "b", "c"])[y]
    stack = OOSStackingClassifier(
        estimators=[("tree", DecisionTreeClassifier(max_depth=3, random_state=0))],
        stack_method="predict",
        cv=3,
        random_state=0,
    ).fit(X, labels)
    assert set(stack.predict(X)) <= {"a", "b", "c"}
    assert stack.stack_methods_ == ["predict"]


def test_regressor_basic_and_passthrough():
    X, y = _regression_data(n=120)
    X = X.drop(columns=["rid"])
    stack = OOSStackingRegressor(
        estimators=[("lin", LinearRegression()), ("knn", KNeighborsRegressor(5))],
        cv=5,
        random_state=0,
        passthrough=True,
    ).fit(X, y)
    np.testing.assert_allclose(stack.predict(X), stack.get_oos_predictions()["predictions"])
    assert stack.transform(X).shape == (len(X), 3)
    assert stack.score(X, y) > 0.9
    assert "r2" in stack.cv_results_["overall"]


# ----------------------------------------------------------------------
# Folds: duplicate IDs, group_col, custom splitters
# ----------------------------------------------------------------------


def test_duplicate_ids_share_a_fold():
    rng = np.random.RandomState(0)
    ids = np.repeat(np.arange(40), 3)
    X = pd.DataFrame({"id": ids, "x": rng.randn(120)})
    y = X["x"].to_numpy() + rng.randn(120) * 0.1
    with pytest.warns(UserWarning, match="Duplicate IDs"):
        stack = OOSStackingRegressor(
            estimators=[("lin", LinearRegression())], cv=4, random_state=0
        ).fit(X, y)
    assert len(stack.id_to_fold_) == 40
    folds = stack.get_oos_predictions()["fold_indices"]
    assert (pd.Series(folds).groupby(ids).nunique() == 1).all()


def test_group_col_keeps_groups_together_and_is_not_a_feature():
    rng = np.random.RandomState(0)
    n = 120
    grp = np.repeat([f"g{i}" for i in range(30)], 4)
    X = pd.DataFrame({"id": np.arange(n), "x": rng.randn(n), "grp": grp})
    y = (X["x"] > 0).to_numpy().astype(int)
    stack = OOSStackingClassifier(
        estimators=[("lr", LogisticRegression())], cv=3, random_state=0, group_col="grp"
    ).fit(X, y)
    assert stack.n_features_in_ == 1
    folds = stack.get_oos_predictions()["fold_indices"]
    assert (pd.Series(folds).groupby(grp).nunique() == 1).all()
    np.testing.assert_array_equal(stack.predict(X), stack.get_oos_predictions()["predictions"])


def test_custom_splitter_must_partition():
    X, y = _regression_data()
    stack = OOSStackingRegressor(estimators=[("lin", LinearRegression())], cv=TimeSeriesSplit(3))
    with pytest.raises(ValueError, match="never held out"):
        stack.fit(X, y)


def test_split_duplicate_ids_strict():
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"id": np.repeat(np.arange(30), 2), "x": rng.randn(60)})
    y = rng.randn(60)
    stack = OOSStackingRegressor(
        estimators=[("lin", LinearRegression())], cv=KFold(3, shuffle=True, random_state=0)
    )
    with pytest.raises(ValueError, match="several folds"):
        stack.fit(X, y)


def test_nested_false_raises_under_strict_and_warns_otherwise():
    X, y = _regression_data()
    est = [("lin", LinearRegression())]
    with pytest.raises(ValueError, match="second-order leakage"):
        OOSStackingRegressor(estimators=est, cv=3, nested=False).fit(X, y)
    with pytest.warns(UserWarning, match="second-order leakage"):
        OOSStackingRegressor(estimators=est, cv=2, nested=False, strict=False).fit(X, y)


def test_parameter_validation():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="at least 3 folds"):
        OOSStackingRegressor(estimators=[("lin", LinearRegression())], cv=2).fit(X, y)
    with pytest.raises(ValueError, match="non-empty"):
        OOSStackingRegressor(estimators=[]).fit(X, y)
    with pytest.raises(ValueError, match="unique"):
        OOSStackingRegressor(estimators=[("a", LinearRegression()), ("a", Ridge())], cv=3).fit(X, y)
    with pytest.raises(ValueError, match="stack_method"):
        OOSStackingRegressor(estimators=[("a", LinearRegression())], stack_method="x").fit(X, y)
    with pytest.raises(ValueError, match="does not implement"):
        OOSStackingRegressor(
            estimators=[("a", LinearRegression())], stack_method="predict_proba", cv=3
        ).fit(X, y)


def test_prediction_id_type_mismatch_raises():
    X, y = _regression_data()
    stack = OOSStackingRegressor(estimators=[("lin", LinearRegression())], cv=3).fit(X, y)
    X_str = X.copy()
    X_str["id"] = X_str["id"].astype(str)
    with pytest.raises(ValueError, match="Prediction IDs"):
        stack.predict(X_str)


# ----------------------------------------------------------------------
# sklearn protocol and persistence
# ----------------------------------------------------------------------


def test_clone_and_get_params():
    stack = OOSStackingClassifier(
        estimators=[("lr", LogisticRegression(C=0.5))], cv=3, passthrough=True
    )
    params = stack.get_params()
    assert params["cv"] == 3 and params["passthrough"] is True
    cloned = clone(stack)
    assert cloned.estimators[0][1].C == 0.5
    assert cloned.estimators[0][1] is not stack.estimators[0][1]
    cloned.set_params(cv=4)
    assert cloned.cv == 4 and stack.cv == 3


def test_refit_clears_state():
    X, y = _clf_data()
    stack = OOSStackingClassifier(estimators=[("lr", LogisticRegression())], cv=4).fit(X, y)
    stack.set_params(cv=3).fit(X, y)
    assert len(stack.meta_models_) == 3


@pytest.mark.parametrize("fmt", ["joblib", "skops"])
@pytest.mark.parametrize("cls", ["clf", "reg"])
def test_save_load_roundtrip(tmp_path, cls, fmt):
    if fmt == "skops":
        pytest.importorskip("skops")
    if cls == "clf":
        X, y = _clf_data()
        stack = OOSStackingClassifier(estimators=[("lr", LogisticRegression())], cv=3)
    else:
        X, y = _regression_data()
        stack = OOSStackingRegressor(estimators=[("lin", LinearRegression())], cv=3)
    stack.fit(X, y)
    path = save_model(stack, tmp_path, format=fmt)
    assert path.name == "v1" and path.parent.name == type(stack).__name__
    loaded = load_model(tmp_path, name=type(stack).__name__, version="v1")
    assert type(loaded) is type(stack)
    np.testing.assert_array_equal(loaded.predict(X), stack.predict(X))
    if cls == "clf":
        np.testing.assert_allclose(loaded.predict_proba(X), stack.predict_proba(X))
    for key, value in stack.get_oos_predictions().items():
        np.testing.assert_array_equal(loaded.get_oos_predictions()[key], value)
    X_new = X.assign(id=X["id"] + 1000)
    np.testing.assert_array_equal(loaded.predict(X_new), stack.predict(X_new))


def test_save_unfitted_raises(tmp_path):
    with pytest.raises(ValueError, match="unfitted"):
        save_model(OOSStackingRegressor(estimators=[("lin", LinearRegression())]), tmp_path)
