"""A failed save or refresh leaves the previous state intact."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from outofsample import OOSCalibratedClassifier, OOSClassifier, load_model, save_model


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(120, 3), columns=list("abc"))
    X["id"] = np.arange(120)
    return X, (X["a"] + rng.randn(120) > 0).astype(int).to_numpy()


class Unpicklable(LogisticRegression):
    def __reduce__(self):
        raise RuntimeError("cannot be saved")


@pytest.mark.parametrize("wrapper", [OOSClassifier, OOSCalibratedClassifier])
def test_failed_save_keeps_the_previous_artifact(data, tmp_path, wrapper):
    X, y = data
    good = wrapper(LogisticRegression(), random_state=0).fit(X, y)
    path = save_model(good, tmp_path, name="m")
    bad = wrapper(Unpicklable(), random_state=0).fit(X, y)
    with pytest.raises(RuntimeError, match="cannot be saved"):
        save_model(bad, tmp_path, name="m")
    np.testing.assert_array_equal(load_model(tmp_path).predict_proba(X), good.predict_proba(X))
    assert [p.name for p in path.parent.iterdir()] == ["v1"]


def test_failed_move_keeps_the_previous_artifact(data, tmp_path, monkeypatch):
    """The old artifact is moved away first, and comes back if the new one cannot take its place."""
    X, y = data
    good = OOSClassifier(LogisticRegression(), random_state=0).fit(X, y)
    path = save_model(good, tmp_path, name="m")
    rename = Path.rename

    def fail_for_the_new_one(self, target):
        if self.name == "new":
            raise OSError("disk full")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_for_the_new_one)
    with pytest.raises(OSError, match="disk full"):
        save_model(
            OOSClassifier(LogisticRegression(), random_state=1).fit(X, y), tmp_path, name="m"
        )
    np.testing.assert_array_equal(load_model(tmp_path).predict_proba(X), good.predict_proba(X))
    assert [p.name for p in path.parent.iterdir()] == ["v1"]


def test_failed_first_save_leaves_nothing(data, tmp_path):
    X, y = data
    bad = OOSClassifier(Unpicklable()).fit(X, y)
    with pytest.raises(RuntimeError):
        save_model(bad, tmp_path, name="m")
    assert list((tmp_path / "m").iterdir()) == []


def test_saving_again_keeps_foreign_files_only(data, tmp_path):
    X, y = data
    path = save_model(OOSClassifier(LogisticRegression(), cv=5).fit(X, y), tmp_path)
    (path / "NOTES.md").write_text("mine")
    (path / "reports").mkdir()
    (path / "reports" / "a.txt").write_text("mine too")
    save_model(OOSClassifier(LogisticRegression(), cv=3).fit(X, y), tmp_path)
    assert (path / "NOTES.md").read_text() == "mine"
    assert (path / "reports" / "a.txt").read_text() == "mine too"
    assert len(list(path.glob("fold_*"))) == 3
    assert len(load_model(tmp_path).models_) == 3


@pytest.mark.parametrize("fmt", ["joblib", "skops"])
@pytest.mark.parametrize("random_state", [np.int64(3), np.random.RandomState(3)], ids=type)
def test_random_state_types(data, tmp_path, random_state, fmt):
    if fmt == "skops":
        pytest.importorskip("skops")
    X, y = data
    model = OOSClassifier(LogisticRegression(), random_state=random_state).fit(X, y)
    save_model(model, tmp_path, format=fmt)
    loaded = load_model(tmp_path)
    if isinstance(random_state, np.integer):
        assert loaded.random_state == 3
    else:
        assert loaded.random_state.randint(10**6) == random_state.randint(10**6)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


class FailsOnLargeData(ClassifierMixin, BaseEstimator):
    """Fails when it is trained on more than ``limit`` rows."""

    def __init__(self, limit=120):
        self.limit = limit

    def fit(self, X, y):
        if len(X) > self.limit:
            raise RuntimeError("too many rows")
        self.classes_ = np.unique(y)
        self.model_ = LogisticRegression().fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


@pytest.mark.parametrize("strategy", ["append", "assign"])
@pytest.mark.parametrize("group_col", [None, "g"])
def test_failed_refresh_keeps_the_model(data, strategy, group_col):
    X, y = data
    X["g"] = X["id"] // 2
    if group_col is None:
        X = X.drop(columns="g")
    model = OOSClassifier(FailsOnLargeData(), random_state=0, group_col=group_col).fit(X, y)
    before = copy.deepcopy(vars(model))
    expected = model.predict_proba(X)
    more = pd.concat([X, X.assign(id=X["id"] + 1000)], ignore_index=True)
    if group_col:
        more["g"] = more["id"] // 2
    with pytest.raises(RuntimeError, match="too many rows"):
        model.refresh(more, np.r_[y, y], strategy=strategy)
    assert len(model.models_) == 5
    assert model.id_to_fold_ == before["id_to_fold_"]
    assert model.group_to_fold_ == before["group_to_fold_"]
    assert model._train_digests_ == before["_train_digests_"]
    assert not hasattr(model, "refresh_info_")
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    # The kept state still supports a refresh that succeeds
    model.estimator.set_params(limit=1000)
    model.refresh(more, np.r_[y, y], strategy=strategy)
    model.predict(more)
    assert model.last_routing_["n_general"] == 0
