"""New rows of a known group go to the models that held the group out."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from test_noise_matrix import WRAPPERS, noise_data

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSPipeline,
    OOSTransformer,
    load_model,
    routing_report,
    save_model,
)

MODELS = {
    **WRAPPERS,
    "calibrated_sub_folds": (
        lambda **k: OOSCalibratedClassifier(
            DecisionTreeClassifier(max_depth=3, random_state=0), calibration_cv=2, **k
        ),
        lambda m, X: m.predict_proba(X)[:, 1],
    ),
    "calibrated_hybrid": (
        lambda **k: OOSCalibratedClassifier(
            DecisionTreeClassifier(max_depth=3, random_state=0), calibration_cv="hybrid", **k
        ),
        lambda m, X: m.predict_proba(X)[:, 1],
    ),
    "conformal_sub_folds": (
        lambda **k: OOSConformalRegressor(LinearRegression(), conformal_cv=2, alpha=0.3, **k),
        lambda m, X: np.c_[m.predict_interval(X), m.predict_interval(X, alpha=0.4)],
    ),
    "conformal_normalized": (
        lambda **k: OOSConformalRegressor(LinearRegression(), normalize=True, **k),
        lambda m, X: m.predict_interval(X),
    ),
    "pipeline_calibrated": (
        lambda **k: OOSPipeline(
            [
                ("s", StandardScaler()),
                ("t", OOSCalibratedClassifier(LogisticRegression(), calibration_cv=2)),
            ],
            **k,
        ),
        lambda m, X: m.predict_proba(X)[:, 1],
    ),
}


def _fit(name, X, y, **kwargs):
    make, score = MODELS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return make(id_col="id", cv=5, random_state=0, group_col="grp", **kwargs).fit(X, y), score


@pytest.mark.parametrize("name", MODELS)
def test_new_ids_score_like_the_training_rows_of_their_group(name, tmp_path):
    X, y = noise_data("int", grouped=True)
    model, score = _fit(name, X, y)
    new = X.assign(id=X["id"] + 10_000)
    expected = score(model, X)
    np.testing.assert_allclose(score(model, new), expected)
    assert model.last_routing_["n_general"] == 0
    assert routing_report(model, new)["n_general"] == 0
    save_model(model, tmp_path)
    np.testing.assert_allclose(score(load_model(tmp_path), new), expected)


@pytest.mark.parametrize("name", ["classifier", "calibrated", "stacking_classifier", "pu_bagging"])
def test_new_groups_and_missing_groups_use_the_general_model(name):
    X, y = noise_data("int", grouped=True)
    model, score = _fit(name, X, y)
    new = X.assign(id=X["id"] + 10_000, grp="unknown")
    score(model, new)
    assert model.last_routing_["n_general"] == len(X)
    new["grp"] = np.where(np.arange(len(X)) < 100, X["grp"], None)
    score(model, new)
    assert model.last_routing_["n_seen"] == 100


@pytest.mark.parametrize("name", MODELS)
def test_group_type_mismatch(name):
    X, y = noise_data("int", grouped=True)
    model, score = _fit(name, X, y)
    with pytest.raises(ValueError, match="Prediction groups are numeric"):
        score(model, X.assign(id=X["id"] + 10_000, grp=np.arange(len(X))))


def test_known_id_keeps_its_fold_in_another_group():
    X, y = noise_data("int", grouped=True)
    model = OOSClassifier(DecisionTreeClassifier(random_state=0), group_col="grp").fit(X, y)
    moved = X.assign(grp=X["grp"].to_numpy()[::-1])
    np.testing.assert_array_equal(model.predict(moved), model.predict(X))


def test_transformer():
    X, _y = noise_data("int", grouped=True)
    model = OOSTransformer(StandardScaler(), group_col="grp", random_state=0)
    out = model.fit_transform(X)
    np.testing.assert_allclose(model.transform(X.assign(id=X["id"] + 10_000)), out)


def test_time_buckets_as_groups():
    X, y = noise_data("int", grouped=True)
    X["grp"] = pd.date_range("2024", periods=60).repeat(4)
    model = OOSClassifier(DecisionTreeClassifier(), group_col="grp", random_state=0).fit(X, y)
    model.predict(X.assign(id=X["id"] + 10_000, grp=[d.date() for d in X["grp"]]))
    assert model.last_routing_["n_general"] == 0


class TestMissingGroupColumn:
    @pytest.mark.parametrize("name", MODELS)
    def test_new_rows(self, name):
        X, y = noise_data("int", grouped=True)
        model, score = _fit(name, X, y)
        new = X.assign(id=X["id"] + 10_000).drop(columns="grp")
        with pytest.raises(ValueError, match=r"no column 'grp' .group_col., but 240 rows are new"):
            score(model, new)
        with pytest.raises(ValueError, match="no column 'grp'"):
            routing_report(model, new)
        relaxed, score = _fit(name, X, y, strict=False)
        with pytest.warns(UserWarning, match="no column 'grp'"):
            score(relaxed, new)
        assert relaxed.last_routing_["n_general"] == 240

    @pytest.mark.parametrize("name", MODELS)
    def test_known_ids_do_not_need_it(self, name):
        X, y = noise_data("int", grouped=True)
        model, score = _fit(name, X, y)
        np.testing.assert_allclose(score(model, X.drop(columns="grp")), score(model, X))

    def test_without_ids(self):
        X, y = noise_data("int", grouped=True)
        X = X.drop(columns="id")
        tree = DecisionTreeClassifier(random_state=0)
        model = OOSClassifier(tree, id_col=None, group_col="grp", random_state=0).fit(X, y)
        assert model.score(X, y) < 0.7
        with pytest.raises(ValueError, match="no column 'grp'"):
            model.predict(X.drop(columns="grp"))


@pytest.mark.parametrize("name", MODELS)
def test_ids_that_repeat_across_groups(name):
    """An ID in two groups links them; fit used to be impossible."""
    X, y = noise_data("int", grouped=True)
    # The last row of every second group has the ID of the next group's first row
    ids = X["id"].to_numpy().copy()
    ids[3::8] = ids[4::8]
    X["id"] = ids
    y = np.repeat(y[::8], 8)
    model, score = _fit(name, X, y)
    score(model, X)
    assert model.last_routing_["n_general"] == 0
    if name == "classifier":
        for rows in model.oos_index_:
            others = np.setdiff1d(np.arange(240), rows)
            assert not set(X["grp"].iloc[rows]) & set(X["grp"].iloc[others])
            assert not set(ids[rows]) & set(ids[others])
        assert model.score(X, y) < 0.75
