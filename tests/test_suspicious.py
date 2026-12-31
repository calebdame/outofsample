"""Tests for ``suspicious_rows``: ranking likely label errors and outliers."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    TimeFolds,
    load_model,
    routing_report,
    save_model,
    suspicious_rows,
)

CLASSIFICATION_COLUMNS = ["id", "given_label", "suggested_label", "score", "p_value", "flagged"]
REGRESSION_COLUMNS = ["id", "given_label", "suggested_label", "score", "p_value"]


def _blobs(n=600, n_classes=3, seed=0, spread=0.6):
    """Well separated classes on a circle, with an integer ID column."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, n_classes, n)
    angle = 2 * np.pi * y / n_classes
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "a": 3 * np.cos(angle) + spread * rng.randn(n),
            "b": 3 * np.sin(angle) + spread * rng.randn(n),
        }
    )
    return X, y


def _flip(y, n_flip, n_classes, seed=1):
    """Give ``n_flip`` rows another label. Returns the labels and the rows."""
    rng = np.random.RandomState(seed)
    rows = rng.choice(len(y), n_flip, replace=False)
    noisy = y.copy()
    noisy[rows] = (y[rows] + rng.randint(1, n_classes, n_flip)) % n_classes
    return noisy, rows


def _dated(X):
    return X.assign(date=pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(len(X)), unit="D"))


@pytest.fixture(scope="module")
def flipped():
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    return model, X, y, noisy, rows


@pytest.fixture(scope="module")
def overlapping():
    """Classes that overlap, so that flags and rank can differ."""
    X, y = _blobs(n=900, spread=1.6)
    noisy, rows = _flip(y, 90, 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    return model, X, noisy, rows


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------


def test_flipped_labels_rank_first(flipped):
    model, X, y, noisy, rows = flipped
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # training rows: nothing to warn about
        result = suspicious_rows(model, X, noisy)

    assert list(result.columns) == CLASSIFICATION_COLUMNS
    # One line per row, indexed by row position, the most suspicious first
    assert sorted(result.index) == list(range(len(X)))
    assert result["score"].is_monotonic_decreasing
    np.testing.assert_array_equal(result["id"].to_numpy(), X["id"].to_numpy()[result.index])
    np.testing.assert_array_equal(result["given_label"].to_numpy(), noisy[result.index])
    assert result.attrs["n_unscored"] == 0

    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9
    flagged = result.index[result["flagged"]]
    assert np.isin(flagged, rows).mean() >= 0.9  # precision
    assert np.isin(rows, flagged).mean() >= 0.9  # recall
    # The suggested label of a flipped row is the label it had before
    assert (result.loc[rows, "suggested_label"].to_numpy() == y[rows]).mean() >= 0.9


@pytest.mark.parametrize("score", [None, "margin"])
def test_score_and_p_value_definitions(overlapping, score):
    model, X, noisy, _ = overlapping
    kwargs = {} if score is None else {"score": score}
    result = suspicious_rows(model, X, noisy, **kwargs).sort_index()
    proba = model.predict_proba(X)
    given = proba[np.arange(len(noisy)), noisy]
    others = proba.copy()
    others[np.arange(len(noisy)), noisy] = -np.inf
    expected = 1 - given if score is None else others.max(axis=1) - given
    np.testing.assert_allclose(result["score"].to_numpy(), expected)
    # p-value: share of the rows with the same given label that are at least as suspicious
    for label in np.unique(noisy):
        rows = result[result["given_label"] == label]
        values = rows["score"].to_numpy()
        at_least = (values[None, :] >= values[:, None]).sum(axis=1) / len(values)
        np.testing.assert_allclose(rows["p_value"].to_numpy(), at_least)
    with pytest.raises(ValueError, match="score"):
        suspicious_rows(model, X, noisy, score="entropy")


def test_flags_follow_confident_learning(overlapping, monkeypatch):
    """Per class, the estimated share of wrong labels is flagged from the top of the ranking.

    The probabilities are made up, with one class the model is rarely sure of,
    so that the confident class is often not the most probable one.
    """
    model, X, noisy, _ = overlapping
    rng = np.random.RandomState(0)
    strength = np.array([0.2, 6.0, 6.0])[noisy]
    proba = rng.dirichlet([1, 1, 1], len(noisy))
    proba[np.arange(len(noisy)), noisy] += strength * rng.rand(len(noisy))
    proba /= proba.sum(axis=1, keepdims=True)
    monkeypatch.setattr(model, "predict_proba", lambda X, ids=None: proba)
    result = suspicious_rows(model, X, noisy).sort_index()
    flagged = result["flagged"].to_numpy()
    thresholds = np.array([proba[noisy == k, k].mean() for k in range(3)])
    confident = np.where(proba >= thresholds, proba, -np.inf)
    has_confident = np.isfinite(confident).any(axis=1)
    guess = confident.argmax(axis=1)
    most_probable = proba.argmax(axis=1)

    expected = np.zeros(len(noisy), dtype=bool)
    for k in range(3):
        members = np.flatnonzero(noisy == k)
        share = (guess[members][has_confident[members]] != k).mean()
        n_wrong = int(np.rint(share * len(members)))
        expected[members[np.argsort(proba[members, k], kind="stable")[:n_wrong]]] = True
    expected &= most_probable != noisy
    np.testing.assert_array_equal(flagged, expected)
    # The suggested label is the confident class, else the most probable one
    np.testing.assert_array_equal(
        result["suggested_label"].to_numpy(), np.where(has_confident, guess, most_probable)
    )
    assert (guess != most_probable)[has_confident].sum() > 10  # the two differ on this data
    assert 20 < flagged.sum() < len(noisy) / 2


def test_p_value_is_valid_for_rows_that_are_not_corrupted(overlapping):
    """Rows with a correct label get a small p-value no more often than chance."""
    model, X, noisy, rows = overlapping
    result = suspicious_rows(model, X, noisy).sort_index()
    clean = np.setdiff1d(np.arange(len(noisy)), rows)
    for level in (0.01, 0.05, 0.2):
        assert (result.loc[clean, "p_value"] <= level).mean() <= level


def test_scores_come_from_the_models_that_held_the_rows_out():
    """A tree that memorises its training rows finds nothing in-sample.

    The labels are pure noise, so about half of the rows disagree with an
    honest prediction. A score from a model that saw the row would agree with
    every label.
    """
    rng = np.random.RandomState(0)
    n = 300
    X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n), "b": rng.randn(n)})
    y = rng.randint(0, 2, n)
    model = OOSClassifier(DecisionTreeClassifier(random_state=0), id_col="id", cv=5, random_state=0)
    model.fit(X, y)
    result = suspicious_rows(model, X, y)
    assert 0.35 < (result["suggested_label"] != result["given_label"]).mean() < 0.65
    assert (model.general_model_.predict(X.drop(columns="id")) == y).all()


def test_public_data_with_flipped_labels():
    """Digits with 5% of the labels flipped: most flagged rows are flipped ones."""
    digits = load_digits(as_frame=True)
    X = digits.data.assign(id=np.arange(len(digits.data))).iloc[:900]
    y = digits.target.to_numpy()[:900]
    noisy, rows = _flip(y, 45, 10)
    model = OOSClassifier(
        RandomForestClassifier(n_estimators=40, random_state=0), id_col="id", cv=4, random_state=0
    ).fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    flagged = result.index[result["flagged"]]
    assert np.isin(flagged, rows).mean() >= 0.7
    assert np.isin(rows, flagged).mean() >= 0.6
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.8


def test_string_labels_string_ids_and_a_loaded_model(tmp_path):
    X, y = _blobs(n=300)
    noisy, rows = _flip(y, 15, 3)
    names = np.array(["ant", "bee", "cat"], dtype=object)
    X = X.assign(id=[f"row-{i}" for i in range(len(X))])
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0)
    model.fit(X, names[noisy])
    result = suspicious_rows(model, X, names[noisy])
    assert result["id"].iloc[0].startswith("row-")
    assert (result.loc[rows, "suggested_label"].to_numpy() == names[y[rows]]).mean() >= 0.9

    save_model(model, tmp_path, name="m", version="v1")
    loaded = load_model(tmp_path, name="m", version="v1")
    pd.testing.assert_frame_equal(result, suspicious_rows(loaded, X, names[noisy]))


def test_ids_from_the_argument_and_from_the_index():
    X, y = _blobs(n=300)
    noisy, rows = _flip(y, 15, 3)
    features = X[["a", "b"]].to_numpy()
    ids = np.arange(1000, 1000 + len(X))
    model = OOSClassifier(LogisticRegression(), id_col=None, cv=5, random_state=0)
    model.fit(features, noisy, ids=ids)
    result = suspicious_rows(model, features, noisy, ids=ids)
    np.testing.assert_array_equal(result["id"].to_numpy(), ids[result.index])
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9

    frame = X[["a", "b"]].set_axis([f"k{i}" for i in range(len(X))])
    model = OOSClassifier(LogisticRegression(), id_col=None, cv=5, random_state=0).fit(frame, noisy)
    result = suspicious_rows(model, frame, noisy)
    np.testing.assert_array_equal(result["id"].to_numpy(), frame.index.to_numpy()[result.index])


def _wrappers():
    forest = RandomForestClassifier(n_estimators=20, random_state=0)
    return {
        "calibrated": OOSCalibratedClassifier(forest, id_col="id", cv=4, random_state=0),
        "stacking": OOSStackingClassifier(
            estimators=[("lr", LogisticRegression())], id_col="id", cv=4, random_state=0
        ),
        "pipeline": OOSPipeline(
            steps=[("scale", StandardScaler()), ("clf", LogisticRegression())],
            id_col="id",
            cv=4,
            random_state=0,
        ),
    }


@pytest.mark.parametrize("name", ["calibrated", "stacking", "pipeline"])
def test_other_classifier_wrappers(name):
    X, y = _blobs(n=300)
    noisy, rows = _flip(y, 15, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _wrappers()[name].fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    assert list(result.columns) == CLASSIFICATION_COLUMNS
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.8


def test_rows_scored_by_the_general_model_warn(flipped):
    """Rows with unknown IDs are only out-of-sample when they are new rows."""
    model, X, _, noisy, _ = flipped
    renamed = X.assign(id=X["id"] + 10_000)
    with pytest.warns(UserWarning, match="general model"):
        result = suspicious_rows(model, renamed, noisy)
    assert len(result) == len(X)


def test_rows_without_a_score_come_last(flipped, monkeypatch):
    """Rows that no held-out model can score (NaN) take no part in anything."""
    model, X, _, noisy, _ = flipped
    rest = np.arange(25, len(X))
    alone = suspicious_rows(model, X.iloc[rest], noisy[rest])
    proba = model.predict_proba(X)
    proba[:25] = np.nan
    monkeypatch.setattr(model, "predict_proba", lambda X, ids=None: proba)
    with pytest.warns(UserWarning, match="25 of 600 rows have no out-of-sample score"):
        result = suspicious_rows(model, X, noisy)
    tail = result.iloc[-25:]
    assert sorted(tail.index) == list(range(25))
    assert tail["score"].isna().all() and tail["p_value"].isna().all()
    assert not tail["flagged"].any()
    assert result.attrs["n_unscored"] == 25
    # The other rows are ranked as if the unscored rows were not there
    np.testing.assert_allclose(result["score"].iloc[:-25], alone["score"])
    np.testing.assert_allclose(result["p_value"].iloc[:-25], alone["p_value"])
    np.testing.assert_array_equal(result["flagged"].iloc[:-25], alone["flagged"])


def test_time_folds_leave_the_first_block_unscored():
    """The first block has no earlier model: no score, and never an in-sample one."""
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    X = _dated(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=TimeFolds("date", 4)).fit(
            X, noisy
        )
        n_unscored = routing_report(model, X)["n_unscored"]
    assert n_unscored > 0
    with pytest.warns(UserWarning, match=f"{n_unscored} of {len(X)} rows have no out-of-sample"):
        result = suspicious_rows(model, X, noisy)
    assert result.attrs["n_unscored"] == n_unscored
    tail = result.iloc[-n_unscored:]
    assert sorted(tail.index) == list(range(n_unscored))  # the earliest rows
    assert tail["score"].isna().all() and not tail["flagged"].any()
    scored_flips = rows[rows >= n_unscored]
    assert np.isin(result.index[: len(scored_flips)], scored_flips).mean() >= 0.8


def test_class_without_rows_in_y(flipped):
    """A class of the model that is missing from y gets no threshold."""
    model, X, _, noisy, _ = flipped
    keep = noisy != 2
    result = suspicious_rows(model, X[keep], noisy[keep])
    assert len(result) == keep.sum()
    assert result["score"].notna().all()


# ----------------------------------------------------------------------
# Regression
# ----------------------------------------------------------------------


def _line(n=500, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n), "b": rng.randn(n)})
    y = 2 * X["a"].to_numpy() - X["b"].to_numpy() + 0.2 * rng.randn(n)
    return X, y


def test_corrupted_targets_rank_first():
    X, y = _line()
    rows = np.arange(0, 500, 25)
    noisy = y.copy()
    noisy[rows] += 5
    models = [
        OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0),
        OOSConformalRegressor(LinearRegression(), id_col="id", cv=5, random_state=0),
        OOSPipeline(
            steps=[("scale", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            cv=5,
            random_state=0,
        ),
    ]
    for model in models:
        result = suspicious_rows(model.fit(X, noisy), X, noisy)
        assert set(result.index[: len(rows)]) == set(rows)
    assert list(result.columns) == REGRESSION_COLUMNS
    assert result["score"].is_monotonic_decreasing
    # The suggested value is the out-of-sample prediction, close to the clean target
    assert np.abs(result.loc[rows, "suggested_label"].to_numpy() - y[rows]).max() < 1
    np.testing.assert_allclose(result.loc[rows, "given_label"].to_numpy(), noisy[rows])
    # p-value: share of rows at least as suspicious
    assert result["p_value"].iloc[0] == pytest.approx(1 / len(X))
    assert result["p_value"].iloc[-1] == pytest.approx(1.0)


def test_scaled_score_is_the_residual_over_the_floored_difficulty():
    X, y = _line()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    residual = np.abs(y - model.predict(X))
    plain = suspicious_rows(model, X, y, scale=False).sort_index()
    np.testing.assert_allclose(plain["score"].to_numpy(), residual)

    result = suspicious_rows(model, X, y).sort_index()
    learner = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, residual)
    difficulty = learner.predict(X)
    floor = np.median(difficulty[difficulty > 0])
    expected = residual / np.where(difficulty > 0, np.maximum(difficulty, floor), floor)
    np.testing.assert_allclose(result["score"].to_numpy(), expected)
    assert (difficulty < floor).any()  # the floor matters on this data


def test_scaling_helps_when_the_noise_level_depends_on_the_features():
    """Errors in a quiet region stand out only against the local noise level."""
    rng = np.random.RandomState(0)
    n = 1500
    X = pd.DataFrame({"id": np.arange(n), "a": rng.uniform(-1, 1, n), "b": rng.uniform(0, 1, n)})
    # A third of the rows is noisy; the typical row is a quiet one
    noise_level = np.where(X["b"] > 0.67, 3.0, 0.1)
    y = 2 * X["a"].to_numpy() + noise_level * rng.randn(n)
    rows = rng.choice(np.flatnonzero(X["b"].to_numpy() < 0.6), 30, replace=False)
    noisy = y.copy()
    noisy[rows] += 1.5 * rng.choice([-1, 1], 30)
    model = OOSRegressor(
        RandomForestRegressor(n_estimators=25, min_samples_leaf=20, random_state=0),
        id_col="id",
        cv=4,
        random_state=0,
    ).fit(X, noisy)
    scaled = suspicious_rows(model, X, noisy)
    plain = suspicious_rows(model, X, noisy, scale=False)
    assert np.isin(scaled.index[:30], rows).mean() >= 0.7
    assert np.isin(plain.index[:30], rows).mean() <= 0.2


@pytest.mark.parametrize("scale", [True, False])
def test_regression_rows_without_a_score(monkeypatch, scale):
    X, y = _line(n=300)
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    prediction = model.predict(X)
    prediction[:40] = np.nan
    monkeypatch.setattr(model, "predict", lambda X, ids=None: prediction[: len(X)])
    with pytest.warns(UserWarning, match="no out-of-sample score"):
        result = suspicious_rows(model, X, y, scale=scale)
    assert sorted(result.index[-40:]) == list(range(40))
    assert result["score"].iloc[-40:].isna().all()
    assert result["score"].iloc[:-40].notna().all()
    assert result["p_value"].iloc[0] == pytest.approx(1 / (len(X) - 40))
    assert result.attrs["n_unscored"] == 40


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_model_must_be_a_fitted_wrapper():
    X, y = _blobs(n=100)
    with pytest.raises(NotFittedError):
        suspicious_rows(OOSClassifier(LogisticRegression()), X, y)
    with pytest.raises(NotFittedError):
        suspicious_rows(OOSPipeline(steps=[("clf", LogisticRegression())]), X, y)
    plain = LogisticRegression().fit(X[["a", "b"]], y)
    with pytest.raises(TypeError, match="outofsample wrapper"):
        suspicious_rows(plain, X[["a", "b"]], y)


def test_labels_must_fit_the_rows_and_the_model(flipped):
    model, X, _, noisy, _ = flipped
    with pytest.raises(ValueError, match="same length"):
        suspicious_rows(model, X, noisy[:-1])
    other = noisy.copy()
    other[0] = 7
    with pytest.raises(ValueError, match="not among the classes"):
        suspicious_rows(model, X, other)
    with pytest.raises(ValueError, match="missing"):
        suspicious_rows(model, X, np.where(np.arange(len(noisy)) == 3, np.nan, noisy))


def test_models_that_cannot_be_judged():
    X, y = _blobs(n=200, n_classes=2)
    svm = OOSClassifier(LinearSVC(), id_col="id", cv=4, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="predict_proba"):
        suspicious_rows(svm, X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pu = OOSPUClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0), id_col="id", cv=4
        ).fit(X, y)
    with pytest.raises(ValueError, match="unlabeled"):
        suspicious_rows(pu, X, y)
    both = np.c_[X["a"], X["b"]]
    two = OOSRegressor(LinearRegression(), id_col="id", cv=4, random_state=0).fit(X, both)
    with pytest.raises(ValueError, match="single-output"):
        suspicious_rows(two, X, both)
