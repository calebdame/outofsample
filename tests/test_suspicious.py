"""Tests for ``suspicious_rows``: ranking likely label errors and outliers."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_digits
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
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

CLASSIFICATION_COLUMNS = [
    "id",
    "given_label",
    "suggested_label",
    "score",
    "p_value",
    "flagged",
]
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


@pytest.fixture
def flipped():
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    return model, X, y, noisy, rows


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------


def test_flipped_labels_rank_first(flipped):
    model, X, y, noisy, rows = flipped
    result = suspicious_rows(model, X, noisy)

    top = result.index[: len(rows)]
    assert np.isin(top, rows).mean() >= 0.9
    # The flag rule is careful: nearly every flagged row is a flipped one, but
    # flipped rows the model is not confident about stay unflagged
    flagged = result.index[result["flagged"]]
    assert np.isin(flagged, rows).mean() >= 0.9  # precision
    assert np.isin(rows, flagged).mean() >= 0.75  # recall
    # The suggested label of a flipped row is the label it had before
    suggested = result.loc[rows, "suggested_label"].to_numpy()
    assert (suggested == y[rows]).mean() >= 0.9


def test_result_layout(flipped):
    model, X, _, noisy, _ = flipped
    result = suspicious_rows(model, X, noisy)

    assert list(result.columns) == CLASSIFICATION_COLUMNS
    assert len(result) == len(X)
    # The index is the row position in X; the most suspicious row comes first
    assert sorted(result.index) == list(range(len(X)))
    assert result["score"].is_monotonic_decreasing
    np.testing.assert_array_equal(result["id"].to_numpy(), X["id"].to_numpy()[result.index])
    np.testing.assert_array_equal(result["given_label"].to_numpy(), noisy[result.index])
    assert result["flagged"].dtype == bool
    assert result["p_value"].between(0, 1).all()
    assert (result["p_value"] > 0).all()


def test_flagged_rows_disagree_with_their_label(flipped):
    model, X, _, noisy, _ = flipped
    result = suspicious_rows(model, X, noisy)
    flagged = result[result["flagged"]]
    assert (flagged["suggested_label"] != flagged["given_label"]).all()
    # A flag needs a confident other class, so it does not follow the rank
    # exactly, but flagged rows sit at the top of the table
    position = np.flatnonzero(result["flagged"].to_numpy())
    assert np.median(position) < len(flagged)


def test_flags_are_the_top_of_each_class():
    """Within a class, a flagged row is less probable than every row left unflagged
    whose given label is not the most probable class."""
    X, y = _blobs(n=900, spread=1.6)
    noisy, _ = _flip(y, 90, 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    result = suspicious_rows(model, X, noisy).sort_index()
    proba = model.predict_proba(X)
    disagrees = proba.argmax(axis=1) != noisy
    assert result["flagged"].sum() > 20
    for label in range(3):
        of_class = (noisy == label) & disagrees
        flagged = result["flagged"].to_numpy() & of_class
        rest = of_class & ~flagged
        if flagged.any() and rest.any():
            assert result["score"][flagged].min() >= result["score"][rest].max()
    assert not result["flagged"][~disagrees].any()


def test_scores_come_from_the_models_that_held_the_rows_out():
    """A tree that memorises its training rows finds nothing in-sample.

    The labels are pure noise, so about half of the rows disagree with an
    honest prediction. A score from a model that saw the row would agree with
    every label.
    """
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n), "b": rng.randn(n)})
    y = rng.randint(0, 2, n)
    model = OOSClassifier(DecisionTreeClassifier(random_state=0), id_col="id", cv=5, random_state=0)
    model.fit(X, y)

    result = suspicious_rows(model, X, y)
    disagree = (result["suggested_label"] != result["given_label"]).mean()
    assert 0.35 < disagree < 0.65
    in_sample = model.general_model_.predict(X.drop(columns="id"))
    assert (in_sample == y).all()


def test_p_value_is_the_rank_within_the_given_class(flipped):
    model, X, _, noisy, _ = flipped
    result = suspicious_rows(model, X, noisy).sort_index()
    for label in np.unique(noisy):
        rows = result[result["given_label"] == label]
        score = rows["score"].to_numpy()
        expected = (score[None, :] >= score[:, None]).sum(axis=1) / len(score)
        np.testing.assert_allclose(rows["p_value"].to_numpy(), expected)


def test_p_value_is_valid_for_rows_that_are_not_corrupted():
    """Rows with a correct label get a small p-value no more often than chance."""
    X, y = _blobs(n=2000, spread=1.5)
    noisy, rows = _flip(y, 200, 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    result = suspicious_rows(model, X, noisy).sort_index()
    clean = np.setdiff1d(np.arange(len(y)), rows)
    for level in (0.01, 0.05, 0.2):
        assert (result.loc[clean, "p_value"] <= level).mean() <= level


def test_public_data_with_flipped_labels():
    """Digits with 5% of the labels flipped: most flagged rows are flipped ones."""
    digits = load_digits(as_frame=True)
    X = digits.data.assign(id=np.arange(len(digits.data)))
    y = digits.target.to_numpy()
    noisy, rows = _flip(y, int(0.05 * len(y)), 10)
    model = OOSClassifier(
        RandomForestClassifier(n_estimators=100, random_state=0), id_col="id", cv=5, random_state=0
    ).fit(X, noisy)

    result = suspicious_rows(model, X, noisy)
    flagged = result.index[result["flagged"]]
    precision = np.isin(flagged, rows).mean()
    recall = np.isin(rows, flagged).mean()
    assert precision >= 0.85
    assert recall >= 0.6
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9


def test_default_score_is_self_confidence(flipped):
    model, X, _, noisy, _ = flipped
    pd.testing.assert_frame_equal(
        suspicious_rows(model, X, noisy), suspicious_rows(model, X, noisy, score="self_confidence")
    )


@pytest.mark.parametrize("score", ["margin", "self_confidence"])
def test_score_options(flipped, score):
    model, X, _, noisy, rows = flipped
    result = suspicious_rows(model, X, noisy, score=score)
    proba = model.predict_proba(X)
    given = proba[np.arange(len(noisy)), noisy]
    if score == "self_confidence":
        expected = 1 - given
    else:
        others = proba.copy()
        others[np.arange(len(noisy)), noisy] = -np.inf
        expected = others.max(axis=1) - given
    np.testing.assert_allclose(result.sort_index()["score"].to_numpy(), expected)
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9


def test_unknown_score_option(flipped):
    model, X, _, noisy, _ = flipped
    with pytest.raises(ValueError, match="score"):
        suspicious_rows(model, X, noisy, score="entropy")


def test_string_labels_and_string_ids():
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    names = np.array(["ant", "bee", "cat"], dtype=object)
    X = X.assign(id=[f"row-{i}" for i in range(len(X))])
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0)
    model.fit(X, names[noisy])

    result = suspicious_rows(model, X, names[noisy])
    assert result["id"].iloc[0].startswith("row-")
    assert set(result["given_label"]) <= set(names)
    assert set(result["suggested_label"]) <= set(names)
    assert (result.loc[rows, "suggested_label"].to_numpy() == names[y[rows]]).mean() >= 0.9


def test_explicit_ids_and_arrays():
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    features = X[["a", "b"]].to_numpy()
    ids = np.arange(1000, 1000 + len(X))
    model = OOSClassifier(LogisticRegression(), id_col=None, cv=5, random_state=0)
    model.fit(features, noisy, ids=ids)

    result = suspicious_rows(model, features, noisy, ids=ids)
    np.testing.assert_array_equal(result["id"].to_numpy(), ids[result.index])
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9


def test_index_as_id():
    X, y = _blobs()
    noisy, _ = _flip(y, 30, 3)
    frame = X[["a", "b"]].set_axis([f"k{i}" for i in range(len(X))])
    model = OOSClassifier(LogisticRegression(), id_col=None, cv=5, random_state=0).fit(frame, noisy)
    result = suspicious_rows(model, frame, noisy)
    np.testing.assert_array_equal(result["id"].to_numpy(), frame.index.to_numpy()[result.index])


def test_subset_of_the_training_rows(flipped):
    """Scores of a subset equal the scores of those rows in the full table."""
    model, X, _, noisy, _ = flipped
    full = suspicious_rows(model, X, noisy).sort_index()
    part = np.arange(0, len(X), 2)
    sub = suspicious_rows(model, X.iloc[part], noisy[part]).sort_index()
    np.testing.assert_allclose(sub["score"].to_numpy(), full["score"].to_numpy()[part])


def test_groups_stay_together():
    X, y = _blobs(n=600)
    noisy, rows = _flip(y, 30, 3)
    X = X.assign(group=np.arange(len(X)) // 3)
    model = OOSClassifier(
        LogisticRegression(), id_col="id", group_col="group", cv=5, random_state=0
    ).fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.9


def _wrappers():
    forest = RandomForestClassifier(n_estimators=30, random_state=0)
    return {
        "calibrated": OOSCalibratedClassifier(forest, id_col="id", cv=4, random_state=0),
        "conformal": OOSConformalClassifier(forest, id_col="id", cv=4, random_state=0),
        "stacking": OOSStackingClassifier(
            estimators=[("rf", forest), ("lr", LogisticRegression())],
            id_col="id",
            cv=4,
            random_state=0,
        ),
        "pipeline": OOSPipeline(
            steps=[("scale", StandardScaler()), ("clf", LogisticRegression())],
            id_col="id",
            cv=4,
            random_state=0,
        ),
    }


@pytest.mark.parametrize("name", ["calibrated", "conformal", "stacking", "pipeline"])
def test_every_classifier_wrapper(name):
    X, y = _blobs()
    noisy, rows = _flip(y, 30, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _wrappers()[name].fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    assert list(result.columns) == CLASSIFICATION_COLUMNS
    assert np.isin(result.index[: len(rows)], rows).mean() >= 0.8


def test_loaded_model_gives_the_same_table(flipped, tmp_path):
    model, X, _, noisy, _ = flipped
    save_model(model, tmp_path, name="m", version="v1")
    loaded = load_model(tmp_path, name="m", version="v1")
    pd.testing.assert_frame_equal(
        suspicious_rows(model, X, noisy), suspicious_rows(loaded, X, noisy)
    )


def test_rows_scored_by_the_general_model_warn(flipped):
    """Rows with unknown IDs are only out-of-sample when they are new rows."""
    model, X, _, noisy, _ = flipped
    renamed = X.assign(id=X["id"] + 10_000)
    with pytest.warns(UserWarning, match="general model"):
        result = suspicious_rows(model, renamed, noisy)
    assert len(result) == len(X)


def test_no_warning_for_training_rows(flipped):
    model, X, _, noisy, _ = flipped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        suspicious_rows(model, X, noisy)


def test_rows_without_a_score_come_last(flipped, monkeypatch):
    """Rows that no held-out model can score (NaN) are listed last, unflagged."""
    model, X, _, noisy, _ = flipped
    proba = model.predict_proba(X)
    proba[:25] = np.nan
    monkeypatch.setattr(model, "predict_proba", lambda X, ids=None: proba)
    with pytest.warns(UserWarning, match="no out-of-sample score"):
        result = suspicious_rows(model, X, noisy)
    tail = result.iloc[-25:]
    assert sorted(tail.index) == list(range(25))
    assert tail["score"].isna().all() and tail["p_value"].isna().all()
    assert not tail["flagged"].any()
    assert result["score"].iloc[:-25].notna().all()
    assert result.attrs["n_unscored"] == 25
    # The other rows are ranked as if the unscored rows were not there
    monkeypatch.undo()
    rest = np.arange(25, len(X))
    alone = suspicious_rows(model, X.iloc[rest], noisy[rest])
    np.testing.assert_allclose(result["score"].iloc[:-25], alone["score"])
    np.testing.assert_allclose(result["p_value"].iloc[:-25], alone["p_value"])
    np.testing.assert_array_equal(result["flagged"].iloc[:-25], alone["flagged"])


def _dated(X):
    return X.assign(date=pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(len(X)), unit="D"))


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
    top = result.index[: len(scored_flips)]
    assert np.isin(top, scored_flips).mean() >= 0.8


def test_time_folds_regression():
    X, y = _line()
    rows = np.arange(210, 500, 25)
    noisy = y.copy()
    noisy[rows] += 5
    X = _dated(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OOSRegressor(LinearRegression(), id_col="id", cv=TimeFolds("date", 4)).fit(X, noisy)
        n_unscored = routing_report(model, X)["n_unscored"]
        results = [suspicious_rows(model, X, noisy, scale=scale) for scale in (True, False)]
    for result in results:
        assert result.attrs["n_unscored"] == n_unscored > 0
        assert result["score"].iloc[-n_unscored:].isna().all()
        assert set(result.index[: len(rows)]) == set(rows)


def test_class_without_rows_in_y(flipped):
    """A class of the model that is missing from y can still be suggested."""
    model, X, _, noisy, _ = flipped
    keep = noisy != 2
    result = suspicious_rows(model, X[keep], noisy[keep])
    assert len(result) == keep.sum()
    assert result["score"].notna().all()


def test_binary_labels():
    X, y = _blobs(n_classes=2)
    noisy, rows = _flip(y, 30, 2)
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    flagged = result.index[result["flagged"]]
    assert np.isin(flagged, rows).mean() >= 0.9
    assert np.isin(rows, flagged).mean() >= 0.75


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
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, noisy)

    result = suspicious_rows(model, X, noisy)
    assert list(result.columns) == REGRESSION_COLUMNS
    assert len(result) == len(X)
    assert set(result.index[: len(rows)]) == set(rows)
    assert result["score"].is_monotonic_decreasing
    # The suggested value is the out-of-sample prediction, close to the clean target
    suggested = result.loc[rows, "suggested_label"].to_numpy()
    assert np.abs(suggested - y[rows]).max() < 1
    np.testing.assert_allclose(result.loc[rows, "given_label"].to_numpy(), noisy[rows])
    # p-value: share of rows at least as suspicious
    assert result["p_value"].iloc[0] == pytest.approx(1 / len(X))
    assert result["p_value"].iloc[-1] == pytest.approx(1.0)


def test_scale_false_ranks_by_the_absolute_residual():
    X, y = _line()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    result = suspicious_rows(model, X, y, scale=False).sort_index()
    np.testing.assert_allclose(result["score"].to_numpy(), np.abs(y - model.predict(X)))


def test_scaled_score_is_the_residual_over_the_floored_difficulty():
    X, y = _line()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    result = suspicious_rows(model, X, y).sort_index()
    residual = np.abs(y - model.predict(X))
    learner = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, residual)
    difficulty = learner.predict(X)
    floor = np.median(difficulty[difficulty > 0])
    expected = residual / np.where(difficulty > 0, np.maximum(difficulty, floor), floor)
    np.testing.assert_allclose(result["score"].to_numpy(), expected)
    # Same result on a second call: the folds follow random_state
    pd.testing.assert_frame_equal(result, suspicious_rows(model, X, y).sort_index())


def test_scaling_helps_when_the_noise_level_depends_on_the_features():
    """Errors in a quiet region stand out only against the local noise level."""
    rng = np.random.RandomState(0)
    n = 3000
    X = pd.DataFrame({"id": np.arange(n), "a": rng.uniform(-1, 1, n), "b": rng.uniform(0, 1, n)})
    noise_level = np.where(X["b"] > 0.5, 3.0, 0.1)
    y = 2 * X["a"].to_numpy() + noise_level * rng.randn(n)
    rows = rng.choice(np.flatnonzero(X["b"].to_numpy() < 0.5), 60, replace=False)
    noisy = y.copy()
    noisy[rows] += 1.5 * rng.choice([-1, 1], 60)
    model = OOSRegressor(
        RandomForestRegressor(n_estimators=50, min_samples_leaf=20, random_state=0),
        id_col="id",
        cv=5,
        random_state=0,
    ).fit(X, noisy)

    scaled = suspicious_rows(model, X, noisy)
    plain = suspicious_rows(model, X, noisy, scale=False)
    hits_scaled = np.isin(scaled.index[:60], rows).mean()
    hits_plain = np.isin(plain.index[:60], rows).mean()
    assert hits_scaled >= 0.8
    assert hits_plain <= 0.2


def test_regression_rows_without_a_score(monkeypatch):
    X, y = _line()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    prediction = model.predict(X)
    prediction[:40] = np.nan
    monkeypatch.setattr(model, "predict", lambda X, ids=None: prediction[: len(X)])
    for scale in (True, False):
        with pytest.warns(UserWarning, match="no out-of-sample score"):
            result = suspicious_rows(model, X, y, scale=scale)
        assert sorted(result.index[-40:]) == list(range(40))
        assert result["score"].iloc[-40:].isna().all()
        assert result["score"].iloc[:-40].notna().all()
        assert result["p_value"].iloc[0] == pytest.approx(1 / (len(X) - 40))
        assert result.attrs["n_unscored"] == 40


def test_regression_on_public_data():
    """Diabetes with 5% of the targets replaced by the value of another row."""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.assign(id=np.arange(len(X)))
    y = y.to_numpy()
    rng = np.random.RandomState(0)
    rows = rng.choice(len(y), 22, replace=False)
    noisy = y.copy()
    noisy[rows] = noisy[rows] + rng.choice([-1, 1], 22) * 3 * y.std()
    model = OOSRegressor(
        RandomForestRegressor(n_estimators=100, random_state=0), id_col="id", cv=5, random_state=0
    ).fit(X, noisy)
    result = suspicious_rows(model, X, noisy)
    assert np.isin(result.index[:22], rows).mean() >= 0.8


def test_regression_wrappers():
    X, y = _line()
    rows = np.arange(0, 500, 25)
    noisy = y.copy()
    noisy[rows] += 5
    models = [
        OOSConformalRegressor(LinearRegression(), id_col="id", cv=5, random_state=0),
        OOSPipeline(
            steps=[("scale", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            cv=5,
            random_state=0,
        ),
    ]
    for model in models:
        model.fit(X, noisy)
        result = suspicious_rows(model, X, noisy)
        assert set(result.index[: len(rows)]) == set(rows)


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_unfitted_model():
    X, y = _blobs()
    with pytest.raises(NotFittedError):
        suspicious_rows(OOSClassifier(LogisticRegression()), X, y)
    with pytest.raises(NotFittedError):
        suspicious_rows(OOSPipeline(steps=[("clf", LogisticRegression())]), X, y)


def test_plain_estimator_is_refused():
    X, y = _blobs()
    plain = LogisticRegression().fit(X[["a", "b"]], y)
    with pytest.raises(TypeError, match="outofsample wrapper"):
        suspicious_rows(plain, X[["a", "b"]], y)


def test_wrong_length(flipped):
    model, X, _, noisy, _ = flipped
    with pytest.raises(ValueError, match="same length"):
        suspicious_rows(model, X, noisy[:-1])


def test_label_unknown_to_the_model(flipped):
    model, X, _, noisy, _ = flipped
    other = noisy.copy()
    other[0] = 7
    with pytest.raises(ValueError, match="not among the classes"):
        suspicious_rows(model, X, other)


def test_missing_target(flipped):
    X, y = _line()
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, y)
    broken = y.copy()
    broken[3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        suspicious_rows(model, X, broken)


def test_several_targets_are_refused():
    X, y = _line()
    both = np.c_[y, y]
    model = OOSRegressor(LinearRegression(), id_col="id", cv=5, random_state=0).fit(X, both)
    with pytest.raises(ValueError, match="single-output"):
        suspicious_rows(model, X, both)


def test_classifier_without_probabilities():
    from sklearn.svm import LinearSVC

    X, y = _blobs()
    model = OOSClassifier(LinearSVC(), id_col="id", cv=5, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="predict_proba"):
        suspicious_rows(model, X, y)


def test_positive_unlabeled_model_is_refused():
    X, y = _blobs(n_classes=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OOSPUClassifier(
            RandomForestClassifier(n_estimators=20, random_state=0), id_col="id", cv=4
        ).fit(X, y)
    with pytest.raises(ValueError, match="unlabeled"):
        suspicious_rows(model, X, y)
