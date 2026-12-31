"""Tests for ``model_report``: every number equals the one of its source."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    ModelReport,
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    TimeFolds,
    model_report,
    routing_report,
    suspicious_rows,
)


def _data(n=400, n_classes=2, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, 3), columns=list("abc"))
    X.insert(0, "id", np.arange(n))
    X["c"] = (X["c"] > 0).astype(int)
    X["region"] = np.where(np.arange(n) % 4 == 0, "north", "south")
    signal = X["a"] + 0.5 * X["b"] + 0.8 * rng.randn(n)
    y = np.digitize(signal, np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1]))
    return X, y, signal.to_numpy()


def _features(X):
    return X.drop(columns=["id", "region"])


@pytest.fixture(scope="module")
def binary():
    X, y, _ = _data()
    model = OOSClassifier(
        DecisionTreeClassifier(max_depth=6, random_state=0), id_col="id", cv=4, random_state=0
    ).fit(_features(X).assign(id=X["id"]), y)
    return model, _features(X).assign(id=X["id"]), y, X["region"].to_numpy()


def test_scores_come_from_cv_results_and_the_gap_from_the_general_model(binary):
    model, X, y, _ = binary
    report = model_report(model, X, y)
    assert isinstance(report, ModelReport)
    scores = report.scores
    folds = pd.DataFrame(model.cv_results_["folds"])
    for name, value in model.cv_results_["overall"].items():
        assert scores.loc[name, "out_of_sample"] == value
        assert scores.loc[name, "fold_mean"] == pytest.approx(folds[name].mean())
        assert scores.loc[name, "fold_std"] == pytest.approx(folds[name].std())
        assert scores.loc[name, "fold_min"] == folds[name].min()
        assert scores.loc[name, "fold_max"] == folds[name].max()
    # Training: the model for new rows on its own training rows
    general = model.general_model_
    features = X.drop(columns="id")
    assert scores.loc["accuracy", "training"] == accuracy_score(y, general.predict(features))
    assert scores.loc["neg_log_loss", "training"] == pytest.approx(
        -log_loss(y, general.predict_proba(features))
    )
    np.testing.assert_allclose(scores["gap"], scores["training"] - scores["out_of_sample"])
    # A deep tree looks better on its training rows, for scores and for losses alike
    assert scores.loc["accuracy", "gap"] > 0.05 and scores.loc["neg_log_loss", "gap"] > 0
    assert scores["greater_is_better"].all()
    assert report.not_applicable == {
        "intervals": "the model has no intervals or prediction sets with a coverage method",
        "leaks": "no leak check result was passed (leaks=...)",
    }


def test_calibration_is_the_curve_of_scikit_learn(binary):
    model, X, y, _ = binary
    table = model_report(model, X, y).calibration
    chance = model.predict_proba(X)[:, 1]
    observed, predicted = calibration_curve(y == 1, chance, n_bins=10, strategy="quantile")
    assert set(table["class"]) == {1}  # the curve of class 0 is the mirror image
    np.testing.assert_allclose(table["observed"], observed)
    np.testing.assert_allclose(table["mean_predicted"], predicted)
    assert (table["brier"] == brier_score_loss(y == 1, chance)).all()


def test_segments_use_the_metric_function_of_the_scores(binary):
    model, X, y, region = binary
    report = model_report(model, X, y, segments=region)
    table = report.segments
    assert table.index.tolist() == ["north", "south"]
    assert table["n"].tolist() == [100, 300]
    predicted = model.predict(X)
    for label in ("north", "south"):
        rows = region == label
        assert table.loc[label, "accuracy"] == accuracy_score(y[rows], predicted[rows])
    # One segment with every row repeats the overall scores
    whole = model_report(model, X, y, segments=np.zeros(len(y), dtype=int)).segments
    for name, value in model.cv_results_["overall"].items():
        assert whole.loc[0, name] == pytest.approx(value)
    # A column of X by name gives the same table as its values
    pd.testing.assert_frame_equal(
        model_report(model, X, y, segments="c").segments,
        model_report(model, X, y, segments=X["c"].to_numpy()).segments,
    )


def test_small_segments_are_shown_with_undefined_scores_marked(binary):
    model, X, y, _ = binary
    labels = np.where(np.arange(len(y)) < 3, "tiny", "rest").astype(object)
    one_class = y.copy()
    one_class[:3] = 1
    report = model_report(model, X, one_class, segments=labels)
    assert report.segments.loc["tiny", "n"] == 3
    assert np.isnan(report.segments.loc["tiny", "roc_auc"])
    assert np.isfinite(report.segments.loc["rest", "roc_auc"])
    assert any("roc_auc in segment 'tiny'" in text for text in report.warnings)
    with pytest.raises(ValueError, match="at most 20"):
        model_report(model, X, y, segments=np.arange(len(y)))
    with pytest.raises(ValueError, match="not found"):
        model_report(model, X, y, segments="nowhere")


def test_suspicious_rows_and_text(binary):
    model, X, y, region = binary
    report = model_report(model, X, y, segments=region, top=5, leaks="no leak found")
    table = suspicious_rows(model, X, y)
    pd.testing.assert_frame_equal(report.suspicious, table.head(5))
    assert report.n_flagged == table["flagged"].sum()
    assert report.leaks == "no leak found" and "leaks" not in report.not_applicable

    text = str(report)
    lines = text.splitlines()
    accuracy = model.cv_results_["overall"]["accuracy"]
    # The answer comes first: score, spread and gap, then the details
    assert lines[0].startswith("Model report: OOSClassifier(DecisionTreeClassifier), 400 rows")
    assert lines[1].startswith(f"Out-of-sample accuracy: {accuracy:.4g} (folds from")
    assert "Training" in lines[1] and "gap +" in lines[1]
    assert text.index("Scores") < text.index("Segments") < text.index("Suspicious rows")
    assert "no leak found" in text
    assert len(lines) < 60
    json.dumps(report.to_dict(), default=str)
    assert report.to_dict()["scores"][0]["metric"] == "accuracy"


def test_rows_must_be_the_training_rows(binary):
    model, X, y, _ = binary
    with pytest.raises(ValueError, match="knows none of these rows"):
        model_report(model, X.assign(id=X["id"] + 10_000), y)
    mixed = X.assign(id=np.where(X["id"] < 50, X["id"] + 10_000, X["id"]))
    with pytest.warns(UserWarning, match="50 of 400 rows are not known to the model"):
        report = model_report(model, mixed, y)
    assert "50 of 400 rows" in report.warnings[0]
    assert "Warnings:" in str(report).splitlines()[2]
    with pytest.raises(ValueError, match="same length"):
        model_report(model, X, y[:-1])


def test_multiclass_and_a_metric_function():
    X, y, _ = _data(n_classes=3)
    X = _features(X).assign(id=X["id"])

    def misses(y_true, y_pred):  # lower is better
        return float((np.asarray(y_true) != np.asarray(y_pred)).sum())

    model = OOSClassifier(
        LogisticRegression(),
        id_col="id",
        cv=4,
        random_state=0,
        scoring={"accuracy": "accuracy", "misses": misses},
    ).fit(X, y)
    report = model_report(model, X, y)
    assert report.scores.index.tolist() == ["accuracy", "misses"]
    # The direction of a function is not known
    assert report.scores["greater_is_better"].tolist() == [True, None]
    assert report.scores.loc["misses", "out_of_sample"] == misses(y, model.predict(X))
    # One calibration curve per class
    assert report.calibration["class"].unique().tolist() == [0, 1, 2]
    chance = model.predict_proba(X)[:, 2]
    assert report.calibration.query("`class` == 2")["brier"].iloc[0] == brier_score_loss(
        y == 2, chance
    )


def test_regression_with_intervals():
    X, _, target = _data()
    X = _features(X).assign(id=X["id"])
    model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=4, random_state=0, alpha=0.2)
    model.fit(X, target)
    report = model_report(model, X, target, segments=np.arange(len(target)) % 2)
    inner = model.oos_regressor_
    assert report.scores.loc["r2", "out_of_sample"] == inner.cv_results_["overall"]["r2"]
    assert report.scores.loc["r2", "training"] == pytest.approx(
        r2_score(target, inner.general_model_.predict(X.drop(columns="id")))
    )
    assert report.intervals == {
        "target_coverage": pytest.approx(0.8),
        "coverage": model.coverage(X, target),
        "mean_width": pytest.approx(float(np.mean(model.interval_width(X)))),
    }
    even = np.arange(len(target)) % 2 == 0
    assert report.segments.loc[0, "coverage"] == model.coverage(X[even], target[even])
    assert report.calibration is None
    assert report.not_applicable["calibration"] == "the model is not a classifier"
    assert report.n_flagged is None and len(report.suspicious) == 10
    assert "Intervals: target_coverage 0.8, coverage" in str(report)


def test_wrappers_around_a_classifier():
    X, y, _ = _data()
    X = _features(X).assign(id=X["id"])
    tree = DecisionTreeClassifier(max_depth=4, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibrated = OOSCalibratedClassifier(tree, id_col="id", cv=4, random_state=0).fit(X, y)
        sets = OOSConformalClassifier(tree, id_col="id", cv=4, random_state=0).fit(X, y)
        pipe = OOSPipeline(
            [("s", StandardScaler()), ("t", tree)], id_col="id", cv=4, random_state=0
        ).fit(X, y)
        stack = OOSStackingClassifier(
            [("t", tree)], LogisticRegression(), id_col="id", cv=4, random_state=0
        ).fit(X, y)
        reports = [model_report(m, X, y) for m in (calibrated, sets, pipe, stack)]
    cal, conformal, piped, stacked = reports
    # Scores of the classifier inside; calibration of the probabilities the wrapper returns
    inner = calibrated.oos_classifier_.cv_results_["overall"]
    assert cal.scores.loc["accuracy", "out_of_sample"] == inner["accuracy"]
    assert (
        cal.calibration["brier"] == brier_score_loss(y, calibrated.predict_proba(X)[:, 1])
    ).all()
    assert conformal.intervals["coverage"] == sets.coverage(X, y)
    assert conformal.intervals["mean_set_size"] == pytest.approx(np.mean(sets.set_size(X)))
    # A pipeline has the scores, and the training score of its chain for new rows
    assert piped.scores.loc["accuracy", "out_of_sample"] == pipe.cv_results_["overall"]["accuracy"]
    assert piped.scores.loc["accuracy", "training"] >= piped.scores.loc["accuracy", "out_of_sample"]
    # A part that a wrapper cannot give says why
    assert (
        stacked.scores.loc["accuracy", "out_of_sample"]
        == (stack.cv_results_["overall"]["accuracy"])
    )
    assert stacked.calibration is not None and stacked.segments is None
    assert "training scores" in stacked.not_applicable
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unlabeled = OOSPUClassifier(tree, id_col="id", cv=4).fit(X, y)
        partial = model_report(unlabeled, X, y)
    assert partial.intervals is None and partial.suspicious is None
    assert "unlabeled" in partial.not_applicable["suspicious"]


def test_rows_without_a_score_are_left_out():
    X, y, _ = _data()
    X = _features(X).assign(
        id=X["id"], date=pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(len(y)), unit="D")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=TimeFolds("date", 4)).fit(X, y)
        report = model_report(model, X, y, segments=np.arange(len(y)) < 200)
        predicted = model.predict(X)
    n_unscored = routing_report(model, X)["n_unscored"]
    assert n_unscored == 80
    assert f"{n_unscored} of 400 rows have no out-of-sample score" in report.warnings[0]
    late = pd.notna(predicted) & (np.arange(len(y)) < 200)
    assert report.segments.loc[True, "n"] == 200
    assert report.segments.loc[True, "accuracy"] == accuracy_score(
        y[late], predicted[late].astype(int)
    )
    assert report.calibration is not None and report.suspicious["score"].notna().all()


def test_regressor_and_unfitted_model():
    X, _, target = _data(n=200)
    X = _features(X).assign(id=X["id"])
    model = OOSRegressor(LinearRegression(), id_col="id", cv=4, random_state=0).fit(X, target)
    report = model_report(model, X, target)
    assert report.scores.loc["r2", "out_of_sample"] == model.cv_results_["overall"]["r2"]
    assert report.intervals is None and "intervals" in report.not_applicable
    with pytest.raises(Exception, match="not fitted"):
        model_report(OOSRegressor(LinearRegression()), X, target)
