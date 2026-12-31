"""Tests for ``OOSThresholdClassifier``: decision cutoff from out-of-sample scores."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSClassifier,
    OOSThresholdClassifier,
    TimeFolds,
    load_model,
    routing_report,
    save_model,
)
from outofsample._threshold import ScoreCurve, metric_values

SKLEARN_METRICS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1": f1_score,
    "precision": lambda t, p: precision_score(t, p, zero_division=0),
    "recall": recall_score,
}


def _data(n=1500, seed=0, positives=0.15, sep=1.0):
    X, y = make_classification(
        n_samples=n, n_features=8, weights=[1 - positives], class_sep=sep, random_state=seed
    )
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    X.insert(0, "id", np.arange(n))
    return X, y


def _logreg():
    return LogisticRegression(max_iter=500)


@pytest.fixture(scope="module")
def fitted():
    X, y = _data()
    model = OOSThresholdClassifier(_logreg(), scoring="f1", random_state=0).fit(X, y)
    return model, X, y


# ----------------------------------------------------------------------
# The search itself
# ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(2))
def test_curve_counts_match_direct_counts(seed):
    rng = np.random.RandomState(seed)
    n = 200
    score = np.round(rng.rand(n), 2)  # many ties
    positive = rng.rand(n) < 0.3
    weight = rng.randint(0, 4, n).astype(float)
    curve = ScoreCurve(positive, score)
    assert len(curve.cuts) == len(np.unique(score)) + 1
    for w in (None, weight):
        ones = np.ones(n) if w is None else w
        tp, fp, fn, tn = curve.counts(w)
        for j, cut in enumerate(curve.cuts):
            predicted = score >= cut
            assert tp[j] == ones[predicted & positive].sum()
            assert fp[j] == ones[predicted & ~positive].sum()
            assert fn[j] == ones[~predicted & positive].sum()
            assert tn[j] == ones[~predicted & ~positive].sum()
    # Candidate 0 predicts nothing positive, the last one everything
    assert not (score >= curve.cuts[0]).any()
    assert (score >= curve.cuts[-1]).all()


def test_metrics_match_scikit_learn():
    rng = np.random.RandomState(0)
    truth = rng.rand(300) < 0.3
    for share in (0.1, 0.5, 0.9):
        predicted = rng.rand(300) < share
        counts = (
            (predicted & truth).sum(),
            (predicted & ~truth).sum(),
            (~predicted & truth).sum(),
            (~predicted & ~truth).sum(),
        )
        for name, metric in SKLEARN_METRICS.items():
            assert metric_values(name, *counts) == pytest.approx(metric(truth, predicted)), name


def test_gain_per_outcome():
    gains = {"tp": 50, "fp": -5, "fn": -100}
    assert metric_values(gains, 3, 10, 2, 85) == pytest.approx((150 - 50 - 200) / 100)


@pytest.mark.parametrize("scoring", ["f1", {"fp": -1, "fn": -8}])
def test_best_cut_is_the_best_of_all_cutoffs(scoring):
    rng = np.random.RandomState(1)
    truth = rng.rand(400) < 0.25
    score = np.round(0.3 * truth + rng.rand(400) * 0.7, 3)
    curve = ScoreCurve(truth, score)
    cut = curve.best_cut(scoring, None)
    tried = np.r_[np.unique(score), score.max() + 1]

    def value(t):
        p = score >= t
        return float(
            metric_values(
                scoring,
                (p & truth).sum(),
                (p & ~truth).sum(),
                (~p & truth).sum(),
                (~p & ~truth).sum(),
            )
        )

    assert value(cut) == pytest.approx(max(value(t) for t in tried))


def test_best_cut_under_a_constraint():
    rng = np.random.RandomState(2)
    truth = rng.rand(150) < 0.3
    score = 0.4 * truth + rng.rand(150) * 0.6
    curve = ScoreCurve(truth, score)
    cut = curve.best_cut("precision", ("recall", 0.8))
    predicted = score >= cut
    assert recall_score(truth, predicted) >= 0.8
    # No cutoff with recall >= 0.8 is more precise
    best = max(
        precision_score(truth, score >= t)
        for t in np.unique(score)
        if recall_score(truth, score >= t) >= 0.8
    )
    assert precision_score(truth, predicted) == pytest.approx(best)
    assert np.isnan(curve.best_cut("recall", ("precision", 1.1)))


# ----------------------------------------------------------------------
# The wrapper
# ----------------------------------------------------------------------


def test_predict_applies_the_cutoff_to_out_of_sample_scores(fitted):
    model, X, _ = fitted
    proba = model.predict_proba(X)
    # Training rows are scored by the fold models that held them out
    np.testing.assert_allclose(proba, model.oos_classifier_.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X), (proba[:, 1] >= model.best_threshold_) * 1)
    low, high = model.best_threshold_interval_
    assert low <= model.best_threshold_ <= high
    low, high = model.best_score_interval_
    assert low < high
    assert model.n_unscored_ == 0
    assert model.classes_.tolist() == [0, 1]


def test_cutoff_beats_the_default_on_new_data():
    X, y = _data(n=6000, positives=0.1, sep=0.8)
    train, test = np.arange(3000), np.arange(3000, 6000)
    model = OOSThresholdClassifier(_logreg(), scoring="f1", random_state=0).fit(
        X.iloc[train], y[train]
    )
    plain = OOSClassifier(_logreg(), random_state=0).fit(X.iloc[train], y[train])
    tuned = f1_score(y[test], model.predict(X.iloc[test]))
    default = f1_score(y[test], plain.predict(X.iloc[test]))
    assert model.best_threshold_ < 0.5
    assert tuned > default + 0.05
    # The reported value and its interval describe new data
    low, high = model.best_score_interval_
    assert low <= tuned <= high
    assert abs(model.best_score_ - tuned) < 0.08


def test_reported_value_is_honest_on_noise():
    """Features without information: the honest value stays at chance.

    A fully grown tree scores its own training rows perfectly, so a cutoff
    found on in-sample scores would report a balanced accuracy of 1.
    """
    values, optimistic = [], []
    for seed in range(5):
        rng = np.random.RandomState(seed)
        n = 200
        X = pd.DataFrame(rng.randn(n, 4), columns=list("abcd")).assign(id=np.arange(n))
        y = rng.randint(0, 2, n)
        model = OOSThresholdClassifier(
            make_pipeline(StandardScaler(), _logreg()), n_resamples=100, random_state=seed
        ).fit(X, y)
        values.append(model.best_score_)
        optimistic.append(model.optimistic_score_)
        tree = OOSThresholdClassifier(
            DecisionTreeClassifier(random_state=0), n_resamples=100, random_state=seed
        ).fit(X, y)
        assert tree.optimistic_score_ < 0.65
    assert abs(np.mean(values) - 0.5) < 0.03
    # Chosen and scored on the same scores looks better than it is
    assert np.mean(optimistic) > np.mean(values)


def test_interval_scores_a_cutoff_on_rows_it_was_not_chosen_on():
    """On scores without information, the best cutoff of a resample looks good on
    the rows of that resample (0.47 and more here) and not on the others."""
    rng = np.random.RandomState(0)
    n = 80
    X = pd.DataFrame(rng.randn(n, 3), columns=list("abc")).assign(id=np.arange(n))
    y = rng.randint(0, 2, n)
    model = OOSThresholdClassifier(_logreg(), cv=4, n_resamples=100, random_state=0).fit(X, y)
    low, high = model.best_score_interval_
    assert low < 0.42 and high > 0.5


def test_without_resamples_the_cutoff_is_the_best_of_the_scores():
    X, y = _data()
    model = OOSThresholdClassifier(_logreg(), scoring="f1", n_resamples=0, random_state=0)
    model.fit(X, y)
    score = model.predict_proba(X)[:, 1]
    assert f1_score(y, score >= model.best_threshold_) == pytest.approx(model.scores_.max())
    assert model.optimistic_score_ == pytest.approx(model.scores_.max())
    assert model.best_score_ <= model.optimistic_score_ + 0.02
    assert model.best_score_interval_ is None and model.best_threshold_interval_ is None
    assert len(model.thresholds_) == len(model.scores_) == len(np.unique(score)) + 1


def test_same_seed_same_result():
    X, y = _data(n=600)
    first = OOSThresholdClassifier(_logreg(), random_state=3, n_resamples=100).fit(X, y)
    second = OOSThresholdClassifier(_logreg(), random_state=3, n_resamples=100).fit(X, y)
    assert first.best_threshold_ == second.best_threshold_
    assert first.best_score_interval_ == second.best_score_interval_


def test_gains_move_the_cutoff():
    X, y = _data()
    costly_miss = OOSThresholdClassifier(
        _logreg(), scoring={"fp": -1, "fn": -20}, random_state=0, n_resamples=100
    ).fit(X, y)
    costly_alarm = OOSThresholdClassifier(
        _logreg(), scoring={"fp": -20, "fn": -1}, random_state=0, n_resamples=100
    ).fit(X, y)
    assert costly_miss.best_threshold_ < 0.2 < 0.5 < costly_alarm.best_threshold_
    assert costly_miss.best_score_ < 0  # mean gain per row, all gains are costs here


def test_constraint():
    X, y = _data(n=3000)
    model = OOSThresholdClassifier(
        _logreg(), scoring="precision", constraint=("recall", 0.8), random_state=0, n_resamples=0
    ).fit(X, y)
    predicted = model.predict(X)
    assert recall_score(y, predicted) >= 0.8
    assert 0.7 < model.constraint_score_ < 0.9
    assert model.scores_.min() == -np.inf  # cutoffs that miss the constraint

    resampled = clone(model).set_params(n_resamples=200).fit(X, y)
    assert abs(resampled.best_threshold_ - model.best_threshold_) < 0.1
    assert not hasattr(OOSThresholdClassifier(_logreg()).fit(X, y), "constraint_score_")


def test_constraint_that_no_cutoff_meets():
    X, y = _data(n=600, sep=0.1)
    # A fixed seed: with random folds, about 1 run in 20 puts a positive row on top,
    # which reaches the precision at a cutoff with one row
    model = OOSThresholdClassifier(
        _logreg(), scoring="recall", constraint=("precision", 0.999), random_state=0
    )
    with pytest.raises(ValueError, match=r"No cutoff reaches precision >= 0\.999"):
        model.fit(X, y)
    assert not model.__sklearn_is_fitted__()


def test_pos_label_and_string_labels():
    X, y = _data()
    names = np.array(["no", "yes"], dtype=object)[y]
    yes = OOSThresholdClassifier(_logreg(), scoring="f1", random_state=0, n_resamples=100).fit(
        X, names
    )
    assert set(yes.predict(X)) == {"no", "yes"}
    assert f1_score(names, yes.predict(X), pos_label="yes") == pytest.approx(yes.optimistic_score_)
    # With the common class as positive class the F1 is another number
    no = clone(yes).set_params(pos_label="no").fit(X, names)
    assert f1_score(names, no.predict(X), pos_label="no") == pytest.approx(no.optimistic_score_)
    assert no.optimistic_score_ > yes.optimistic_score_
    # Better than calling every row "no": the scores of the right class were cut
    assert no.optimistic_score_ > f1_score(names, np.full(len(names), "no"), pos_label="no") + 0.01
    # predict returns pos_label when the probability of pos_label reaches the cutoff
    np.testing.assert_array_equal(
        no.predict(X) == "no", no.predict_proba(X)[:, 0] >= no.best_threshold_
    )
    with pytest.raises(ValueError, match="pos_label"):
        clone(yes).set_params(pos_label="maybe").fit(X, names)


def test_decision_function_scores():
    X, y = _data()
    model = OOSThresholdClassifier(LinearSVC(), scoring="f1", random_state=0, n_resamples=100)
    model.fit(X, y)
    assert not hasattr(model, "predict_proba")
    np.testing.assert_array_equal(
        model.predict(X), (model.decision_function(X) >= model.best_threshold_) * 1
    )
    flipped = clone(model).set_params(pos_label=0).fit(X, y)
    np.testing.assert_array_equal(
        flipped.predict(X) == 0, -flipped.decision_function(X) >= flipped.best_threshold_
    )
    # F1 of the other class asks for another cutoff, but most rows keep their label
    assert set(flipped.predict(X)) == {0, 1}
    assert (flipped.predict(X) == model.predict(X)).mean() > 0.8
    with pytest.raises(ValueError, match="predict_proba"):
        clone(model).set_params(response_method="predict_proba").fit(X, y)


def test_resamples_keep_ids_and_groups_together():
    """Rows that repeat a unit carry less information than independent rows."""
    X, y = _data(n=400)
    copies = 5
    X_rep = pd.concat([X] * copies, ignore_index=True)
    X_rep["id"] = np.arange(len(X_rep))
    X_rep["grp"] = np.tile(np.arange(len(X)), copies)
    y_rep = np.tile(y, copies)

    def width(model):
        low, high = model.best_score_interval_
        return high - low

    grouped = OOSThresholdClassifier(
        _logreg(), scoring="f1", group_col="grp", random_state=0, n_resamples=300
    ).fit(X_rep, y_rep)
    single = OOSThresholdClassifier(_logreg(), scoring="f1", random_state=0, n_resamples=300).fit(
        X, y
    )
    # Five copies of every row do not make the interval narrower
    assert width(grouped) > 0.7 * width(single)


def test_time_folds():
    X, y = _data(n=2000)
    X = X.assign(date=pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(len(X)), unit="h"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OOSThresholdClassifier(
            _logreg(), scoring="f1", cv=TimeFolds("date", 4), random_state=0, n_resamples=100
        ).fit(X, y)
        predicted = model.predict(X)
        inner = model.oos_classifier_.predict(X)
        proba = model.predict_proba(X)[:, 1]
    # The first block has no earlier model and takes no part in the search
    assert model.n_unscored_ == routing_report(model, X)["n_unscored"] == 400
    unscored = np.isnan(proba)
    assert unscored.sum() == 400
    assert len(model.thresholds_) <= (~unscored).sum() + 1
    np.testing.assert_array_equal(
        predicted[~unscored].astype(int), proba[~unscored] >= model.best_threshold_
    )
    # Rows without a score get what the inner classifier gives them, never a guess
    assert pd.isna(predicted[unscored]).all() and pd.isna(inner[unscored]).all()

    # best_score_: every fold is predicted with the best cutoff of the earlier folds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact = clone(model).set_params(n_resamples=0).fit(X, y)
    fold = np.full(len(y), -1)
    for k, rows in enumerate(exact.oos_classifier_.oos_index_):
        fold[rows] = k
    truth, guess = [], []
    for k in range(1, fold.max() + 1):
        earlier = (fold >= 0) & (fold < k)
        cut = ScoreCurve(y[earlier] == 1, proba[earlier]).best_cut("f1", None)
        truth.append(y[fold == k])
        guess.append(proba[fold == k] >= cut)
    assert exact.best_score_ == pytest.approx(
        f1_score(np.concatenate(truth), np.concatenate(guess))
    )


def test_public_data_against_scikit_learn():
    """Breast cancer data: about the same cutoff and value as scikit-learn's tuner."""
    model_selection = pytest.importorskip("sklearn.model_selection")
    if not hasattr(model_selection, "TunedThresholdClassifierCV"):
        pytest.skip("needs scikit-learn 1.5")
    data = load_breast_cancer(as_frame=True)
    X = data.data.assign(id=np.arange(len(data.data)))
    y = data.target.to_numpy()
    estimator = make_pipeline(StandardScaler(), _logreg())
    ours = OOSThresholdClassifier(estimator, scoring="balanced_accuracy", random_state=0).fit(X, y)
    theirs = model_selection.TunedThresholdClassifierCV(
        estimator, scoring="balanced_accuracy", cv=5
    ).fit(data.data, y)
    assert abs(ours.best_score_ - theirs.best_score_) < 0.02
    assert ours.best_score_ <= ours.optimistic_score_
    low, high = ours.best_score_interval_
    assert low < theirs.best_score_ <= 1.0 and high <= 1.0


def test_routing_and_new_rows(fitted):
    model, X, y = fitted
    new = X.iloc[:50].assign(id=np.arange(10_000, 10_050))
    assert routing_report(model, new)["n_general"] == 50
    predicted = model.predict(new)
    assert model.last_routing_["n_general"] == 50
    general = model.oos_classifier_.general_model_.predict_proba(new.drop(columns="id"))[:, 1]
    np.testing.assert_array_equal(predicted, (general >= model.best_threshold_) * 1)
    assert model.score(X, y) == pytest.approx(accuracy_score(y, model.predict(X)))


@pytest.mark.parametrize("fmt", ["joblib", "skops"])
def test_save_and_load(fitted, tmp_path, fmt):
    if fmt == "skops":
        pytest.importorskip("skops")
    model, X, _ = fitted
    save_model(model, tmp_path, name="cut", version="v1", format=fmt)
    loaded = load_model(tmp_path, name="cut", version="v1")
    assert isinstance(loaded, OOSThresholdClassifier)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded.best_threshold_ == model.best_threshold_
    assert loaded.best_score_ == model.best_score_
    assert tuple(loaded.best_score_interval_) == model.best_score_interval_
    assert tuple(loaded.best_threshold_interval_) == model.best_threshold_interval_
    assert loaded.get_params()["scoring"] == "f1"
    np.testing.assert_array_equal(loaded.thresholds_, model.thresholds_)


def test_save_and_load_with_gains_and_constraint(tmp_path):
    X, y = _data(n=600)
    model = OOSThresholdClassifier(
        _logreg(),
        scoring={"tp": 5.0, "fp": -1.0},
        constraint=("recall", 0.5),
        pos_label=1,
        random_state=0,
        n_resamples=50,
    ).fit(X, y)
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded.constraint_score_ == model.constraint_score_
    assert loaded.scoring == {"tp": 5.0, "fp": -1.0}
    assert tuple(loaded.constraint) == ("recall", 0.5)


def test_suspicious_rows_take_the_wrapper(fitted):
    from outofsample import suspicious_rows

    model, X, y = fitted
    table = suspicious_rows(model, X, y)
    np.testing.assert_allclose(
        table.sort_index()["score"], 1 - model.predict_proba(X)[np.arange(len(y)), y]
    )


def test_refresh_is_not_supported(fitted):
    model, X, y = fitted
    with pytest.raises(NotImplementedError):
        model.refresh(X, y)


def test_unfitted_model_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError, match="unfitted"):
        save_model(OOSThresholdClassifier(_logreg()), tmp_path)


def test_more_than_two_classes():
    X, y = _data(n=300)
    y = np.arange(len(y)) % 3
    with pytest.raises(ValueError, match=r"Only binary classification is supported\. y has 3"):
        OOSThresholdClassifier(_logreg()).fit(X, y)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"scoring": "roc_auc"}, "scoring must be one of"),
        ({"scoring": {"hit": 1}}, "scoring dict"),
        ({"constraint": ("auc", 0.5)}, "constraint must be"),
        ({"response_method": "predict"}, "response_method"),
        ({"n_resamples": 2.5}, "n_resamples"),
        ({"confidence_level": 1.0}, "confidence_level"),
    ],
)
def test_invalid_parameters(params, message):
    X, y = _data(n=200)
    with pytest.raises(ValueError, match=message):
        OOSThresholdClassifier(_logreg(), **params).fit(X, y)


@pytest.mark.filterwarnings("ignore")
def test_check_estimator():
    import inspect

    from sklearn.utils.estimator_checks import check_estimator
    from test_sklearn_api import EXPECTED_FAILURES

    if "expected_failed_checks" not in inspect.signature(check_estimator).parameters:
        pytest.skip("needs scikit-learn 1.6")
    expected = {
        **EXPECTED_FAILURES,
        # scikit-learn lists the same failure for its TunedThresholdClassifierCV
        "check_classifiers_train": "predict uses the chosen cutoff, not a probability of 0.5",
    }
    kwargs = {"on_skip": None} if "on_skip" in inspect.signature(check_estimator).parameters else {}
    model = OOSThresholdClassifier(_logreg(), id_col=None, cv=3, n_resamples=20)
    check_estimator(model, expected_failed_checks=expected, **kwargs)


def test_clone_and_params():
    model = OOSThresholdClassifier(_logreg(), scoring="f1", constraint=("recall", 0.7))
    copy = clone(model)
    assert copy.get_params()["constraint"] == ("recall", 0.7)
    assert copy.set_params(estimator__C=3.0).estimator.C == 3.0
