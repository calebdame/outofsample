"""Tests for leak_check: every planted leak is found, clean data gives no high finding."""

import os
import subprocess
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    LeakFinding,
    LeakReport,
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSPipeline,
    OOSRegressor,
    OOSSearch,
    TimeFolds,
    leak_check,
)

FOUND = ("high", "medium")


def _base(n=400, seed=0, signal=1.0):
    """Six numeric features and a binary target with a moderate signal."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    logit = signal * (X["f0"] + X["f1"])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y.to_numpy() if hasattr(y, "to_numpy") else y


def _entities(n_entities=150, per=4, seed=0):
    """Rows of one entity are near-equal and share a label that no feature explains."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_entities, 5))
    labels = rng.integers(0, 2, n_entities)
    who = np.repeat(np.arange(n_entities), per)
    X = pd.DataFrame(
        centers[who] + 0.05 * rng.normal(size=(len(who), 5)), columns=[f"f{i}" for i in range(5)]
    )
    return X, labels[who], who


def _finding(report, check):
    found = [f for f in report.findings if f.check == check]
    assert found, f"no {check} finding in\n{report}"
    return found[0]


def _tree():
    return DecisionTreeClassifier(random_state=0)


# ----------------------------------------------------------------------
# Planted leaks
# ----------------------------------------------------------------------


def test_exact_copies_across_folds_are_found():
    X, y = _base()
    rng = np.random.default_rng(1)
    again = rng.choice(len(X), 250, replace=False)
    X = pd.concat([X, X.iloc[again]], ignore_index=True)
    y = np.concatenate([y, y[again]])
    report = leak_check(_tree(), X, y)
    f = _finding(report, "duplicates")
    assert f.severity in FOUND
    assert not f.proven and "Suspicious" in f.summary
    assert f.evidence["n_duplicate_rows"] == 500
    assert f.effect > 0.03 and f.p_value < 0.01
    assert report.scores["honest"] < report.scores["evaluated"] - 0.03


def test_near_copies_across_folds_are_found():
    X, y = _base()
    rng = np.random.default_rng(1)
    again = rng.choice(len(X), 250, replace=False)
    noisy = X.iloc[again] + 1e-3 * rng.normal(size=(250, X.shape[1]))
    X = pd.concat([X, noisy], ignore_index=True)
    y = np.concatenate([y, y[again]])
    report = leak_check(_tree(), X, y)
    assert not [f for f in report.findings if f.check == "duplicates"]
    f = _finding(report, "near_duplicates")
    assert f.severity in FOUND
    assert 400 <= f.evidence["n_rows"] <= 520


def test_near_copies_a_model_cannot_use_are_no_finding():
    """A linear model does not memorise rows: the screen flags them, the score is unmoved."""
    X, y = _base(1000)
    rng = np.random.default_rng(1)
    again = rng.choice(len(X), 100, replace=False)
    noisy = X.iloc[again] + 1e-3 * rng.normal(size=(100, X.shape[1]))
    X = pd.concat([X, noisy], ignore_index=True)
    y = np.concatenate([y, y[again]])
    report = leak_check(LogisticRegression(), X, y)
    assert "near_duplicates" in report.passed and report.max_severity is None
    assert 180 <= report.details["near_duplicates"]["n_rows"] <= 260
    assert report.details["near_duplicates"]["effect"] < 0.01


def test_a_few_copies_are_too_few_to_matter():
    X, y = _base()
    X = pd.concat([X, X.iloc[:2]], ignore_index=True)
    y = np.concatenate([y, y[:2]])
    report = leak_check(_tree(), X, y, random_state=1)
    found = [f for f in report.findings if f.check == "duplicates"]
    # In one fold by chance: nothing; in different folds: a fact of low severity
    assert all(f.severity == "low" and "too few" in f.summary for f in found)
    assert found or "duplicates" in report.passed


def test_repeated_ids_across_folds_are_found():
    X, y, who = _entities()
    X.insert(0, "id", who)
    report = leak_check(_tree(), X, y, id_col="id")
    f = _finding(report, "ids")
    assert f.severity == "high"
    assert f.evidence["n_repeated_ids"] == 150
    assert "id_col='id'" in f.advice
    # The honest score keeps IDs together: the label cannot be predicted
    assert abs(report.scores["honest"] - 0.5) < 0.1
    assert report.scores["evaluated"] > 0.8


def test_groups_across_folds_are_found():
    X, y, who = _entities()
    X["patient"] = who
    report = leak_check(_tree(), X, y, group_col="patient")
    f = _finding(report, "groups")
    assert f.severity == "high"
    assert "group_col='patient'" in f.advice


def test_group_key_left_among_the_features_is_found():
    """group_col was forgotten: the patient number is an ordinary feature."""
    X, y, who = _entities()
    X["patient_nbr"] = who
    report = leak_check(_tree(), X, y)
    f = _finding(report, "groups")
    assert f.severity == "medium" and "Suspicious" in f.summary
    assert f.evidence["column"] == "patient_nbr"
    assert "group_col='patient_nbr'" in f.advice
    assert report.scores["honest"] < report.scores["evaluated"] - 0.2


def test_copies_with_other_ids_are_named():
    X, y = _base()
    rng = np.random.default_rng(1)
    again = rng.choice(len(X), 250, replace=False)
    X = pd.concat([X, X.iloc[again]], ignore_index=True)
    y = np.concatenate([y, y[again]])
    X.insert(0, "id", np.arange(len(X)))
    f = _finding(leak_check(_tree(), X, y, id_col="id"), "duplicates")
    assert f.severity in FOUND and "exact copy with another ID" in f.summary


@pytest.mark.parametrize("task", ["classification", "recoded", "regression"])
def test_target_left_in_the_features_is_found(task):
    X, y = _base()
    if task == "regression":
        y = X["f0"].to_numpy() + np.random.default_rng(0).normal(size=len(X))
        X["outcome"] = y * 2.5 + 1
    elif task == "recoded":
        X["outcome"] = np.where(y == 1, "yes", "no")
        X = pd.get_dummies(X, columns=["outcome"], dtype=float)
    else:
        X["outcome"] = y
    estimator = Ridge() if task == "regression" else LogisticRegression()
    f = _finding(leak_check(estimator, X, y), "target_proxy")
    assert f.proven and f.severity == "high"
    assert "is the target itself" in f.summary and f.advice.startswith("Drop")


def test_group_the_wrapper_does_not_know_is_found():
    X, y, who = _entities()
    X.insert(0, "id", np.arange(len(X)))
    model = OOSClassifier(_tree(), id_col="id", random_state=0).fit(X, y)
    X["patient"] = who
    # The fitted model never saw the column: it is not one of its features
    with pytest.raises(ValueError):
        model.predict(X)
    plain = X.drop(columns="id")
    f = _finding(leak_check(_tree(), plain, y, group_col="patient"), "groups")
    assert f.severity == "high"


def test_wrapper_with_group_col_passes():
    X, y, who = _entities()
    X.insert(0, "id", np.arange(len(X)))
    X["patient"] = who
    wrapper = OOSClassifier(_tree(), id_col="id", group_col="patient", random_state=0)
    report = leak_check(wrapper, X, y)
    assert "groups" in report.passed
    assert not [f for f in report.findings if f.severity in FOUND]


def test_time_order_broken_by_random_folds_is_found():
    rng = np.random.default_rng(0)
    n = 600
    # Features and target wander slowly: neighbours in time look alike
    X = pd.DataFrame(np.cumsum(rng.normal(size=(n, 3)), axis=0), columns=["a", "b", "c"])
    y = np.cumsum(rng.normal(size=n)) + 0.1 * rng.normal(size=n)
    X["day"] = pd.date_range("2024-01-01", periods=n, freq="D")
    report = leak_check(DecisionTreeRegressor(random_state=0), X, y, time_col="day")
    f = _finding(report, "time")
    assert f.severity == "high"
    assert "Suspicious" in f.summary
    assert report.scores["time_blocks"] < report.scores["evaluated"] - 0.3
    # Scored by models trained on earlier rows only, the target cannot be predicted
    assert report.scores["time_folds"] < report.scores["evaluated"] - 0.3
    assert "TimeFolds('day', 5)" in f.advice
    assert "in time" in str(report)


def test_wrapper_with_time_folds_passes_the_time_check():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(np.cumsum(rng.normal(size=(n, 3)), axis=0), columns=["a", "b", "c"])
    y = np.cumsum(rng.normal(size=n)) + 0.1 * rng.normal(size=n)
    X["day"] = pd.date_range("2024-01-01", periods=n, freq="D")
    model = OOSRegressor(DecisionTreeRegressor(random_state=0), id_col=None, cv=TimeFolds("day", 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = leak_check(model, X, y)
    assert "time" in report.passed and "routing" in report.passed
    assert not [f for f in report.findings if f.severity in FOUND]
    # The first block has no earlier rows: counted, and left out of the score
    assert report.scores["n_unscored"] == 100
    assert "100 rows have no out-of-sample score" in str(report)


def test_shuffled_time_passes():
    X, y = _base()
    X["day"] = np.random.default_rng(3).permutation(len(X))
    report = leak_check(LogisticRegression(), X, y, time_col="day")
    assert "time" in report.passed


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_target_proxy_is_found(task):
    X, y = _base()
    rng = np.random.default_rng(2)
    if task == "regression":
        y = X["f0"].to_numpy() + rng.normal(size=len(X))
        X["outcome_code"] = y * 3 + 0.01 * rng.normal(size=len(X))
        estimator = Ridge()
    else:
        X["outcome_code"] = np.where(rng.random(len(X)) < 0.002, 1 - y, y) + 0.01 * rng.normal(
            size=len(X)
        )
        estimator = LogisticRegression()
    f = _finding(leak_check(estimator, X, y), "target_proxy")
    assert f.severity == "high"
    assert f.evidence["column"] == "outcome_code"
    assert f.evidence["skill_alone"] > 0.98 > f.evidence["skill_other_columns"]
    assert "Suspicious" in f.summary


def test_id_like_feature_with_signal_is_found():
    X, y = _base(1000)
    order = np.argsort(X["f0"].to_numpy() + np.random.default_rng(0).normal(size=len(X)))
    X, y = X.iloc[order].reset_index(drop=True), y[order]
    X["row"] = np.arange(len(X))
    f = _finding(leak_check(LogisticRegression(), X, y), "id_columns")
    assert f.severity == "medium"
    assert f.evidence["column"] == "row" and f.evidence["is_feature"]


def test_signal_in_the_id_column_is_low_severity():
    X, y = _base()
    order = np.argsort(y, kind="stable")
    X, y = X.iloc[order].reset_index(drop=True), y[order]
    X.insert(0, "id", [f"C{i:05d}" for i in range(len(X))])
    f = _finding(leak_check(LogisticRegression(), X, y, id_col="id"), "id_columns")
    assert f.severity == "low"
    assert not f.evidence["is_feature"]


@pytest.mark.parametrize("keep_raw", [False, True])
@pytest.mark.parametrize("encoding", ["mean", "sklearn", "m_estimate"])
def test_target_encoding_on_all_rows_is_found(encoding, keep_raw):
    rng = np.random.default_rng(0)
    n = 600
    X, _ = _base(n)
    y = rng.integers(0, 2, n)  # nothing to learn
    city = rng.integers(0, 150, n)
    frame = pd.DataFrame({"city": city, "y": y})
    stats = frame.groupby("city")["y"].agg(["count", "mean", "var"])
    count, mean = stats["count"], stats["mean"]
    if encoding == "mean":
        values = mean
    elif encoding == "m_estimate":
        values = (count * mean + 2.0 * y.mean()) / (count + 2.0)
    else:
        var = stats["var"].fillna(0) * (count - 1) / count
        weight = y.var() * count / (y.var() * count + var)
        values = weight * mean + (1 - weight) * y.mean()
    X["city_te"] = values.reindex(city).to_numpy()
    if keep_raw:
        X["city"] = city
    elif encoding != "mean":
        pytest.skip("smoothed encodings are recognised only next to the raw column")
    report = leak_check(LogisticRegression(), X, y)
    f = _finding(report, "target_encoding")
    assert f.proven
    # Without the raw column only an upper bound of the effect can be measured
    assert f.severity == ("high" if keep_raw else "medium")
    assert f.evidence["column"] == "city_te"
    assert f.evidence["levels_from"] == ("city" if keep_raw else "city_te")
    if keep_raw:
        # Refitted inside the folds the encoding is worthless, as it should be on noise
        assert abs(f.evidence["score_whole_units"] - 0.5) < 0.1
        assert "about" in f.summary
    else:
        assert "bounds the effect" in f.summary


def test_rows_no_fold_model_holds_out_are_found():
    X, y = _base()
    X.insert(0, "id", np.arange(len(X)))
    model = OOSClassifier(_tree(), id_col="id", cv=TimeSeriesSplit(4), strict=False)
    with pytest.warns(UserWarning):
        model.fit(X, y)
    f = _finding(leak_check(model, X, y), "routing")
    assert f.proven and f.severity == "high"
    assert f.evidence["n_general"] == 80
    assert f.effect > 0.01


def test_ids_that_do_not_route_are_found():
    X, y = _base()
    X.insert(0, "id", np.arange(len(X)))
    model = OOSClassifier(_tree(), id_col="id", random_state=0).fit(X, y)
    rekeyed = X.assign(id=X["id"] + 10_000)
    f = _finding(leak_check(model, rekeyed, y), "routing")
    assert f.severity == "high" and f.evidence["share_general"] == 1.0


def test_repeated_ids_split_by_a_custom_splitter_are_found():
    X, y, who = _entities()
    X.insert(0, "id", who)
    model = OOSClassifier(
        _tree(), id_col="id", cv=KFold(5, shuffle=True, random_state=0), strict=False
    )
    with pytest.warns(UserWarning):
        model.fit(X, y)
    f = _finding(leak_check(model, X, y), "ids")
    assert f.proven and f.severity == "high"


def test_claimed_score_above_the_honest_one_is_found():
    X, y = _base()
    report = leak_check(LogisticRegression(), X, y, claimed_score=0.97)
    f = _finding(report, "score_gap")
    assert f.severity == "high"
    assert report.scores["claimed"] == 0.97
    honest = leak_check(LogisticRegression(), X, y, claimed_score=report.scores["evaluated"])
    assert "score_gap" in honest.passed


# ----------------------------------------------------------------------
# Clean data
# ----------------------------------------------------------------------


def _clean_cases():
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    cases = []
    for name, loader in (("cancer", load_breast_cancer), ("wine", load_wine), ("iris", load_iris)):
        data = loader(as_frame=True)
        features = data.data.iloc[:, :12]
        cases.append((name, logreg, features, data.target.to_numpy()))
        cases.append((name + "-tree", _tree(), features, data.target.to_numpy()))
    diabetes = load_diabetes(as_frame=True)
    cases.append(("diabetes", Ridge(), diabetes.data, diabetes.target.to_numpy()))
    X, y = _base()
    cases.append(("synthetic", LogisticRegression(), X, y))
    rng = np.random.default_rng(0)
    cases.append(("noise", _tree(), X, rng.integers(0, 2, len(X))))
    return cases


@pytest.mark.parametrize("case", _clean_cases(), ids=lambda c: c[0])
def test_clean_data_gives_no_high_finding(case):
    _name, estimator, X, y = case
    report = leak_check(estimator, X, y)
    assert not report.by_severity("high"), str(report)
    assert not report.by_severity("medium"), str(report)


def test_clean_data_with_random_groups_and_ids():
    X, y = _base()
    rng = np.random.default_rng(5)
    X.insert(0, "id", rng.integers(0, 150, len(X)))
    X["g"] = rng.integers(0, 40, len(X))
    X["t"] = rng.permutation(len(X))
    report = leak_check(LogisticRegression(), X, y, id_col="id", group_col="g", time_col="t")
    assert not report.by_severity("high") and not report.by_severity("medium"), str(report)
    # Structure without an effect is still reported, as a fact of low severity
    assert {f.check for f in report.findings} <= {"ids", "groups"}


def test_few_distinct_values_are_not_called_copies():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 3, size=(500, 3)), columns=list("abc"))
    y = ((X["a"] + X["b"] > 2) ^ (rng.random(500) < 0.1)).astype(int).to_numpy()
    report = leak_check(_tree(), X, y)
    assert "few distinct values" in report.skipped["duplicates"]
    assert report.max_severity is None


def test_field_filled_in_after_the_outcome_is_found():
    """A strong, not perfect, column that the other columns cannot match (medium)."""
    X, y = _base(600)
    rng = np.random.default_rng(4)
    right = rng.random(len(X)) < 0.965
    X["discharge_note"] = np.where((y == 1) == right, "yes", "no")
    estimator = make_pipeline(
        make_column_transformer((OrdinalEncoder(), ["discharge_note"]), remainder="passthrough"),
        LogisticRegression(),
    )
    f = _finding(leak_check(estimator, X, y), "target_proxy")
    assert f.severity == "medium"
    assert f.evidence["column"] == "discharge_note"
    assert 0.9 < f.evidence["skill_alone"] < 0.98


def test_strong_feature_among_equals_is_no_finding():
    """Breast cancer: three columns with a skill above 0.9, none stands out."""
    data = load_breast_cancer(as_frame=True)
    report = leak_check(_tree(), data.data, data.target.to_numpy(), checks=["target_proxy"])
    assert report.passed == ["target_proxy"]


# ----------------------------------------------------------------------
# Wrappers, report, arguments
# ----------------------------------------------------------------------


def test_fitted_and_unfitted_wrappers_give_the_same_report():
    X, y = _base()
    X.insert(0, "id", np.arange(len(X)))
    wrapper = OOSClassifier(LogisticRegression(), id_col="id", random_state=0)
    unfitted = leak_check(wrapper, X, y)
    assert not hasattr(wrapper, "models_")
    fitted = leak_check(clone_fit(wrapper, X, y), X, y)
    assert unfitted.scores == fitted.scores
    assert unfitted.to_dict()["findings"] == fitted.to_dict()["findings"]
    assert "routing" in fitted.passed
    assert "folds of the OOSClassifier" in str(fitted)


def clone_fit(wrapper, X, y):
    from sklearn.base import clone

    return clone(wrapper).fit(X, y)


def test_calibrated_wrapper_and_regressor_are_supported():
    X, y = _base()
    X.insert(0, "id", np.arange(len(X)))
    calibrated = OOSCalibratedClassifier(LogisticRegression(), id_col="id", random_state=0)
    report = leak_check(calibrated, X, y)
    assert report.max_severity is None
    target = X["f0"].to_numpy() * 2 + np.random.default_rng(0).normal(size=len(X))
    report = leak_check(OOSRegressor(Ridge(), id_col="id", random_state=0), X, target)
    assert report.scores["metric"] == "r2" and report.max_severity is None


def test_search_inside_the_folds_is_supported():
    X, y = _base(200)
    X.insert(0, "id", np.arange(len(X)))
    search = OOSSearch(
        LogisticRegression(), {"C": [0.1, 1.0]}, inner_cv=3, id_col="id", random_state=0
    )
    report = leak_check(search, X, y, claimed_score=0.99)
    assert "routing" in report.passed
    assert [f.check for f in report.findings] == ["score_gap"]
    # The optimistic score of the search is within what the folds explain
    fitted = clone(search).fit(X, y)
    report = leak_check(fitted, X, y, claimed_score=fitted.optimistic_score_)
    assert report.max_severity is None


def test_pipeline_fits_its_steps_inside_the_folds():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, 60)), columns=[f"f{i}" for i in range(60)])
    X.insert(0, "id", np.arange(n))
    y = rng.integers(0, 2, n)
    pipe = OOSPipeline(
        [("select", SelectKBest(f_classif, k=5)), ("model", LogisticRegression())],
        id_col="id",
        random_state=0,
    )
    report = leak_check(pipe, X, y)
    assert "pipeline" in report.passed
    assert not [f for f in report.findings if f.severity in FOUND]
    # Selected inside the folds, noise features predict nothing
    assert abs(report.scores["evaluated"] - 0.5) < 0.1


_LEGACY_PIPELINE = """
import sys, warnings, joblib, numpy as np, pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
import outofsample as oos
rng = np.random.default_rng(0)
n = 300
X = pd.DataFrame(rng.normal(size=(n, 60)), columns=[f"f{i}" for i in range(60)])
X.insert(0, "id", np.arange(n))
y = rng.integers(0, 2, n)
pipe = oos.OOSPipeline(
    [("select", SelectKBest(f_classif, k=5)), ("model", LogisticRegression())],
    id_col="id", random_state=0, strict=False, nested=False,
)
warnings.simplefilter("ignore")
pipe.fit(X, y)
joblib.dump((pipe, X, y), sys.argv[1])
"""


@pytest.mark.skipif(not os.environ.get("OUTOFSAMPLE_1_1_0"), reason="OUTOFSAMPLE_1_1_0 is not set")
def test_target_step_fitted_outside_the_folds_is_found(tmp_path):
    """A pipeline saved by 1.1.0 whose feature selection was not nested."""
    path = tmp_path / "pipe.joblib"
    subprocess.run(
        [sys.executable, "-c", _LEGACY_PIPELINE, str(path)],
        check=True,
        env={**os.environ, "PYTHONPATH": os.environ["OUTOFSAMPLE_1_1_0"]},
    )
    pipe, X, y = joblib.load(path)
    report = leak_check(pipe, X, y)
    f = _finding(report, "pipeline")
    # A fact, whatever it did to the score (here the target is noise and the
    # second-order leak does not raise the score)
    assert f.proven and f.severity in FOUND
    assert f.evidence["steps"] == ["select"]
    assert abs(np.mean(f.evidence["reference_scores"]) - 0.5) < 0.1


def test_text_report_is_short_and_structured():
    X, y, who = _entities()
    X.insert(0, "id", who)
    report = leak_check(_tree(), X, y, id_col="id")
    assert isinstance(report, LeakReport)
    assert all(isinstance(f, LeakFinding) for f in report.findings)
    text = str(report)
    lines = text.splitlines()
    assert lines[0] == "Leak check, 600 rows: 1 high"
    assert len(lines) <= 10 and max(map(len, lines)) <= 200
    assert "HIGH   ids:" in text and "Do:" in text and "Passed:" in text
    frame = report.to_frame()
    assert list(frame["check"]) == [f.check for f in report.findings]
    assert report.to_dict()["findings"][0]["severity"] == "high"
    assert report.max_severity == "high"


def test_same_seed_same_report():
    X, y, who = _entities()
    X["g"] = who
    a = leak_check(_tree(), X, y, group_col="g", random_state=3)
    b = leak_check(_tree(), X, y, group_col="g", random_state=3)
    assert a.to_dict() == b.to_dict()


def test_n_jobs_gives_the_same_report():
    X, y, who = _entities()
    X["g"] = who
    a = leak_check(_tree(), X, y, group_col="g")
    b = leak_check(_tree(), X, y, group_col="g", n_jobs=2)
    assert a.to_dict() == b.to_dict()


def test_strict_raises_on_high_severity():
    X, y, who = _entities()
    X["g"] = who
    with pytest.raises(ValueError, match="high-severity"):
        leak_check(_tree(), X, y, group_col="g", strict=True)


def test_checks_can_be_selected():
    X, y, who = _entities()
    X["g"] = who
    report = leak_check(_tree(), X, y, group_col="g", checks=["duplicates"])
    assert report.passed == ["duplicates"] and not report.findings
    with pytest.raises(ValueError, match="unknown checks"):
        leak_check(_tree(), X, y, checks=["nonsense"])


def test_arrays_strings_and_scoring():
    data = load_iris()
    labels = data.target_names[data.target]
    report = leak_check(DecisionTreeClassifier(random_state=0), data.data, labels)
    assert report.scores["metric"] == "accuracy"
    report = leak_check(
        LogisticRegression(max_iter=500),
        data.data,
        labels,
        scoring="balanced_accuracy",
        checks=["duplicates"],
    )
    assert report.scores["metric"] == "balanced_accuracy"

    def hits(y_true, y_pred):
        return float(np.mean(y_true == y_pred))

    custom = leak_check(
        LogisticRegression(max_iter=500), data.data, labels, scoring=hits, checks=["duplicates"]
    )
    assert custom.scores["metric"] == "hits"
    with pytest.raises(ValueError, match="scoring"):
        leak_check(Ridge(), data.data, data.target.astype(float), scoring="roc_auc")


def test_invalid_arguments():
    X, y = _base(100)
    for kwargs, match in (
        ({"alpha": 0}, "alpha"),
        ({"tolerance": -1}, "tolerance"),
        ({"n_permutations": 1}, "n_permutations"),
        ({"cv": 1}, "cv"),
        ({"group_col": "nope"}, "not found"),
        ({"time_col": "nope"}, "not found"),
    ):
        with pytest.raises(ValueError, match=match):
            leak_check(LogisticRegression(), X, y, **kwargs)
    from outofsample import OOSTransformer

    with pytest.raises(TypeError, match="OOSTransformer"):
        leak_check(OOSTransformer(StandardScaler(), id_col=None), X, y)


def test_p_value_counts_both_looks():
    """The test may look a second time with more runs, so every p-value is doubled."""
    X, y = _base(200)
    X["g"] = np.repeat(np.arange(50), 4)
    report = leak_check(
        LogisticRegression(), X, y, group_col="g", checks=["groups"], n_permutations=20
    )
    (finding,) = report.findings
    reference = np.array(finding.evidence["reference_scores"])
    r = len(reference)
    n_scores = 1 if r == 20 else 3  # after the second look
    spread = reference.std(ddof=1) * np.sqrt(1 / n_scores + 1 / r)
    t = (reference.mean() - finding.evidence["score_whole_units"]) / spread
    assert finding.p_value == pytest.approx(min(1, 2 * stats.t.sf(t, r - 1)))
    assert 0.001 < finding.p_value < 1
