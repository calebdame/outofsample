"""The newer features work together: repeats, new rows, time folds, searches and row checks."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSRepeated,
    OOSSearch,
    OOSStackingClassifier,
    OOSThresholdClassifier,
    TimeFolds,
    leak_check,
    model_report,
    suspicious_rows,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


@pytest.fixture(scope="module")
def data():
    """Features, a time column, a target, and 25 rows whose target is wrong."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(500, 3), columns=list("abc"))
    signal = (2 * X["a"] + X["b"] + 0.5 * rng.randn(500)).to_numpy()
    return X, signal, rng.choice(500, 25, replace=False)


LR = LogisticRegression()
TIME = TimeFolds("t", n_splits=5)
PIPE = OOSPipeline([("scale", StandardScaler()), ("lr", LR)])
CLASSIFIERS = {
    "average": OOSClassifier(LR, new_rows="average"),
    "repeated": OOSRepeated(LR, 3),
    "repeated_calibrated": OOSRepeated(OOSCalibratedClassifier(LR), 3),
    "repeated_pipeline": OOSRepeated(PIPE, 3),
    "search": OOSSearch(LR, {"C": [0.1, 1.0]}),
    "time_pipeline": OOSPipeline([("scale", StandardScaler()), ("lr", LR)], cv=TIME),
    "time_stacking": OOSStackingClassifier([("lr", LR)], cv=TIME),
    "time_search": OOSSearch(LR, {"C": [0.1, 1.0]}, cv=TIME),
}
REGRESSORS = {
    "average": OOSRegressor(LinearRegression(), new_rows="average"),
    "repeated": OOSRepeated(LinearRegression(), 3),
    "cv_plus": OOSConformalRegressor(
        LinearRegression(), interval_method="cv_plus", new_rows="average"
    ),
    "time": OOSRegressor(LinearRegression(), cv=TIME),
}


def _frame(X, name, ids):
    X = X.assign(t=np.arange(len(X))) if name.startswith("time") else X
    return X.assign(id=np.arange(len(X))) if ids else X


class TestSuspiciousRows:
    @pytest.mark.parametrize("ids", [True, False])
    @pytest.mark.parametrize("name", CLASSIFIERS)
    def test_wrong_labels(self, data, name, ids):
        X, signal, wrong = data
        y = (signal > 0).astype(int)
        y[wrong] = 1 - y[wrong]
        frame = _frame(X, name, ids)
        model = CLASSIFIERS[name].set_params(id_col="id" if ids else None, random_state=0)
        table = suspicious_rows(model.fit(frame, y), frame, y)
        self._check(table, name, wrong)

    @pytest.mark.parametrize("name", REGRESSORS)
    def test_wrong_targets(self, data, name):
        X, signal, wrong = data
        y = signal.copy()
        y[wrong] += 8
        frame = _frame(X, name, ids=True)
        model = REGRESSORS[name].set_params(random_state=0)
        self._check(suspicious_rows(model.fit(frame, y), frame, y), name, wrong)

    @staticmethod
    def _check(table, name, wrong):
        if name.startswith("time"):
            assert 0 < table.attrs["n_unscored"] <= 200
            scored = table.index[table["score"].notna()]
            wrong = np.intersect1d(wrong, scored)
        else:
            assert table.attrs["n_unscored"] == 0
        assert np.isin(table.index[: len(wrong)], wrong).mean() > 0.7

    @pytest.mark.parametrize(
        "model", [OOSRepeated(OOSPUClassifier(LR), 2), OOSPipeline([("pu", OOSPUClassifier(LR))])]
    )
    def test_positive_unlabeled_model_is_refused(self, data, model):
        X, signal, _wrong = data
        X, y = _frame(X, "", ids=True), (signal > 0).astype(int)
        with pytest.raises(ValueError, match="does not support positive-unlabeled"):
            suspicious_rows(model.fit(X, y), X, y)


class TestBestCutoff:
    """``OOSThresholdClassifier`` inside the other wrappers."""

    CUT = OOSThresholdClassifier(LR, scoring="f1", n_resamples=20)

    @staticmethod
    def _data(data):
        X, signal, _wrong = data
        return _frame(X, "", ids=True), (signal > 2).astype(int)

    def test_last_step_of_a_pipeline(self, data):
        X, y = self._data(data)
        pipe = OOSPipeline([("s", StandardScaler()), ("c", self.CUT)], random_state=0).fit(X, y)
        cut = pipe.final_estimator_.best_threshold_
        assert cut != 0.5
        for frame in (X, X.assign(id=X["id"] + 1000)):
            expected = pipe.predict_proba(frame)[:, 1] >= cut
            np.testing.assert_array_equal(pipe.predict(frame), expected.astype(int))

    def test_search(self, data):
        X, y = self._data(data)
        search = OOSSearch(self.CUT, {"C": [1e-4, 1.0]}, random_state=0).fit(X, y)
        assert search.best_params_ == {"C": 1.0}
        cut = search.final_estimator_.best_threshold_
        expected = search.predict_proba(X)[:, 1] >= cut
        np.testing.assert_array_equal(search.predict(X), expected.astype(int))

    def test_repeats_vote(self, data):
        X, y = self._data(data)
        for wrapper in (self.CUT, OOSPipeline([("c", self.CUT)])):
            model = OOSRepeated(wrapper, 3, random_state=0).fit(X, y)
            votes = model.predict_repeats(X).sum(axis=0)
            np.testing.assert_array_equal(model.predict(X), (votes >= 2).astype(int))

    def test_average_of_the_fold_models(self, data):
        X, y = self._data(data)
        new = X.assign(id=X["id"] + 1000)
        average = clone(self.CUT).set_params(new_rows="average", random_state=0).fit(X, y)
        assert average.oos_classifier_.general_model_ is None
        plain = OOSClassifier(LR, new_rows="average", random_state=0).fit(X, y)
        np.testing.assert_array_equal(average.predict_proba(new), plain.predict_proba(new))
        expected = plain.predict_proba(new)[:, 1] >= average.best_threshold_
        np.testing.assert_array_equal(average.predict(new), expected.astype(int))


class TestModelReport:
    @pytest.mark.parametrize(
        ("name", "has_training"),
        [
            ("repeated", True),
            ("repeated_pipeline", True),
            ("repeated_calibrated", False),
            ("search", True),
            ("average", False),
        ],
    )
    def test_scores_and_segments(self, data, name, has_training):
        X, signal, _wrong = data
        X, y = _frame(X, "", ids=True), (signal > 0).astype(int)
        model = CLASSIFIERS[name].set_params(id_col="id", random_state=0).fit(X, y)
        report = model_report(model, X, y, segments=np.where(X["a"] > 0, "high", "low"))
        if name.startswith("repeated"):
            overall = model.cv_results_["overall"]
            assert report.scores["out_of_sample"].to_dict() == overall
            assert overall["accuracy"] == model.score(X, y)
            # 3 repeats of 5 folds, which make up the scores of the repeats
            assert len(model.cv_results_["folds"]) == 15
            for r, repeat in enumerate(model.cv_results_["repeats"]):
                folds = [f["accuracy"] for f in model.cv_results_["folds"][5 * r : 5 * r + 5]]
                assert repeat["accuracy"] == pytest.approx(np.mean(folds))
        assert report.scores["fold_std"].gt(0).all()
        assert list(report.segments.index) == ["high", "low"]
        assert report.segments["n"].sum() == len(X)
        assert ("training scores" not in report.not_applicable) == has_training
        assert report.scores["training"].notna().all() == has_training

    def test_regression(self, data):
        X, signal, _wrong = data
        X = _frame(X, "", ids=True)
        model = OOSRepeated(OOSConformalRegressor(LinearRegression()), 2, random_state=0)
        report = model_report(model.fit(X, signal), X, signal)
        assert report.scores.loc["r2", "out_of_sample"] == model.score(X, signal)
        assert len(model.cv_results_["folds"]) == 10
        assert report.intervals["target_coverage"] == 0.9
        assert report.intervals["coverage"] == model.coverage(X, signal)


class TestLeakCheck:
    @staticmethod
    def _entities():
        """Four near-copies per person, who share their label; the persons are noise."""
        rng = np.random.RandomState(0)
        who = np.repeat(np.arange(60), 4)
        X = pd.DataFrame(rng.randn(60, 3)[who] + 0.01 * rng.randn(240, 3), columns=list("abc"))
        return X.assign(id=np.arange(240), who=who), rng.permutation(np.arange(60) % 2)[who]

    @pytest.mark.parametrize(
        "model",
        [
            OOSRepeated(DecisionTreeClassifier(random_state=0), 2),
            OOSRepeated(OOSClassifier(DecisionTreeClassifier(random_state=0)), 2),
            OOSClassifier(DecisionTreeClassifier(random_state=0), new_rows="average"),
        ],
        ids=["repeated", "repeated_wrapper", "average"],
    )
    def test_groups(self, model):
        X, y = self._entities()
        model = clone(model).set_params(random_state=0)
        report = leak_check(model, X, y, group_col="who", checks=["routing", "groups"])
        assert [(f.check, f.severity) for f in report.findings] == [("groups", "high")]
        assert report.scores["evaluated"] > 0.9 > 0.7 > report.scores["honest"]
        kept = clone(model).set_params(group_col="who")
        report = leak_check(kept, X, y, checks=["routing", "groups"])
        assert not report.findings and report.passed == ["routing", "groups"]

    def test_group_that_only_a_later_repeat_splits(self):
        X, y = self._entities()
        model = OOSRepeated(DecisionTreeClassifier(random_state=0), 2, random_state=0)
        model.fit(X.drop(columns="who"), y)
        first, second = (pd.Series(r.id_to_fold_) for r in model.repeats_)
        # Pairs that the first split keeps together, and mostly not the second
        pairs = first.sort_values(kind="stable").index.to_numpy()[:96].reshape(-1, 2)
        assert (first[pairs[:, 0]].to_numpy() == first[pairs[:, 1]].to_numpy()).all()
        group = np.arange(1000, 1240)
        group[pairs[:, 1]] = group[pairs[:, 0]]
        frame = X.drop(columns="who").assign(pair=group)
        model = OOSRepeated(DecisionTreeClassifier(random_state=0), 2, random_state=0)
        report = leak_check(model, frame, y, group_col="pair", checks=["groups"])
        split = (second[pairs[:, 0]].to_numpy() != second[pairs[:, 1]].to_numpy()).sum()
        assert report.findings[0].evidence["n_units_split"] == split > 0

    def test_legitimate_copies_are_mentioned(self):
        X, y = self._entities()
        X = X.drop(columns=["id", "who"]).iloc[np.repeat(np.arange(0, 240, 2), 2)]
        report = leak_check(
            DecisionTreeClassifier(random_state=0),
            X.reset_index(drop=True),
            np.repeat(y[::2], 2),
            checks=["duplicates"],
        )
        (finding,) = report.findings
        assert "remove the copies" in finding.advice and "legitimate" in finding.advice
