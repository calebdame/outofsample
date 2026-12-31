"""``cv=TimeFolds(...)``: no score depends on the row's own time block or its future."""

import warnings
from functools import cache

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    OOSStackingRegressor,
    OOSTransformer,
    SHAPWrapper,
    TimeFolds,
    get_untrusted_types,
    load_model,
    predict_oos,
    routing_report,
    save_model,
)
from outofsample._time import plan_folds

pytestmark = pytest.mark.filterwarnings("ignore:.*from the start of the training period")

DAYS = pd.date_range("2024-01-01", periods=300, freq="D")


def _tree():
    return DecisionTreeClassifier(max_depth=4, random_state=0)


def _tree_reg():
    return DecisionTreeRegressor(max_depth=4, random_state=0)


# name -> (constructor, method, number of leading blocks without a score)
WRAPPERS = {
    "classifier": (lambda **k: OOSClassifier(_tree(), **k), "predict_proba", 1),
    "regressor": (lambda **k: OOSRegressor(_tree_reg(), **k), "predict", 1),
    "transformer": (lambda **k: OOSTransformer(StandardScaler(), **k), "transform", 1),
    "calibrated": (
        lambda **k: OOSCalibratedClassifier(_tree(), **k),
        "predict_proba",
        2,
    ),
    "venn_abers": (
        lambda **k: OOSCalibratedClassifier(_tree(), calibration_method="venn-abers", **k),
        "predict_proba_interval",
        2,
    ),
    "conformal": (
        lambda **k: OOSConformalRegressor(_tree_reg(), alpha=0.2, **k),
        "predict_interval",
        2,
    ),
    "mondrian": (
        lambda **k: OOSConformalRegressor(
            _tree_reg(), alpha=0.2, mondrian="b", mondrian_bins=2, **k
        ),
        "predict_interval",
        2,
    ),
    "cqr": (
        lambda **k: OOSConformalQuantileRegressor(
            lower_estimator=_tree_reg(), upper_estimator=_tree_reg(), alpha=0.2, **k
        ),
        "predict_interval",
        2,
    ),
    "stacking": (
        lambda **k: OOSStackingClassifier(
            [("t", _tree()), ("lr", LogisticRegression())], passthrough=True, **k
        ),
        "predict_proba",
        2,
    ),
    "stacking_regressor": (
        lambda **k: OOSStackingRegressor([("t", _tree_reg())], **k),
        "predict",
        2,
    ),
    "pipeline": (
        lambda **k: OOSPipeline([("s", StandardScaler()), ("t", _tree())], **k),
        "predict_proba",
        1,
    ),
    "pipeline_calibrated": (
        lambda **k: OOSPipeline(
            [("s", StandardScaler()), ("t", OOSCalibratedClassifier(_tree()))], **k
        ),
        "predict_proba",
        2,
    ),
}


def _data(n=300, seed=0):
    """Shuffled rows, one per day, with a binary target."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, 3), columns=list("abc"))
    X["date"] = DAYS[:n]
    X["id"] = [f"r{i}" for i in range(n)]
    y = (X["a"] + rng.randn(n) > 0).astype(int).to_numpy()
    order = rng.permutation(n)
    return X.iloc[order].reset_index(drop=True), y[order]


def _fit(name, X, y, **kwargs):
    make, method, _n = WRAPPERS[name]
    kwargs = {"cv": TimeFolds("date", 4), "random_state": 0, **kwargs}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mondrian bins|Some conformal")
        model = make(**kwargs).fit(X, y)
    return model, lambda frame: np.asarray(getattr(model, method)(frame), dtype=float)


@cache
def _fitted(name):
    """Model on the standard data; for tests that do not change it."""
    X, y = _data()
    return X, *_fit(name, X, y)


def _block(X, cv=None):
    """0 for the first block, k + 1 for the rows of fold k."""
    cv = cv or TimeFolds("date", 4)
    _splits, plan = plan_folds(cv, X["date"], np.arange(len(X)), None)
    return np.searchsorted(pd.to_datetime(plan["starts"], unit="us"), X["date"], side="right")


class TestSplits:
    def test_only_earlier_rows_and_equal_times_together(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"date": rng.choice(DAYS[:40], 500)})
        cv = TimeFolds("date", 5)
        seen = []
        for train, test in cv.split(X):
            assert X["date"].iloc[train].max() < X["date"].iloc[test].min()
            seen.extend(test)
            assert 50 < len(test) < 120
        assert len(seen) == len(set(seen))
        assert cv.get_n_splits() == 5 == len(list(cv.split(X)))
        blocks = [set(X["date"].iloc[test]) for _train, test in cv.split(X)]
        assert all(not a & b for i, a in enumerate(blocks) for b in blocks[i + 1 :])

    @pytest.mark.parametrize("numeric", [False, True])
    def test_gap_and_window(self, numeric):
        X = pd.DataFrame({"t": np.arange(300) if numeric else DAYS})
        gap, window = (7, 60) if numeric else ("7D", pd.Timedelta(days=60))
        for train, test in TimeFolds("t", 4, gap=gap, window=window).split(X):
            assert test.min() - train.max() == 8
            assert train.max() - train.min() + 1 == min(60, test.min() - 7)

    def test_one_dominant_time(self):
        X = pd.DataFrame({"t": np.r_[np.zeros(500), 1, 2, 3]})
        folds = list(TimeFolds("t", 3).split(X))
        assert [test.tolist() for _train, test in folds] == [[500], [501], [502]]
        X = pd.DataFrame({"t": np.r_[0, 1, 2, np.full(500, 3)]})
        assert [len(test) for _train, test in TimeFolds("t", 3).split(X)] == [1, 1, 500]

    @pytest.mark.parametrize(
        ("times", "kwargs", "match"),
        [
            (["2024-01-01"] * 20, {}, "pandas.to_datetime"),
            ([1.0, np.nan] * 10, {}, "10 missing values"),
            ([True, False] * 10, {}, "must hold dates"),
            ([1, 2] * 10, {}, "at least 4 distinct times, got 2"),
            (np.arange(20), {"gap": "3D"}, "gap must be a number"),
            (DAYS[:20], {"gap": 3}, "gap must be a duration"),
            (DAYS[:20], {"window": "-3D"}, "window must be positive"),
            (DAYS[:20], {"gap": "10D"}, "has no training rows"),
        ],
    )
    def test_invalid(self, times, kwargs, match):
        with pytest.raises(ValueError, match=match):
            list(TimeFolds("t", 3, **kwargs).split(pd.DataFrame({"t": times})))

    def test_invalid_constructor_and_column(self):
        with pytest.raises(ValueError, match="n_splits"):
            TimeFolds("t", 0)
        with pytest.raises(ValueError, match="not found"):
            list(TimeFolds("t").split(np.zeros((5, 2))))

    def test_with_scikit_learn(self):
        X, y = _data()
        splits = list(TimeFolds("date", 3).split(X))
        scores = cross_val_score(LogisticRegression(), X[["a", "b"]], y, cv=splits)
        assert len(scores) == 3


@pytest.mark.parametrize("name", WRAPPERS)
class TestEveryWrapper:
    def test_scores_do_not_depend_on_the_present_or_future(self, name):
        """Replace features and targets from some block on: earlier scores stay."""
        X, y = _data()
        rng = np.random.RandomState(1)
        block = _block(X)
        _model, score = _fit(name, X, y)
        before = score(X)
        for first_changed in (2, 3, 4):
            changed = block >= first_changed
            y_new = np.where(changed, rng.randint(0, 2, 300), y)
            X_new = X.copy()
            # The Mondrian bins are quantiles of the feature over all rows
            later = block > (4 if name == "mondrian" else first_changed)
            X_new.loc[later, ["a", "b", "c"]] = 5 + rng.randn(later.sum(), 3)
            _model, score = _fit(name, X_new, y_new)
            same = block <= first_changed
            if WRAPPERS[name][0]().__class__ is OOSTransformer:
                same = block < first_changed  # features of the block itself changed
            np.testing.assert_array_equal(score(X_new)[same], before[same])

    def test_missing_scores_and_routing(self, name):
        X, model, score = _fitted(name)
        block = _block(X)
        with pytest.warns(UserWarning, match="from the start of the training period"):
            out = score(X)
        missing = np.isnan(out.reshape(300, -1)).any(axis=1)
        np.testing.assert_array_equal(missing, block < WRAPPERS[name][2])
        report = routing_report(model, X)
        assert report == model.last_routing_
        assert report["n_unscored"] == missing.sum()
        assert report["n_seen"] == 300 - missing.sum()
        assert report["n_general"] == 0
        # Only rows without a score
        assert np.isnan(score(X[block == 0])).all()

    def test_new_rows_use_the_model_of_their_time(self, name):
        X, model, score = _fitted(name)
        block = _block(X)
        known = score(X)
        np.testing.assert_array_equal(score(X.assign(id=X["id"] + "new")), known)
        assert model.last_routing_["n_general"] == 0
        # After the training period: the general model
        future = X.assign(id=X["id"] + "new", date=X["date"] + pd.Timedelta(days=1000))
        assert np.isfinite(score(future)).all()
        assert model.last_routing_["n_general"] == 300
        # Known rows need no time, new ones do
        no_time = X.drop(columns="date")
        np.testing.assert_array_equal(score(no_time), known)
        with pytest.raises(ValueError, match="X has no time column"):
            score(no_time.assign(id=X["id"] + "new"))
        assert (block > 0).any()

    def test_save_and_load(self, name, tmp_path):
        fmt = ("joblib", "skops", "pickle")[list(WRAPPERS).index(name) % 3]
        if fmt == "skops":
            pytest.importorskip("skops")
        X, model, score = _fitted(name)
        both = pd.concat([X, X.assign(id=X["id"] + "new", date=X["date"] + pd.Timedelta("100D"))])
        if fmt == "pickle":
            joblib.dump(model, tmp_path / "m")
            loaded = joblib.load(tmp_path / "m")
        else:
            save_model(model, tmp_path, format=fmt)
            trusted = get_untrusted_types(tmp_path) if fmt == "skops" else None
            loaded = load_model(tmp_path, trusted=trusted)
        method = WRAPPERS[name][1]
        np.testing.assert_array_equal(
            np.asarray(getattr(loaded, method)(both), dtype=float), score(both)
        )

    def test_groups(self, name):
        """Own past does not count: flip the targets of some groups."""
        if WRAPPERS[name][2] == 2 and "conformal" not in name and name not in ("cqr", "mondrian"):
            pytest.skip("scores of other rows, from models that saw the group, are used")
        rng = np.random.RandomState(0)
        X, y = _data()
        X["grp"] = rng.randint(0, 150, 300)
        kwargs = {"cv": TimeFolds("date", 3), "group_col": "grp"}
        _model, score = _fit(name, X, y, **kwargs)
        before = score(X)
        for group in range(6):
            own = (X["grp"] == group).to_numpy()
            _model, score = _fit(name, X, np.where(own, 1 - y, y), **kwargs)
            if name in ("conformal", "mondrian", "cqr"):
                # The margin counts all earlier residuals; the centre must not move
                centre = score(X)[own].mean(axis=1)
                np.testing.assert_allclose(centre, before[own].mean(axis=1), atol=0.35)
            else:
                np.testing.assert_array_equal(score(X)[own], before[own])


class TestKnownGroups:
    @staticmethod
    def _panel():
        """Groups 0-39 with rows in one or two of the four blocks."""
        X = pd.DataFrame({"date": np.repeat(DAYS[:40], 5), "id": np.arange(200)})
        X["grp"] = np.r_[np.arange(100) // 5, 20 + np.arange(100) // 5]
        X.loc[150:154, "grp"] = 0  # group 0: block 0 and block 3
        rng = np.random.RandomState(0)
        X["a"] = rng.randn(200)
        return X, rng.randint(0, 2, 200)

    def test_future_rows(self):
        X, y = self._panel()
        model = OOSClassifier(_tree(), cv=TimeFolds("date", 3), group_col="grp").fit(X, y)
        new = pd.DataFrame(
            {
                "a": 0.0,
                "id": np.arange(1000, 1004),
                "date": DAYS[100],
                # held out in the last fold; only in the first block; block 2; unknown
                "grp": [0, 5, 22, 999],
            }
        )
        folds = model._route(new)
        assert folds.tolist() == [2, -1, 1, -1]

    def test_new_row_of_a_known_group_inside_the_period(self):
        X, y = self._panel()
        model = OOSClassifier(_tree(), cv=TimeFolds("date", 3), group_col="grp").fit(X, y)
        new = pd.DataFrame({"a": 0.0, "id": [1000, 1001], "date": DAYS[25], "grp": [0, 999]})
        # Block 2 (fold 1) was trained on group 0, and no earlier fold held it out
        assert model._route(new).tolist() == [-2, 1]

    def test_repeated_ids(self):
        X, y = _data()
        X["id"] = np.arange(300) // 2
        model = OOSClassifier(_tree(), cv=TimeFolds("date", 3)).fit(X, y)
        for (train, test), fold in zip(model.cv.split(X, groups=X["id"]), range(3), strict=True):
            assert not set(X["id"].iloc[train]) & set(X["id"].iloc[test])
            np.testing.assert_array_equal(model.oos_index_[fold], test)
        scored = np.concatenate(model.oos_index_)
        expected = np.concatenate(model._oos_raw_probs_)
        np.testing.assert_array_equal(model.predict_proba(X)[scored], expected)

    def test_groups_in_every_block_are_refused(self):
        X, y = _data()
        X["grp"] = np.arange(300) % 3
        with pytest.raises(ValueError, match="Without group_col the past"):
            OOSClassifier(_tree(), cv=TimeFolds("date", 3), group_col="grp").fit(X, y)


def test_drift_random_folds_look_too_good():
    """The relation between feature and target rotates over time."""
    rng = np.random.RandomState(0)
    n = 3000
    t = np.arange(n) / n
    X = pd.DataFrame(rng.randn(n, 2), columns=["a", "b"])
    X["season"] = t + 0.002 * rng.randn(n)  # lets a flexible model memorise the period
    angle = 12 * t
    y = (np.cos(angle) * X["a"] + np.sin(angle) * X["b"] > 0).astype(int).to_numpy()
    X["id"], X["t"] = np.arange(n), t
    past, future = X[:2500], X[2500:]
    scaled = KNeighborsClassifier(15)
    holdout = OOSClassifier(scaled, random_state=0).fit(past, y[:2500]).score(future, y[2500:])
    random = OOSClassifier(scaled, random_state=0).fit(past, y[:2500]).score(past, y[:2500])
    timed = OOSClassifier(scaled, cv=TimeFolds("t", 5)).fit(past, y[:2500]).score(past, y[:2500])
    assert random > holdout + 0.1
    assert abs(timed - holdout) < 0.1


class TestDetails:
    def test_scores_and_metrics_use_scored_rows(self):
        X, y = _data()
        model = OOSClassifier(_tree(), cv=TimeFolds("date", 4)).fit(X, y)
        block = _block(X)
        predictions = model.predict(X)
        assert np.isnan(predictions[block == 0]).all()
        accuracy = accuracy_score(y[block > 0], predictions[block > 0].astype(int))
        assert model.score(X, y) == accuracy == model.cv_results_["overall"]["accuracy"]
        target = y + X["a"].to_numpy()
        reg = OOSRegressor(Ridge(), cv=TimeFolds("date", 4)).fit(X, target)
        expected = r2_score(target[block > 0], reg.predict(X)[block > 0])
        assert reg.score(X, target) == pytest.approx(expected)

    def test_string_labels(self):
        X, y = _data()
        labels = np.array(["no", "yes"])[y]
        for wrapper in (OOSClassifier, OOSCalibratedClassifier):
            model = wrapper(_tree(), cv=TimeFolds("date", 4)).fit(X, labels)
            predictions = model.predict(X)
            assert set(predictions[pd.notna(predictions)]) == {"no", "yes"}
            assert 0.4 < model.score(X, labels) < 1

    def test_prediction_sets(self):
        X, y = _data()
        model = OOSConformalClassifier(_tree(), cv=TimeFolds("date", 4), alpha=0.2).fit(X, y)
        block = _block(X)
        sets = model.predict_set(X)
        assert sets[block < 2].all()  # nothing is known about these rows
        assert 0.7 < model.coverage(X, y) < 0.95

    def test_coverage_without_drift(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"a": rng.randn(3000), "t": np.arange(3000), "id": np.arange(3000)})
        y = X["a"] + rng.randn(3000)
        for wrapper in (
            OOSConformalRegressor(LinearRegression()),
            OOSConformalQuantileRegressor(
                lower_estimator=LinearRegression(), upper_estimator=LinearRegression()
            ),
        ):
            model = wrapper.set_params(cv=TimeFolds("t", 5), alpha=0.1).fit(X, y)
            assert model.coverage(X, y) == pytest.approx(0.9, abs=0.02)
            assert model.coverage(X, y, alpha=0.3) == pytest.approx(0.7, abs=0.03)
        model = OOSConformalRegressor(LinearRegression(), cv=TimeFolds("t", 5)).fit(X, y)
        assert (model.coverage_curve(X, y)["mean_width"] > 0).all()
        assert model.conditional_coverage(X, y, by="a", bins=4)["n"].sum() == 2000

    def test_time_column_is_no_feature(self):
        X, y = _data()
        model = OOSClassifier(_tree(), cv=TimeFolds("date")).fit(X, y)
        assert list(model.feature_names_in_) == ["a", "b", "c"]
        result = predict_oos(_tree(), X, y, cv=TimeFolds("date"))
        assert len(result["predictions"]) == (_block(X, TimeFolds("date")) > 0).sum()

    def test_rolling_window_applies_to_the_general_model(self):
        X, y = _data()
        cv = TimeFolds("date", 3, window="50D")
        model = OOSRegressor(LinearRegression(), cv=cv).fit(X, y)
        recent = X["date"] >= X["date"].max() - pd.Timedelta(days=50)
        expected = LinearRegression().fit(X.loc[recent, ["a", "b", "c"]], y[recent])
        np.testing.assert_allclose(model.general_model_.coef_, expected.coef_)

    @pytest.mark.parametrize(
        "times",
        [
            DAYS.tz_localize("Europe/Paris"),
            pd.period_range("1900", periods=300, freq="M"),
            np.array([d.date() for d in DAYS], dtype=object),
            np.arange(300) * 0.5,
            pd.array(np.arange(300), dtype="Int64"),
        ],
        ids=["aware", "period", "date", "float", "nullable"],
    )
    def test_time_types(self, times):
        X = pd.DataFrame({"a": np.random.RandomState(0).randn(300), "date": times})
        X["id"] = np.arange(300)
        model = OOSRegressor(Ridge(), cv=TimeFolds("date", 3)).fit(X, X["a"])
        assert np.isnan(model.predict(X)).sum() == 75
        with pytest.raises(ValueError, match=r"time column is .* but was .* in fit"):
            numeric = isinstance(times, np.ndarray) and times.dtype.kind == "f"
            numeric = numeric or isinstance(times, pd.arrays.IntegerArray)
            model.predict(X.assign(date=DAYS if numeric else np.arange(300)))

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda cv: OOSCalibratedClassifier(_tree(), calibration_cv=3, cv=cv), "'cross'"),
            (lambda cv: OOSConformalRegressor(_tree_reg(), normalize=True, cv=cv), "normalize"),
            (lambda cv: OOSConformalRegressor(_tree_reg(), conformal_cv=2, cv=cv), "conformal_cv"),
            (
                lambda cv: OOSConformalRegressor(_tree_reg(), interval_method="cv_plus", cv=cv),
                "cv_plus",
            ),
            (lambda cv: OOSPUClassifier(_tree(), cv=cv), "does not support cv=TimeFolds"),
        ],
    )
    def test_unsupported(self, make, match):
        X, y = _data()
        with pytest.raises(ValueError, match=match):
            make(TimeFolds("date")).fit(X, y)

    @pytest.mark.extras
    def test_refresh_shap_and_missing_column(self):
        X, y = _data()
        model = OOSClassifier(_tree(), cv=TimeFolds("date")).fit(X, y)
        with pytest.raises(ValueError, match="refresh does not support"):
            model.refresh(X, y)
        pytest.importorskip("shap")
        with pytest.raises(ValueError, match="shap_values does not support"):
            SHAPWrapper(model).shap_values(X[["a", "b", "c"]], X["id"])

    def test_time_column_must_exist(self):
        X, y = _data()
        with pytest.raises(ValueError, match="time_col 'when' not found"):
            OOSClassifier(_tree(), cv=TimeFolds("when")).fit(X, y)

    def test_not_strict_without_the_time_column(self):
        X, y = _data()
        model = OOSClassifier(_tree(), cv=TimeFolds("date"), strict=False).fit(X, y)
        with pytest.warns(UserWarning, match="X has no time column"):
            model.predict(X.drop(columns="date").assign(id=X["id"] + "new"))
        assert model.last_routing_["n_general"] == 300
