"""An ID matches itself whatever unit, container or type it arrives in."""

import datetime
import pickle
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingRegressor,
    load_model,
    save_model,
)
from outofsample._routing import id_keys, migrate_fitted_state, route_ids
from outofsample._validation import id_kind

N = 90
UTC = datetime.timezone.utc


def _frame(ids, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(len(ids), 3), columns=list("abc"))
    X["id"] = ids
    return X, rng.randint(0, 2, len(ids))


def _clf(**kwargs):
    kwargs = {"id_col": "id", "cv": 3, "random_state": 0, **kwargs}
    return OOSClassifier(DecisionTreeClassifier(random_state=0), **kwargs)


DAYS = pd.date_range("2020-01-01", periods=N, freq="D")
DAY_FORMS = {
    "ns": DAYS.to_numpy().astype("datetime64[ns]"),
    "us": DAYS.to_numpy().astype("datetime64[us]"),
    "s": DAYS.to_numpy().astype("datetime64[s]"),
    "D": DAYS.to_numpy().astype("datetime64[D]"),
    "date": np.array([d.date() for d in DAYS], dtype=object),
    "datetime": np.array([d.to_pydatetime() for d in DAYS], dtype=object),
    "timestamp": np.array(list(DAYS), dtype=object),
}


class TestKeys:
    @pytest.mark.parametrize("form", DAY_FORMS)
    def test_every_form_of_a_day_has_the_same_key(self, form):
        assert id_keys(DAY_FORMS[form]) == [d.to_pydatetime() for d in DAYS]

    def test_nanoseconds_are_kept(self):
        ids = np.array([0, 1, 1000], dtype="datetime64[ns]")
        keys = id_keys(ids)
        assert len(set(keys)) == 3
        assert keys == id_keys(np.array([pd.Timestamp(i) for i in ids], dtype=object))

    def test_aware_datetimes_compare_by_instant(self):
        local = DAYS.tz_localize("America/New_York")
        keys = id_keys(np.array(list(local), dtype=object))
        assert keys == id_keys(np.array(list(local.tz_convert("Asia/Tokyo")), dtype=object))
        assert keys[0] == datetime.datetime(2020, 1, 1, 5, tzinfo=UTC)

    def test_timedelta_units(self):
        ns = np.arange(5).astype("timedelta64[s]").astype("timedelta64[ns]")
        assert id_keys(ns) == [datetime.timedelta(seconds=i) for i in range(5)]
        assert id_keys(ns) == id_keys(np.array([pd.Timedelta(v) for v in ns], dtype=object))

    def test_dates_before_the_nanosecond_range(self):
        assert id_keys(np.array(["1066-10-14"], dtype="datetime64[D]")) == [
            datetime.datetime(1066, 10, 14)
        ]

    def test_unrepresentable_dates_raise(self):
        with pytest.raises(ValueError, match="years 1 to 9999"):
            id_keys(np.array(["20000-01-01"], dtype="datetime64[D]"))

    def test_lists_are_not_coerced(self):
        assert id_kind([b"a", "a"]) == "mixed"
        assert id_keys([2**63, -1]) == [2**63, -1]
        assert id_keys([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]

    @pytest.mark.parametrize(
        ("ids", "kind"),
        [
            (np.array([b"a", b"b"]), "bytes"),
            (DAYS[:3].tz_localize("UTC"), "timezone-aware datetime"),
            (np.array([np.timedelta64(1, "s")], dtype=object), "timedelta"),
            (np.array([datetime.date(2020, 1, 1), pd.Timestamp(0)], dtype=object), "datetime"),
            (np.array(["a", None], dtype=object), "string"),
        ],
    )
    def test_kinds(self, ids, kind):
        assert id_kind(ids) == kind

    def test_route_ids_marks_unseen_ids(self):
        assert route_ids({1: 0, 2: 3}, np.array([2.0, 5.0, 1.0])).tolist() == [3, -1, 0]


class TestUnitChangesBetweenFitAndPredict:
    @pytest.mark.parametrize("predict_form", DAY_FORMS)
    @pytest.mark.parametrize("fit_form", ["ns", "us", "D", "date"])
    def test_training_rows_keep_their_fold(self, fit_form, predict_form):
        X, y = _frame(DAY_FORMS[fit_form])
        model = _clf().fit(X, y)
        feats = X.drop(columns="id")
        preds = model.predict(feats, ids=DAY_FORMS[predict_form])
        assert model.last_routing_["n_general"] == 0
        oos = model.get_oos_predictions()["predictions"]
        np.testing.assert_array_equal(preds[np.concatenate(model.oos_index_)], oos)

    def test_mixed_units_of_one_day_are_duplicates(self):
        ids = np.concatenate([DAY_FORMS["date"], DAY_FORMS["timestamp"]])
        X, y = _frame(ids)
        with pytest.warns(UserWarning, match="Duplicate IDs detected"):
            model = _clf().fit(X, y)
        folds = route_ids(model.id_to_fold_, ids)
        np.testing.assert_array_equal(folds[:N], folds[N:])
        assert len(model.id_to_fold_) == N

    def test_aware_and_naive_do_not_match(self):
        X, y = _frame(DAYS)
        model = _clf().fit(X, y)
        with pytest.raises(ValueError, match="Prediction IDs are timezone-aware datetime"):
            model.predict(X.assign(id=DAYS.tz_localize("UTC")))

    def test_oos_ids_keep_their_type(self):
        X, y = _frame(DAY_FORMS["ns"])
        ids = _clf().fit(X, y).get_oos_predictions()["ids"]
        assert ids.dtype == X["id"].dtype


class TestRefresh:
    @pytest.mark.parametrize("strategy", ["append", "assign"])
    def test_refresh_with_another_unit(self, strategy):
        X, y = _frame(DAY_FORMS["ns"])
        model = _clf().fit(X.iloc[:60], y[:60])
        before = dict(model.id_to_fold_)
        model.refresh(X.assign(id=DAY_FORMS["date"]), y, strategy=strategy)
        assert model.refresh_info_["n_new_ids"] == 30
        assert {k: model.id_to_fold_[k] for k in before} == before
        model.predict(X)
        assert model.last_routing_["n_general"] == 0


class TestRejectedIds:
    @pytest.mark.parametrize(
        "missing",
        [
            pytest.param(np.r_[np.arange(N - 1), np.nan], id="nan"),
            pytest.param([*DAYS[1:], pd.NaT], id="nat"),
            pytest.param([*(f"r{i}" for i in range(N - 1)), None], id="none"),
            pytest.param(pd.array([*range(N - 1), None], dtype="Int64"), id="Int64"),
        ],
    )
    def test_missing_ids(self, missing):
        X, y = _frame(np.arange(N))
        X["id"] = missing
        with pytest.raises(ValueError, match=f"1 of {N} IDs are missing"):
            _clf().fit(X, y)
        with pytest.warns(UserWarning, match="IDs are missing"):
            _clf(strict=False).fit(X, y)
        model = _clf().fit(X.iloc[: N - 1], y[: N - 1])
        with pytest.raises(ValueError, match="IDs are missing"):
            model.predict(X)

    def test_missing_ids_in_every_entry_point(self):
        X, y = _frame(np.r_[np.arange(N - 1), np.nan])
        for model in (
            OOSStackingRegressor([("lr", LinearRegression())], cv=3),
            OOSPUClassifier(LogisticRegression(), method="bagging"),
        ):
            with pytest.raises(ValueError, match="IDs are missing"):
                model.fit(X, y)

    def test_large_float_ids(self):
        """One missing ID turns an int64 column into float64."""
        ids = 1_800_000_000_000_000_000 + np.arange(N)
        X, y = _frame(ids)
        model = _clf().fit(X, y)
        with pytest.raises(ValueError, match="floats of 9007199254740992 or more"):
            model.predict(X.assign(id=ids.astype(float)))
        with pytest.raises(ValueError, match="floats of 9007199254740992 or more"):
            _clf().fit(X.assign(id=ids.astype(float)), y)

    def test_float32_ids_use_their_own_precision(self):
        X, y = _frame(np.arange(N, dtype=np.float32))
        _clf().fit(X, y)
        with pytest.raises(ValueError, match="floats of 16777216 or more"):
            _clf().fit(X.assign(id=(X["id"] + 2**24).astype(np.float32)), y)

    def test_bytes_do_not_match_str(self):
        X, y = _frame([f"r{i}" for i in range(N)])
        model = _clf().fit(X, y)
        with pytest.raises(ValueError, match="Prediction IDs are bytes"):
            model.predict(X.assign(id=[f"r{i}".encode() for i in range(N)]))


ID_FORMS = {
    **{k: DAY_FORMS[k] for k in ("ns", "us", "date")},
    "ns_exact": np.datetime64(1, "ns") + np.arange(N),
    "aware": DAYS.tz_localize("America/New_York"),
    "timedelta": np.arange(N).astype("timedelta64[s]").astype("timedelta64[ns]"),
    "bytes": np.array([f"r{i}".encode() for i in range(N)], dtype=object),
}


class TestPersistence:
    @pytest.mark.parametrize("fmt", ["joblib", "skops"])
    @pytest.mark.parametrize("form", ID_FORMS)
    def test_roundtrip(self, tmp_path, form, fmt):
        if fmt == "skops":
            pytest.importorskip("skops")
        X, y = _frame(ID_FORMS[form])
        models = {
            "base": OOSClassifier(LogisticRegression(), cv=3, random_state=0).fit(X, y),
            "calibrated": OOSCalibratedClassifier(
                LogisticRegression(), cv=3, calibration_cv=2, random_state=0
            ).fit(X, y),
            "bagging": OOSPUClassifier(
                LogisticRegression(), method="bagging", n_bags=5, random_state=0
            ).fit(X, y),
        }
        for name, model in models.items():
            save_model(model, tmp_path, name=name, format=fmt)
            loaded = load_model(tmp_path, name=name, version="v1")
            np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
            assert loaded.last_routing_["n_general"] == 0

    def test_group_map_roundtrip(self, tmp_path):
        X, y = _frame(np.arange(N))
        X["grp"] = np.repeat(DAY_FORMS["ns"][: N // 3], 3)
        model = _clf(group_col="grp").fit(X, y)
        save_model(model, tmp_path)
        assert load_model(tmp_path).group_to_fold_ == model.group_to_fold_


def _as_written_by_1_1_0(model, ids):
    """Replace the routing keys with the ones 1.1.0 stored for ``ids``."""
    model.id_to_fold_ = dict(
        zip(ids.tolist(), route_ids(model.id_to_fold_, ids).tolist(), strict=True)
    )
    model._id_kind_ = "datetime"
    return model


class TestStateOfEarlierVersions:
    @pytest.mark.parametrize("form", ["ns", "us", "D", "date"])
    def test_loaded_map_is_renormalized(self, tmp_path, form):
        ids = DAY_FORMS[form]
        X, y = _frame(ids)
        model = _clf().fit(X, y)
        expected, keys = model.predict(X), dict(model.id_to_fold_)
        _as_written_by_1_1_0(model, ids)
        if form == "ns":
            assert type(next(iter(model.id_to_fold_))) is int

        for restored in (
            pickle.loads(pickle.dumps(model)),
            load_model(save_model(model, tmp_path)),
        ):
            assert restored.id_to_fold_ == keys
            np.testing.assert_array_equal(restored.predict(X), expected)
            assert restored.last_routing_["n_general"] == 0

    def test_subfold_map_with_numpy_keys(self):
        X, y = _frame(DAY_FORMS["ns"])
        model = OOSCalibratedClassifier(
            LogisticRegression(), cv=3, calibration_cv=2, random_state=0
        ).fit(X, y)
        expected = model.predict_proba(X)
        model._id_to_subfold_ = {
            np.datetime64(k, "ns"): v for k, v in model._id_to_subfold_.items()
        }
        migrate_fitted_state(model)
        np.testing.assert_array_equal(model.predict_proba(X), expected)

    def test_pipeline_that_dropped_the_time_zone(self, tmp_path):
        X, y = _frame(DAYS.tz_localize("America/New_York"))
        pipe = OOSPipeline(
            [("s", StandardScaler()), ("lr", LogisticRegression())], cv=3, random_state=0
        ).fit(X, y)
        expected = pipe.predict_proba(X)
        final = pipe.final_estimator_
        final.id_to_fold_ = {k.replace(tzinfo=None): v for k, v in final.id_to_fold_.items()}
        final._id_kind_ = "datetime"
        for restored in (pickle.loads(pickle.dumps(pipe)), load_model(save_model(pipe, tmp_path))):
            np.testing.assert_array_equal(restored.predict_proba(X), expected)
            assert restored.last_routing_["n_general"] == 0

    @pytest.mark.parametrize(
        "ids", [np.arange(N), np.array([str(uuid.UUID(int=i)) for i in range(N)], dtype=object)]
    )
    def test_other_maps_are_left_alone(self, ids):
        X, y = _frame(ids)
        model = OOSRegressor(LinearRegression(), cv=3, random_state=0).fit(X, y)
        before = model.id_to_fold_
        migrate_fitted_state(model)
        assert model.id_to_fold_ is before
