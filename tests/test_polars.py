"""Polars input gives the same results as pandas input, at every entry point."""

import datetime
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

import outofsample as oos
from outofsample._polars import from_pandas, to_pandas

pl = pytest.importorskip("polars")
pytestmark = pytest.mark.extras

N = 120


def _data():
    """The same rows as a pandas and as a Polars frame, built independently."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=N)
    b = rng.normal(size=N)
    b[[3, 50]] = np.nan
    kind = rng.choice(["x", "y", "z"], N).tolist()
    start = datetime.date(2024, 1, 1)
    days = [start + datetime.timedelta(days=int(i)) for i in rng.permutation(N)]
    columns = {
        "id": [f"r{i}" for i in range(N)],
        "site": (np.arange(N) // 4).tolist(),
        "day": days,
        "a": a,
        "b": b,
        "kind": kind,
    }
    target = (a + rng.normal(size=N) > 0).astype(int)
    pandas_frame = pd.DataFrame({**columns, "day": pd.to_datetime(pd.Series(days))})
    polars_frame = pl.DataFrame(columns).with_columns(pl.col("b").fill_nan(None))
    return pandas_frame, polars_frame, target, a * 2 + rng.normal(size=N)


def _encode(model):
    return make_pipeline(
        make_column_transformer((OrdinalEncoder(), ["kind"]), remainder="passthrough"), model
    )


def _classifier():
    return _encode(HistGradientBoostingClassifier(max_iter=10, random_state=0))


def _regressor():
    return _encode(HistGradientBoostingRegressor(max_iter=10, random_state=0))


COMMON = {"id_col": "id", "group_col": "site", "cv": 3, "random_state": 0}
TIME = {"id_col": "id", "cv": oos.TimeFolds("day", 3)}

# name: (wrapper, continuous target?, methods to compare)
WRAPPERS = {
    "classifier": (lambda: oos.OOSClassifier(_classifier(), **COMMON), 0, ["predict_proba"]),
    "regressor": (lambda: oos.OOSRegressor(_regressor(), **COMMON), 1, ["predict"]),
    "time folds": (lambda: oos.OOSRegressor(_regressor(), **TIME), 1, ["predict"]),
    "calibrated": (
        lambda: oos.OOSCalibratedClassifier(_classifier(), **COMMON),
        0,
        ["predict_proba"],
    ),
    "conformal": (
        lambda: oos.OOSConformalRegressor(_regressor(), **COMMON),
        1,
        ["predict", "predict_interval"],
    ),
    "mondrian": (
        # The text column decides the margin and is no feature
        lambda: oos.OOSConformalRegressor(
            HistGradientBoostingRegressor(max_iter=10, random_state=0), mondrian="kind", **COMMON
        ),
        1,
        ["predict_interval"],
    ),
    "quantile": (
        lambda: oos.OOSConformalQuantileRegressor(
            _encode(HistGradientBoostingRegressor(max_iter=10, loss="quantile", quantile=0.5)),
            **COMMON,
        ),
        1,
        ["predict_interval"],
    ),
    "sets": (
        lambda: oos.OOSConformalClassifier(_classifier(), **COMMON),
        0,
        ["predict_proba", "set_size"],
    ),
    "stacking": (
        lambda: oos.OOSStackingClassifier(
            estimators=[
                ("a", _classifier()),
                ("b", _encode(HistGradientBoostingClassifier(max_iter=5, max_depth=2))),
            ],
            **COMMON,
        ),
        0,
        ["predict_proba"],
    ),
    "pipeline": (
        lambda: oos.OOSPipeline(
            [
                (
                    "encode",
                    make_column_transformer((OrdinalEncoder(), ["kind"]), remainder="passthrough"),
                ),
                ("model", HistGradientBoostingClassifier(max_iter=10, random_state=0)),
            ],
            **COMMON,
        ),
        0,
        ["predict_proba"],
    ),
    "search": (
        lambda: oos.OOSSearch(
            _regressor(),
            {"histgradientboostingregressor__max_depth": [2, 3]},
            inner_cv=2,
            **COMMON,
        ),
        1,
        ["predict"],
    ),
    "repeated": (
        lambda: oos.OOSRepeated(_classifier(), n_repeats=2, **COMMON),
        0,
        ["predict_proba"],
    ),
    "cutoff": (lambda: oos.OOSThresholdClassifier(_classifier(), **COMMON), 0, ["predict"]),
    "transformer": (
        lambda: oos.OOSTransformer(
            make_column_transformer((StandardScaler(), ["a"]), (OrdinalEncoder(), ["kind"])),
            **COMMON,
        ),
        0,
        ["transform"],
    ),
}


@pytest.mark.parametrize("name", WRAPPERS)
def test_same_results_as_pandas(name):
    build, continuous, methods = WRAPPERS[name]
    pandas_frame, polars_frame, labels, values = _data()
    target = values if continuous else labels
    unused = "site" if name == "time folds" else "day"
    pandas_frame, polars_frame = pandas_frame.drop(columns=unused), polars_frame.drop(unused)
    from_pandas_input = build().fit(pandas_frame, target)
    # The target as a Polars Series, the frame as Polars
    from_polars_input = build().fit(polars_frame, pl.Series("target", target))
    new = slice(0, 30)
    for method in methods:
        for rows in (slice(None), new):
            expected = getattr(from_pandas_input, method)(pandas_frame.iloc[rows])
            result = getattr(from_polars_input, method)(polars_frame[rows])
            assert isinstance(result, np.ndarray)
            np.testing.assert_array_equal(result, expected)
    # A model fitted on pandas scores Polars rows the same way, and the reverse
    crossed = getattr(from_pandas_input, methods[0])(polars_frame)
    np.testing.assert_array_equal(crossed, getattr(from_polars_input, methods[0])(pandas_frame))
    assert oos.routing_report(from_polars_input, polars_frame) == oos.routing_report(
        from_pandas_input, pandas_frame
    )


def test_ids_weights_and_new_rows():
    pandas_frame, polars_frame, labels, _ = _data()
    weights = np.linspace(0.5, 1.5, N)
    ids = pandas_frame["day"].to_numpy()  # datetime IDs
    features = ["a", "b"]
    kwargs = {"id_col": None, "cv": 3, "random_state": 0}
    estimator = HistGradientBoostingClassifier(max_iter=10, random_state=0)
    a = oos.OOSClassifier(estimator, **kwargs).fit(
        pandas_frame[features], labels, ids=ids, sample_weight=weights
    )
    b = oos.OOSClassifier(estimator, **kwargs).fit(
        polars_frame.select(features),
        labels,
        ids=polars_frame["day"],
        sample_weight=pl.Series(weights),
    )
    expected = a.predict_proba(pandas_frame[features], ids=ids)
    result = b.predict_proba(polars_frame.select(features), ids=polars_frame["day"])
    np.testing.assert_array_equal(result, expected)
    # Polars dates match pandas datetimes: all rows are known
    assert b.last_routing_["n_general"] == 0
    assert a.score(pandas_frame[features], labels, ids=ids) == b.score(
        polars_frame.select(features), pl.Series(labels), ids=polars_frame["day"]
    )
    # Without an ID column rows are recognised by their content in both libraries
    c = oos.OOSClassifier(estimator, **kwargs).fit(pandas_frame[features], labels)
    d = oos.OOSClassifier(estimator, **kwargs).fit(polars_frame.select(features), labels)
    shuffled = np.random.default_rng(1).permutation(N)
    np.testing.assert_array_equal(
        d.predict_proba(polars_frame.select(features)[shuffled.tolist()]),
        c.predict_proba(pandas_frame[features].iloc[shuffled]),
    )
    assert d.last_routing_["n_general"] == 0


def test_functions_return_polars_for_polars():
    pandas_frame, polars_frame, labels, _ = _data()
    with_day, with_day_polars = pandas_frame, polars_frame
    pandas_frame, polars_frame = pandas_frame.drop(columns="day"), polars_frame.drop("day")
    model = oos.OOSClassifier(_classifier(), **COMMON)
    fitted = model.fit(polars_frame, labels)
    expected = oos.suspicious_rows(
        oos.OOSClassifier(_classifier(), **COMMON).fit(pandas_frame, labels), pandas_frame, labels
    )
    result = oos.suspicious_rows(fitted, polars_frame, pl.Series(labels))
    assert isinstance(result, pl.DataFrame)
    # Polars has no index: the row position is the first column
    assert result.columns == ["row", *expected.columns]
    pd.testing.assert_frame_equal(
        to_pandas(result), expected.rename_axis("row").reset_index(), check_dtype=False
    )
    a = oos.predict_oos(_classifier(), pandas_frame, labels, **COMMON)
    b = oos.predict_oos(_classifier(), polars_frame, labels, **COMMON)
    for key in a:
        np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))
    report_pandas = oos.leak_check(model, pandas_frame, labels)
    report_polars = oos.leak_check(model, polars_frame, pl.Series(labels))
    assert report_polars.scores == report_pandas.scores
    assert report_polars.to_dict()["findings"] == report_pandas.to_dict()["findings"]
    assert isinstance(report_polars.to_frame(), pl.DataFrame)
    assert isinstance(report_pandas.to_frame(), pd.DataFrame)
    summary = oos.model_report(fitted, polars_frame, pl.Series(labels), segments="kind")
    assert str(summary) == str(
        oos.model_report(model.fit(pandas_frame, labels), pandas_frame, labels, segments="kind")
    )
    columns = {"id_col": "id", "group_col": "site", "time_col": "day"}
    plain = oos.leak_check(_classifier(), with_day_polars, labels, **columns)
    assert plain.scores == oos.leak_check(_classifier(), with_day, labels, **columns).scores


def test_column_types():
    zone = datetime.timezone.utc
    frame = pl.DataFrame(
        {
            "int": [1, 2, None],
            "big": [2**60, 2**60 + 1, 2**60 + 2],
            "float": [1.5, None, float("nan")],
            "bool": [True, False, True],
            "text": ["a", None, "c"],
            "date": [datetime.date(2024, 1, 1), None, datetime.date(2024, 1, 3)],
            "when": [datetime.datetime(2024, 1, 1, 12, tzinfo=zone)] * 3,
            "span": [datetime.timedelta(hours=1)] * 3,
        }
    ).with_columns(
        pl.col("text").cast(pl.Categorical).alias("cat"),
        pl.col("when").dt.convert_time_zone("Europe/Berlin").alias("local"),
        pl.lit(None).alias("nothing"),
    )
    out = to_pandas(frame)
    assert list(out.columns) == frame.columns and out.index.equals(pd.RangeIndex(3))
    assert out["int"].dtype == np.float64 and np.isnan(out["int"][2])
    assert out["big"].dtype == np.int64 and out["big"][2] == 2**60 + 2  # no float on the way
    assert out["float"].isna().tolist() == [False, True, True]
    assert out["bool"].dtype == bool
    assert out["text"].tolist() == ["a", None, "c"] and out["text"].dtype == object
    assert out["date"].dtype.kind == "M" and pd.isna(out["date"][1])
    assert out["date"][2] == pd.Timestamp("2024-01-03")
    assert str(out["local"].dtype.tz) == "Europe/Berlin"
    assert out["local"][0] == pd.Timestamp("2024-01-01 12:00", tz="UTC")
    assert out["span"][0] == pd.Timedelta(hours=1)
    assert isinstance(out["cat"].dtype, pd.CategoricalDtype)
    assert out["cat"].tolist()[0] == "a" and pd.isna(out["cat"][1])
    assert out["nothing"].isna().all()
    assert to_pandas(frame["text"]).tolist() == ["a", None, "c"]
    # Results go back without pyarrow, with their types
    back = from_pandas(out[["big", "float", "bool", "text", "date", "local", "cat"]])
    assert back["big"].to_list() == frame["big"].to_list()
    assert back["text"].to_list() == ["a", None, "c"]
    assert back["local"].dtype == frame["local"].dtype
    assert back["local"].to_list() == frame["local"].to_list()
    assert back["date"].to_list()[2] == datetime.datetime(2024, 1, 3)
    assert back["cat"].dtype == pl.Categorical


def test_what_is_refused():
    _, polars_frame, labels, _ = _data()
    model = oos.OOSClassifier(_classifier(), **COMMON)
    with pytest.raises(TypeError, match=r"LazyFrame holds no data yet. Call \.collect\(\)"):
        model.fit(polars_frame.lazy(), labels)
    nested = polars_frame.with_columns(pl.concat_list("a", "b").alias("pair"))
    with pytest.raises(TypeError, match="Column 'pair' has the Polars type"):
        model.fit(nested, labels)


def test_polars_is_never_imported_by_the_package():
    code = (
        "import sys, outofsample, numpy as np;"
        "from sklearn.linear_model import LogisticRegression;"
        "X = np.random.default_rng(0).normal(size=(40, 2)); y = (X[:, 0] > 0).astype(int);"
        "outofsample.OOSClassifier(LogisticRegression(), id_col=None, cv=2).fit(X, y).predict(X);"
        "assert 'polars' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
