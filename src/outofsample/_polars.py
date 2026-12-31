"""Polars input and output, without pyarrow.

Polars is optional and never imported at module level: a Polars object can
only exist if the caller has imported Polars already.

Every wrapper works on pandas inside. A Polars frame is converted once, where
the data enters (``to_dataframe``, ``validate_target``, ``as_id_array``), so
the fold loops never see it. Functions that get a frame and return a table
give Polars back for Polars input (``like_input``).
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd


def _polars() -> Any | None:
    return sys.modules.get("polars")


def is_polars(obj: Any) -> bool:
    """Whether ``obj`` is a Polars DataFrame, Series or LazyFrame."""
    pl = _polars()
    return pl is not None and isinstance(obj, (pl.DataFrame, pl.Series, pl.LazyFrame))


def _column(series: Any) -> pd.Series:
    """One Polars column as the pandas column a pandas user would have.

    Numbers stay numbers (integers with nulls become floats with NaN, as in
    pandas), dates and datetimes keep their unit and time zone, strings
    become ``object`` with ``None`` for nulls, categoricals and enums become
    pandas categoricals with the same categories.
    """
    pl = _polars()
    assert pl is not None
    dtype = series.dtype
    name = series.name
    if dtype.is_nested() or dtype == pl.Object:
        raise TypeError(
            f"Column {name!r} has the Polars type {dtype}, which is not supported. "
            "Unnest it or drop it first."
        )
    if dtype == pl.Null:
        return pd.Series(np.full(len(series), np.nan), name=name)
    if dtype.is_decimal():
        series, dtype = series.cast(pl.Float64), pl.Float64
    if dtype.is_temporal():
        return pd.Series(_temporal(series), name=name)
    if dtype.is_float():
        return pd.Series(series.fill_null(float("nan")).to_numpy(), name=name)
    if dtype.is_integer():
        if series.null_count() == 0:
            return pd.Series(series.to_numpy(), name=name)
        return pd.Series(series.cast(pl.Float64).fill_null(float("nan")).to_numpy(), name=name)
    if dtype == pl.Boolean and series.null_count() == 0:
        return pd.Series(series.to_numpy(), name=name)
    if dtype in (pl.Categorical, pl.Enum):
        if dtype == pl.Enum:
            categories = dtype.categories.to_list()
        else:  # in order of first appearance
            categories = series.cast(pl.String).unique(maintain_order=True).drop_nulls().to_list()
        values = pd.Categorical(series.cast(pl.String).to_list(), categories=categories)
        return pd.Series(values, name=name)
    return pd.Series(series.to_list(), dtype=object, name=name)


def _temporal(series: Any) -> Any:
    """Dates, datetimes and durations as numpy or pandas values with NaT for nulls."""
    pl = _polars()
    assert pl is not None
    dtype = series.dtype
    if dtype == pl.Time:
        return np.asarray(series.to_list(), dtype=object)
    kind = "timedelta64" if dtype == pl.Duration else "datetime64"
    unit = getattr(dtype, "time_unit", None) or "D"
    # From the integers: exact, and independent of the Polars and NumPy versions
    values = series.to_physical().fill_null(0).to_numpy().astype("int64").astype(f"{kind}[{unit}]")
    if series.null_count():
        values[series.is_null().to_numpy()] = np.array("NaT", dtype=values.dtype)
    if unit == "D":
        # pandas has no day unit: a date is midnight, as for pandas dates
        values = values.astype(f"{kind}[s]")
    zone = getattr(dtype, "time_zone", None)
    if zone is not None:
        return pd.DatetimeIndex(values).tz_localize("UTC").tz_convert(zone)
    return values


def to_pandas(obj: Any) -> Any:
    """Convert a Polars DataFrame or Series to pandas; return anything else unchanged.

    Args:
        obj: Any input.

    Returns:
        A pandas DataFrame (with a ``RangeIndex``) or Series for Polars input,
        else ``obj`` itself.

    Raises:
        TypeError: For a ``LazyFrame``, and for columns of nested types.
    """
    pl = _polars()
    if pl is None:
        return obj
    if isinstance(obj, pl.LazyFrame):
        raise TypeError(
            "A Polars LazyFrame holds no data yet. Call .collect() and pass the DataFrame."
        )
    if isinstance(obj, pl.Series):
        return _column(obj)
    if isinstance(obj, pl.DataFrame):
        columns = {j: _column(obj.to_series(j)) for j in range(obj.width)}
        frame = pd.DataFrame(columns, index=pd.RangeIndex(obj.height), copy=False)
        frame.columns = pd.Index(obj.columns)
        return frame
    return obj


def to_numpy(obj: Any) -> Any:
    """A Polars Series or DataFrame as a numpy array; anything else unchanged."""
    if not is_polars(obj):
        return obj
    return to_pandas(obj).to_numpy()


def from_pandas(frame: pd.DataFrame) -> Any:
    """A pandas DataFrame of results as a Polars DataFrame (the index is dropped)."""
    import polars as pl

    columns = {}
    for name in frame.columns:
        series = frame[name]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            values = [None if pd.isna(v) else str(v) for v in series.tolist()]
            columns[str(name)] = pl.Series(values, dtype=pl.Categorical)
        elif isinstance(dtype, pd.DatetimeTZDtype):
            naive = series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
            zone = str(dtype.tz)
            columns[str(name)] = (
                pl.Series(naive).dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
            )
        elif dtype.kind in "mM":
            # Polars reads milli-, micro- and nanoseconds
            values = series.to_numpy()
            if np.datetime_data(values.dtype)[0] not in ("ms", "us", "ns"):
                values = values.astype(f"{values.dtype.kind}8[us]")
            columns[str(name)] = pl.Series(values)
        elif dtype.kind in "biuf":
            columns[str(name)] = pl.Series(series.to_numpy())
        else:
            values = [
                None if v is None or v is pd.NA or v is pd.NaT else v for v in series.tolist()
            ]
            columns[str(name)] = pl.Series(values, strict=False)
    return pl.DataFrame(columns)


def like_input(X: Any, frame: pd.DataFrame, index: str | None = None) -> Any:
    """``frame`` as a Polars DataFrame if ``X`` is Polars, else unchanged.

    Polars has no index: with ``index``, the index of ``frame`` becomes the
    first column, under that name.
    """
    if not is_polars(X):
        return frame
    if index is not None:
        frame = frame.rename_axis(index).reset_index()
    return from_pandas(frame)
