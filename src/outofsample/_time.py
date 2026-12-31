"""Forward-chaining folds: score each row with models trained on earlier data."""

from __future__ import annotations

import datetime
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._polars import to_pandas
from ._routing import id_keys, unit_codes

#: Fold number of rows without an out-of-sample score
UNSCORED = -2


class TimeFolds:
    """Folds in time order: every fold model is trained on earlier rows only.

    Pass it as ``cv`` to a wrapper or ``OOSPipeline``. The time column is
    split into ``n_splits + 1`` blocks with about the same number of rows.
    Fold ``k`` scores block ``k + 1`` with a model trained on the blocks
    before it. Rows with equal times are always in the same block.

    The rows of the first block have no earlier data, so they get no score:
    predictions are NaN and a warning says how many rows are affected. The
    wrappers never fall back to a model that saw a row or its future.

    IDs that repeat, and groups with ``group_col``, may have rows in several
    blocks. The model for a block is then trained without the earlier rows of
    the IDs and groups in that block. Leave ``group_col`` out if using the
    past of a customer to score its future is what your application does.

    In calibration and conformal wrappers a fold is adjusted with the scores
    of earlier folds only, and in stacking the meta-model is trained on them.
    The first fold has none, so there the first two blocks get no score. These
    scores come from models that may have seen the past of a group in the
    fold; only the final estimator of a row is guaranteed not to have.

    Conformal coverage relies on past errors being like future ones. Under
    drift it can be lower than ``1 - alpha``; check ``coverage`` on the most
    recent folds.

    New rows are scored by the model that fits their time: rows after the
    training period by the general model, older ones by the model of their
    block. The time column must therefore be in ``X`` for new rows. It is
    never passed to the estimator; copy it to another column (or better,
    derive features from it) if the model should use it.

    Args:
        time_col: Name of the time column in ``X`` (dates, datetimes, periods
            or numbers).
        n_splits: Number of folds.
        gap: Rows this close before a block are left out of its training
            data, for targets that are known only later. A duration such as
            ``"7D"`` or ``datetime.timedelta`` for dates, a number for
            numeric times.
        window: Train on this much of the past only (rolling window), in the
            same units as ``gap``. None uses all earlier rows (expanding
            window). The general model uses the last ``window`` too.

    Examples:
        >>> from outofsample import OOSRegressor, TimeFolds
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> model = OOSRegressor(RandomForestRegressor(), cv=TimeFolds("date", 5, gap="7D"))
        >>> model.fit(X, y).predict(X)  # NaN for the first block
    """

    def __init__(
        self, time_col: Any, n_splits: int = 5, *, gap: Any = None, window: Any = None
    ) -> None:
        is_int = isinstance(n_splits, (int, np.integer)) and not isinstance(n_splits, bool)
        if not is_int or n_splits < 1:
            raise ValueError(f"n_splits must be an int >= 1, got {n_splits!r}")
        self.time_col = time_col
        self.n_splits = int(n_splits)
        self.gap = gap
        self.window = window

    def __repr__(self) -> str:
        extra = "".join(
            f", {name}={getattr(self, name)!r}"
            for name in ("gap", "window")
            if getattr(self, name) is not None
        )
        return f"TimeFolds({self.time_col!r}, {self.n_splits}{extra})"

    def with_numeric_durations(self, column: Any, n_splits: int) -> TimeFolds:
        """The same rule for times that ``read_times`` has converted to numbers."""
        _times, kind = read_times(column)
        gap = None if self.gap is None else _duration(self.gap, kind, "gap")
        window = None if self.window is None else _duration(self.window, kind, "window")
        return TimeFolds(self.time_col, n_splits, gap=gap, window=window)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Number of folds."""
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        """Yield ``(train_idx, test_idx)`` for scikit-learn tools.

        Args:
            X: DataFrame with the time column.
            y: Ignored.
            groups: Optional group of every row.
        """
        X = to_pandas(X)
        if not isinstance(X, pd.DataFrame) or self.time_col not in X.columns:
            raise ValueError(f"time_col {self.time_col!r} not found in X; X must be a DataFrame")
        splits, _plan = plan_folds(self, X[self.time_col], np.arange(len(X)), groups)
        yield from splits


def read_times(column: Any) -> tuple[np.ndarray, str]:
    """Convert a time column to sortable numbers.

    Args:
        column: Numbers, dates, datetimes or periods.

    Returns:
        ``(values, kind)``: microseconds since 1970 for dates, the numbers
        themselves otherwise, and the kind (``"numeric"``, ``"datetime"`` or
        ``"timezone-aware datetime"``).

    Raises:
        ValueError: If values are missing or are no times.
    """
    series = pd.Series(column).reset_index(drop=True)
    n_missing = int(series.isna().sum())
    if n_missing:
        raise ValueError(f"The time column has {n_missing} missing values")
    if isinstance(series.dtype, pd.PeriodDtype):
        series = series.dt.to_timestamp()
    if series.dtype == object:
        types = set(map(type, series))
        if types and all(issubclass(t, (datetime.date, np.datetime64)) for t in types):
            aware = any(getattr(v, "tzinfo", None) is not None for v in series)
            series = pd.to_datetime(series, utc=aware)
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        values = series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
        return values.astype("datetime64[us]").astype(np.int64), "timezone-aware datetime"
    if series.dtype.kind == "M":
        return series.to_numpy().astype("datetime64[us]").astype(np.int64), "datetime"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=np.int64 if series.dtype.kind in "iu" else float), "numeric"
    raise ValueError(
        f"The time column must hold dates, datetimes, periods or numbers, got {series.dtype}. "
        "Convert strings with pandas.to_datetime."
    )


def _duration(value: Any, kind: str, name: str) -> float:
    """``gap`` or ``window`` in the units of ``read_times``."""
    if kind == "numeric":
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a number for a numeric time column, got {value!r}")
        result = value
    else:
        if isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a duration such as '7D' for dates, got {value!r}")
        result = pd.Timedelta(value) / pd.Timedelta(microseconds=1)
    if not result >= 0 or (name == "window" and result == 0):
        raise ValueError(f"{name} must be positive, got {value!r}")
    return float(result)


def _block_starts(times: np.ndarray, n_splits: int) -> np.ndarray:
    """First time of every test block; blocks have about equally many rows."""
    distinct, counts = np.unique(times, return_counts=True)
    if len(distinct) <= n_splits:
        raise ValueError(
            f"{n_splits} time folds need at least {n_splits + 1} distinct times, "
            f"got {len(distinct)}"
        )
    rows_before = np.concatenate([[0], np.cumsum(counts)[:-1]])
    starts: list[int] = []
    for k in range(n_splits):
        target = (k + 1) * len(times) / (n_splits + 1)
        start = int(np.argmin(np.abs(rows_before - target)))
        # Every block gets at least one distinct time
        lowest = starts[-1] + 1 if starts else 1
        starts.append(min(max(start, lowest), len(distinct) - n_splits + k))
    return distinct[starts]


def plan_folds(
    cv: TimeFolds, column: Any, ids: np.ndarray, groups: np.ndarray | None
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Splits, and what ``route_by_time`` needs to find the fold of a row.

    Args:
        cv: The splitter.
        column: Time of every training row.
        ids: IDs.
        groups: Groups, or None.

    Returns:
        ``(splits, plan)``.
    """
    times, kind = read_times(column)
    starts = _block_starts(times, cv.n_splits)
    gap = 0 if cv.gap is None else _duration(cv.gap, kind, "gap")
    window = None if cv.window is None else _duration(cv.window, kind, "window")
    block = np.searchsorted(starts, times, side="right")  # 0: before the first fold
    units = unit_codes(ids, groups)
    n_units = int(units.max()) + 1
    repeated = n_units < len(units)

    splits = []
    for k, start in enumerate(starts):
        test = np.flatnonzero(block == k + 1)
        in_train = times < start - gap
        if window is not None:
            in_train &= times >= start - gap - window
        n_before = int(in_train.sum())
        if repeated:
            in_train &= ~np.isin(units, units[test])
        if not in_train.any():
            reason = (
                "every earlier row belongs to an ID or group that is in the fold as well. "
                "Without group_col the past of a group may be used for its future"
                if n_before
                else "gap or window leave no earlier rows. Use a smaller gap, a larger window or "
                "fewer folds"
            )
            raise ValueError(f"Time fold {k} has no training rows: {reason}.")
        splits.append((np.flatnonzero(in_train), test))

    end = times.max()
    plan: dict[str, Any] = {
        "starts": starts,
        "end": end,
        "kind": kind,
        "first_scored": 0,
        "latest_fold": None,
    }
    if window is not None:
        plan["general_rows"] = np.flatnonzero(times >= end - window)
    if repeated:
        # latest_fold[u, b]: last fold up to block b that held unit u out
        held_out = np.full((n_units, cv.n_splits + 1), UNSCORED, dtype=np.int32)
        scored = block > 0
        held_out[units[scored], block[scored]] = block[scored] - 1
        plan["latest_fold"] = np.maximum.accumulate(held_out, axis=1)
        plan["unit_of_id"] = dict(zip(id_keys(ids), units.tolist(), strict=True))
        if groups is not None:
            known = ~pd.isna(groups)
            plan["unit_of_group"] = dict(
                zip(id_keys(groups[known]), units[known].tolist(), strict=True)
            )
    return splits, plan


def route_by_time(plan: dict[str, Any], known: np.ndarray, column: Any, *, strict: bool) -> Any:
    """Fold of every row in a model with time folds.

    Args:
        plan: Result of ``plan_folds``.
        known: Per row, the fold of its ID (or, if ``latest_fold`` is set,
            the unit of its ID or group); -1 for new rows.
        column: Time of every row, or None if X has no time column.
        strict: Raise if the time is needed but missing; otherwise warn.

    Returns:
        Fold numbers: -1 for the general model, -2 for rows that no model can
        score out-of-sample.
    """
    latest = plan["latest_fold"]
    new = known == -1
    if column is None:
        if new.any() or latest is not None:
            message = (
                "X has no time column, so rows cannot be matched to the models that were "
                "trained on earlier data only: rows from the training period may be scored "
                "by a model that saw later data."
            )
            if strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=5)
        folds = known if latest is None else np.where(new, -1, latest[known, -1])
        return _drop_first(folds, plan)
    times, kind = read_times(column)
    if kind != plan["kind"]:
        raise ValueError(f"The time column is {kind} but was {plan['kind']} in fit")
    block = np.searchsorted(plan["starts"], times, side="right")
    future = times > plan["end"]
    # New rows from the training period get the model of their block
    by_time = np.where(future, -1, np.where(block == 0, UNSCORED, block - 1))
    if latest is None:
        folds = np.where(new, by_time, known)
    else:
        of_unit = latest[known, block]
        # A known unit that was never held out: only its past is in the general model
        of_unit = np.where(future & (of_unit == UNSCORED), -1, of_unit)
        folds = np.where(new, by_time, of_unit)
    return _drop_first(folds, plan)


def _drop_first(folds: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
    """Mark folds without earlier out-of-sample data (calibration, stacking) as unscored."""
    return np.where((folds >= 0) & (folds < plan["first_scored"]), UNSCORED, folds)
