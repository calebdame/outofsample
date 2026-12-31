"""Identify the rows passed to ``fit`` and to prediction calls.

Every wrapper splits its input with ``fit_rows`` and ``predict_rows``, so the
rules that decide which ID (and group) a row has are defined once.

With ``id_col=None`` the ID of a row is a fingerprint of its content (see
``_fingerprint``): the features and, if used, the group and the time. A row of
the training data is then recognized in any order, subset or container, and
anything else counts as a new row. ``fit`` records how the rows were identified
in ``_id_source_``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._fingerprint import content_ids, look_alikes
from ._routing import has_duplicate_ids, id_keys, route_ids
from ._time import TimeFolds, plan_folds, route_by_time
from ._validation import (
    check_id_kind,
    extract_ids_and_features,
    id_kind,
    split_groups,
    to_dataframe,
    training_id_kind,
)


@dataclass(frozen=True)
class Rows:
    """Input split into its parts; unpacks to ``(features, ids, groups)``."""

    features: pd.DataFrame
    ids: np.ndarray
    groups: np.ndarray | None
    #: Time column of ``cv=TimeFolds(...)``
    times: Any = None
    #: True if the IDs are fingerprints of the content
    by_content: bool = False

    def __iter__(self) -> Iterator[Any]:
        return iter((self.features, self.ids, self.groups))


def _split(X: Any, est: Any, ids: Any | None, *, by_position: bool = False) -> Rows:
    """Separate IDs, groups, times and features."""
    if (
        ids is not None
        and isinstance(est.id_col, str)
        and est.id_col in X.columns
        # Models fitted by 1.1.0 were trained with the column as a feature
        and est.id_col not in getattr(est, "feature_names_in_", ())
    ):
        X = X.drop(columns=[est.id_col])
    no_ids = ids is None and est.id_col is None
    features, id_array, _ = extract_ids_and_features(X, est.id_col, ids=ids)
    features, groups = split_groups(X, features, getattr(est, "group_col", None))
    times = None
    cv = getattr(est, "cv", None)
    if isinstance(cv, TimeFolds) and cv.time_col in X.columns:
        times = X[cv.time_col].array
        if cv.time_col in features.columns:
            features = features.drop(columns=[cv.time_col])
    by_content = no_ids and not by_position
    if by_content:
        id_array = content_ids(_content(features, groups, times), len(features))
    return Rows(features, id_array, groups, times, by_content)


def repeated_rows_message(ids: np.ndarray) -> str:
    """Warning about rows without an ID that have the same content."""
    return (
        f"{len(ids) - len(pd.unique(ids))} of {len(ids)} rows repeat the features of another "
        "row. Without IDs they cannot be told apart, so identical rows share a fold. If they "
        "belong to different people or events, use id_col or pass ids=."
    )


@contextmanager
def content_as_ids(rows: Rows) -> Iterator[None]:
    """For wrappers that pass the fingerprints of ``rows`` on as IDs.

    The inner wrapper would ask for ``group_col`` when two rows are identical.
    """
    with warnings.catch_warnings():
        if rows.by_content and has_duplicate_ids(rows.ids):
            warnings.filterwarnings("ignore", message="Duplicate IDs detected")
            warnings.warn(repeated_rows_message(rows.ids), UserWarning, stacklevel=4)
        yield


def _content(features: pd.DataFrame, groups: Any, times: Any) -> list[Any]:
    """Columns that identify a row without an ID."""
    columns = [features.iloc[:, j] for j in range(features.shape[1])]
    return [*columns, *(extra for extra in (groups, times) if extra is not None)]


def fit_rows(est: Any, X: Any, ids: Any | None) -> Rows:
    """Split training data and record how its rows are identified.

    Sets ``_id_kind_`` and ``_id_source_`` on ``est``.

    Args:
        est: Wrapper being fitted, with ``id_col``, ``strict`` and optionally
            ``group_col``.
        X: Training data.
        ids: Explicit ID array, or None.

    Returns:
        The rows.

    Raises:
        ValueError: If ``group_col`` is not in X or the IDs cannot identify
            rows (see ``training_id_kind``).
    """
    X = to_dataframe(X)
    rows = _split(X, est, ids)
    if isinstance(getattr(est, "cv", None), TimeFolds):
        if not getattr(est, "_supports_time_folds", False):
            raise ValueError(f"{type(est).__name__} does not support cv=TimeFolds(...)")
        if rows.times is None:
            raise ValueError(f"time_col {est.cv.time_col!r} not found in X")
    if rows.features.shape[1] == 0:
        raise ValueError(
            f"X has 0 feature(s) (shape={rows.features.shape}) while a minimum of 1 is "
            "required. The ID and group columns are not features."
        )
    if getattr(est, "group_col", None) is not None and rows.groups is None:
        raise ValueError(
            f"group_col '{est.group_col}' not found in X. "
            "group_col must be a column name in the input DataFrame."
        )
    est._id_kind_ = training_id_kind(rows.ids, strict=est.strict)
    est._id_source_ = {"kind": "content" if rows.by_content else "given"}
    if rows.by_content:
        record_look_alikes(est, rows)
    return rows


def record_look_alikes(est: Any, rows: Rows) -> None:
    """Store what ``predict_rows`` needs to notice rounded copies of ``rows``."""
    columns = _content(rows.features, rows.groups, rows.times)
    est._id_source_["look_alikes"] = look_alikes(columns, rows.ids)


def _id_map(est: Any) -> dict[Any, Any]:
    """Map keyed by the training IDs, from an inner model if ``est`` has none."""
    for name in ("id_to_fold_", "_bag_id_to_row_"):
        if getattr(est, name, None):
            return getattr(est, name)
    for name in ("final_estimator_", "pu_estimator_"):
        if hasattr(est, name):
            return _id_map(getattr(est, name))
    return {}


def _fitted_id_source(est: Any) -> dict[str, Any]:
    """``_id_source_``, derived from the ID map for models saved by 1.1.0."""
    if not hasattr(est, "_id_source_"):
        id_map = _id_map(est)
        positions = bool(id_map) and set(id_map) == set(range(len(id_map)))
        est._id_source_ = {
            "kind": "position" if positions else "given",
            "n_rows": len(id_map) if positions else None,
        }
    return est._id_source_


def fitted_id_kind(est: Any) -> str | None:
    """Kind of the training IDs, None when no training row was held out."""
    if not hasattr(est, "_id_kind_"):
        id_map = _id_map(est)
        if not id_map:
            return None
        est._id_kind_ = id_kind(list(id_map))
    return est._id_kind_


def predict_rows(est: Any, X: Any, ids: Any | None, *, check: bool = True) -> Rows:
    """Split prediction data, identifying rows the way ``fit`` did.

    Args:
        est: Fitted wrapper.
        X: Input data.
        ids: Explicit ID array, or None.
        check: Raise (``strict``) or warn when the IDs cannot match the
            training IDs. False when the same input was checked before.

    Returns:
        The rows; ``groups`` is None when X has no group column.
    """
    X = to_dataframe(X)
    by_position = False
    if ids is None and est.id_col is None:
        source = _fitted_id_source(est)
        by_position = source["kind"] != "content"
        if check and by_position:
            _check_positions(est, source, len(X))
    rows = _split(X, est, ids, by_position=by_position)
    if check:
        check_ids(est, rows.ids)
        _check_groups(est, rows)
        if rows.by_content:
            _warn_about_look_alikes(est, rows)
    return rows


def _warn_about_look_alikes(est: Any, rows: Rows) -> None:
    """Warn about new rows that are training rows with rounded numbers."""
    known = _fitted_id_source(est).get("look_alikes")
    if known is None:
        return
    new = np.flatnonzero(route_ids(_id_map(est), rows.ids) == -1)
    if not len(new):
        return
    columns = [pd.Series(c).iloc[new] for c in _content(rows.features, rows.groups, rows.times)]
    alike = np.isin(content_ids(columns, len(new), known["precision"]), known["keys"])
    n_alike = int(np.count_nonzero(alike))
    if n_alike > 3 * known["chance"] * len(new):
        warnings.warn(
            f"{n_alike} of {len(rows.ids)} rows are nearly equal to training rows, but not equal: "
            "their numbers differ in the later digits, for example because an export rounded "
            "them. Without an ID column they count as new rows. If they are training rows, "
            "their scores are in-sample. Pass the original values, or use id_col or ids=.",
            UserWarning,
            stacklevel=5,
        )


def _check_positions(est: Any, source: dict[str, Any], n_rows: int) -> None:
    """Refuse to identify rows by position, except for old models and equal length."""
    if source["kind"] == "position" and n_rows == source["n_rows"]:
        return
    if source["kind"] == "given":
        message = (
            "The model was fitted with explicit ids, but none were passed now, so training "
            "rows cannot be told from new ones. Pass ids= here as well."
        )
    else:
        message = (
            f"X has {n_rows} rows and the model was fitted on {source['n_rows']} by outofsample "
            "1.1.0 or earlier, which knows its training rows by their position only. A "
            "training row at another position would be scored by a model that was trained on "
            "it. Fit the model again (rows are then recognized by their content) or pass ids=."
        )
    if getattr(est, "strict", True):
        raise ValueError(message + " Pass strict=False to only warn.")
    warnings.warn(message, UserWarning, stacklevel=5)


def _check_groups(est: Any, rows: Rows) -> None:
    """Refuse new rows whose group is not given or cannot match."""
    group_col = getattr(est, "group_col", None)
    if group_col is None:
        return
    strict = getattr(est, "strict", True)
    if rows.groups is None:
        n_new = int(np.count_nonzero(route_ids(_id_map(est), rows.ids) == -1))
        if n_new:
            message = (
                f"X has no column {group_col!r} (group_col), but {n_new} rows are new. If one of "
                "them belongs to a group of the training data, the general model has seen its "
                f"group. Add the column {group_col!r}, with missing values for rows without a "
                "group."
            )
            if strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=5)
        return
    known = getattr(est, "group_to_fold_", None) or getattr(est, "_bag_group_to_row_", None)
    groups = rows.groups[~pd.isna(rows.groups)]
    if known and len(groups):
        check_id_kind(id_kind(list(known)), groups, strict=strict, what="group")


def check_ids(est: Any, ids: np.ndarray) -> None:
    """Raise (``strict``) or warn when prediction IDs cannot match training IDs."""
    kind = fitted_id_kind(est)
    if kind is not None and _id_map(est):
        check_id_kind(kind, ids, strict=getattr(est, "strict", True))


def look_up(rows: Rows, by_id: dict[Any, int], by_group: dict[Any, int] | None) -> np.ndarray:
    """Look rows up by ID and, for unseen IDs, by group.

    A new row of a known group belongs with the rows of that group: any
    other model was trained on them.

    Args:
        rows: The prediction rows.
        by_id: Mapping from ID key to a non-negative number.
        by_group: The same for groups, or None.

    Returns:
        ``int64`` array, ``-1`` for rows with an unseen ID and group.
    """
    found = route_ids(by_id, rows.ids)
    if by_group and rows.groups is not None:
        unseen = np.flatnonzero(found < 0)
        unseen = unseen[~pd.isna(rows.groups[unseen])]
        found[unseen] = route_ids(by_group, rows.groups[unseen])
    return found


def route_rows(est: Any, rows: Rows) -> np.ndarray:
    """Fold that held each row (or its group) out in training.

    ``-1`` stands for the general model and ``-2`` for rows without a score
    (``cv=TimeFolds(...)`` only).
    """
    plan = getattr(est, "_time_plan_", None)
    if plan is None:
        return look_up(rows, est.id_to_fold_, getattr(est, "group_to_fold_", None))
    if plan["latest_fold"] is None:
        known = look_up(rows, est.id_to_fold_, None)
    else:
        known = look_up(rows, plan["unit_of_id"], plan.get("unit_of_group"))
    return route_by_time(plan, known, rows.times, strict=getattr(est, "strict", True))


def plan_time_folds(est: Any, rows: Rows) -> list[tuple[np.ndarray, np.ndarray]]:
    """Splits of ``est.cv``, a ``TimeFolds``; stores the routing plan on ``est``."""
    splits, est._time_plan_ = plan_folds(est.cv, rows.times, rows.ids, rows.groups)
    return splits


def with_general(per_fold: Any, general: Any) -> np.ndarray:
    """Table with one entry per fold that fold numbers from ``route_rows`` index.

    The last entry (-1) belongs to the general model and the one before it
    (-2) is NaN, for rows without a score.
    """
    per_fold = np.asarray(per_fold, dtype=float)
    general = np.asarray(general, dtype=float)[None]
    return np.concatenate([per_fold, np.full_like(general, np.nan), general])


def with_group_column(est: Any, features: pd.DataFrame, rows: Rows) -> pd.DataFrame:
    """Features plus the group and time columns, as input for an inner wrapper."""
    extra = {}
    if rows.groups is not None:
        extra[est.group_col] = rows.groups
    if rows.times is not None:
        extra[est.cv.time_col] = rows.times
    return features.assign(**extra) if extra else features


def record_subfolds(
    est: Any, ids: np.ndarray, groups: np.ndarray | None, codes: np.ndarray, n_sub: int
) -> None:
    """Store the sub-fold of every held-out ID and group on ``est``.

    Args:
        est: Wrapper being fitted.
        ids: Held-out IDs.
        groups: Their groups, or None.
        codes: ``fold * n_sub + sub_fold`` of each row.
        n_sub: Number of sub-folds per fold.
    """
    numbers = codes.tolist()
    est._n_sub_ = n_sub
    est._id_to_subfold_ = dict(zip(id_keys(ids), numbers, strict=True))
    est._group_to_subfold_ = (
        None if groups is None else dict(zip(id_keys(groups), numbers, strict=True))
    )


def route_subfolds(est: Any, rows: Rows) -> tuple[np.ndarray, np.ndarray]:
    """Fold and sub-fold of each row, ``(-1, -1)`` for unseen IDs and groups."""
    codes = look_up(rows, est._id_to_subfold_, getattr(est, "_group_to_subfold_", None))
    seen = codes >= 0
    return np.where(seen, codes // est._n_sub_, -1), np.where(seen, codes % est._n_sub_, -1)
