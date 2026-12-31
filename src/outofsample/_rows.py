"""Identify the rows passed to ``fit`` and to prediction calls.

Every wrapper splits its input with ``fit_rows`` and ``predict_rows``, so the
rules that decide which ID (and group) a row has are defined once.

With ``id_col=None`` the ID is the index label of a DataFrame whose index is
unique, and the row position otherwise. Positions only identify a row when the
same rows come back in the same order, so ``fit`` records where the IDs came
from (``_id_source_``) and prediction calls refuse positions that cannot match.
"""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ._routing import as_id_array, route_ids
from ._validation import (
    check_id_kind,
    extract_ids_and_features,
    id_kind,
    split_groups,
    to_dataframe,
    training_id_kind,
)


class Rows(NamedTuple):
    """Input split into its parts."""

    features: pd.DataFrame
    ids: np.ndarray
    groups: np.ndarray | None


def _has_index_ids(X: Any) -> bool:
    return isinstance(X, pd.DataFrame) and X.index.is_unique


def _split(X: Any, est: Any, ids: Any | None, *, use_index: bool) -> Rows:
    """Separate IDs, groups and features."""
    if ids is None and est.id_col is None:
        X = to_dataframe(X)
        ids = as_id_array(X.index.to_numpy()) if use_index else np.arange(len(X))
    features, id_array, _ = extract_ids_and_features(X, est.id_col, ids=ids)
    features, groups = split_groups(X, features, getattr(est, "group_col", None))
    return Rows(features, id_array, groups)


def _equals_positions(ids: np.ndarray) -> bool:
    return ids.dtype.kind in "iu" and np.array_equal(ids, np.arange(len(ids)))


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
    use_index = _has_index_ids(X)
    rows = _split(X, est, ids, use_index=use_index)
    if getattr(est, "group_col", None) is not None and rows.groups is None:
        raise ValueError(
            f"group_col '{est.group_col}' not found in X. "
            "group_col must be a column name in the input DataFrame."
        )
    est._id_kind_ = training_id_kind(rows.ids, strict=est.strict)
    est._id_source_ = _id_source(est, rows, ids, use_index=use_index)
    return rows


def _id_source(est: Any, rows: Rows, ids: Any | None, *, use_index: bool) -> dict[str, Any]:
    if ids is not None or est.id_col is not None:
        return {"kind": "given", "n_rows": None}
    # n_rows: set when positions identify the training rows
    n_rows = len(rows.ids) if not use_index or _equals_positions(rows.ids) else None
    return {"kind": "index" if use_index else "position", "n_rows": n_rows}


def update_id_source(est: Any, rows: Rows) -> None:
    """Record the size of the new training set after ``refresh``."""
    source = getattr(est, "_id_source_", None)
    if source is not None and source["kind"] != "given":
        est._id_source_ = _id_source(est, rows, None, use_index=source["kind"] == "index")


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


def predict_rows(
    est: Any, X: Any, ids: Any | None, *, check: bool = True, new_rows: bool = False
) -> Rows:
    """Split prediction data, identifying rows the way ``fit`` did.

    Args:
        est: Fitted wrapper.
        X: Input data.
        ids: Explicit ID array, or None.
        check: Raise (``strict``) or warn when the IDs cannot match the
            training IDs. False when the same input was checked before.
        new_rows: True for ``refresh``, where rows are added at the end, so
            positions identify the known rows although the row count changed.

    Returns:
        The rows; ``groups`` is None when X has no group column.
    """
    use_index = False
    if ids is None and est.id_col is None:
        source = _fitted_id_source(est)
        use_index = source["kind"] == "index" and _has_index_ids(X)
        if check and not use_index:
            _check_positions(est, source, len(X), new_rows=new_rows)
    rows = _split(X, est, ids, use_index=use_index)
    if check:
        check_ids(est, rows.ids)
    return rows


def _check_positions(est: Any, source: dict[str, Any], n_rows: int, *, new_rows: bool) -> None:
    """Refuse row positions as IDs unless they can be those of the training rows."""
    if source["kind"] == "given":
        reason = "the model was fitted with explicit ids"
    elif source["n_rows"] is None:
        reason = "the model was fitted on a DataFrame and identifies rows by their index labels"
    elif n_rows != source["n_rows"] and not new_rows:
        reason = f"X has {n_rows} rows and the model was fitted on {source['n_rows']}"
    else:
        return
    message = (
        f"Row positions cannot identify the rows of X: {reason}. A training row at another "
        "position would be scored by a model that was trained on it. Pass ids=, use an "
        "id_col, or fit and predict on DataFrames with a unique index."
    )
    if getattr(est, "strict", True):
        raise ValueError(message + " Pass strict=False to only warn.")
    warnings.warn(message, UserWarning, stacklevel=5)


def check_ids(est: Any, ids: np.ndarray) -> None:
    """Raise (``strict``) or warn when prediction IDs cannot match training IDs."""
    kind = fitted_id_kind(est)
    if kind is not None and _id_map(est):
        check_id_kind(kind, ids, strict=getattr(est, "strict", True))


def route_rows(est: Any, rows: Rows) -> np.ndarray:
    """Fold that held each row out during training, ``-1`` for unseen IDs."""
    return route_ids(est.id_to_fold_, rows.ids)
