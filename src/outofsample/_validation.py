"""Input validation and ID extraction utilities.

Provides functions to separate identifier columns from feature matrices
and convert various input formats into a consistent representation for
the OOS estimators.
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np
import pandas as pd


def extract_ids_and_features(
    X: Any,
    id_col: str | int | None,
    *,
    ids: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray, str | None]:
    """Separate the ID column from feature columns.

    Converts X to a DataFrame (if needed), extracts the identifier array,
    and returns the feature matrix with the ID column removed.

    Args:
        X: Input data. Accepts DataFrame, ndarray, or any iterable of rows.
        id_col: Column name (str), positional index (int), or None.
            When None, row indices (0..n-1) are used as IDs.
        ids: Explicit ID array that overrides ``id_col`` extraction.
            Must match the number of rows in X.

    Returns:
        A tuple of ``(X_features, id_array, id_col_name)`` where:
            - ``X_features`` is the feature DataFrame with the ID column removed.
            - ``id_array`` is a 1-D numpy array of identifiers.
            - ``id_col_name`` is the resolved column name, or None when IDs
              came from the row index or from the explicit ``ids`` argument.

    Raises:
        ValueError: If ``ids`` length doesn't match X, or ``id_col`` is out
            of range or not found in the DataFrame columns.
        TypeError: If X cannot be converted to a DataFrame.
    """
    X_df = _to_dataframe(X)

    if len(X_df) == 0:
        raise ValueError("X must not be empty")

    if ids is not None:
        ids_arr = np.asarray(ids)
        if len(ids_arr) != len(X_df):
            raise ValueError(
                f"ids length ({len(ids_arr)}) must match number of rows in X ({len(X_df)})"
            )
        return X_df, ids_arr, None

    if id_col is None:
        id_array = np.arange(len(X_df))
        return X_df, id_array, None

    if isinstance(id_col, int):
        if id_col < 0 or id_col >= X_df.shape[1]:
            raise ValueError(
                f"id_col index {id_col} out of range for data with {X_df.shape[1]} columns"
            )
        col_name = X_df.columns[id_col]
    else:
        if id_col not in X_df.columns:
            raise ValueError(f"id_col '{id_col}' not found in X")
        col_name = id_col

    id_array = X_df[col_name].to_numpy()
    X_features = X_df.drop(columns=[col_name])
    return X_features, id_array, col_name


def _to_dataframe(X: Any) -> pd.DataFrame:
    """Convert input to a pandas DataFrame.

    Avoids copying if X is already a DataFrame. For numpy arrays, uses
    zero-copy wrapping. For other iterables, materializes into a DataFrame.

    Args:
        X: Input data to convert.

    Returns:
        A pandas DataFrame representation of the input.

    Raises:
        TypeError: If X cannot be converted to a DataFrame.
    """
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, np.ndarray):
        return pd.DataFrame(X, copy=False)
    try:
        return pd.DataFrame(X)
    except Exception as err:
        raise TypeError(
            f"X must be a DataFrame, numpy array, or iterable of rows, got {type(X).__name__}"
        ) from err


def string_feature_names(X: Any) -> np.ndarray | None:
    """Column names of ``X`` when they are all strings, else None.

    Mirrors scikit-learn, which only records ``feature_names_in_`` when
    every column name is a string: positional labels of an ndarray wrapped
    in a DataFrame (``0, 1, ...``) or other non-string names are not
    feature names.

    Args:
        X: Feature matrix (typically a DataFrame with the ID column removed).

    Returns:
        Object array of the column names, or None.
    """
    columns = getattr(X, "columns", None)
    if columns is None or len(columns) == 0:
        return None
    names = columns.tolist()
    if not all(isinstance(name, str) for name in names):
        return None
    return np.asarray(names, dtype=object)


def slice_fit_params(
    fit_params: dict[str, Any],
    n_samples: int,
    indices: np.ndarray,
) -> dict[str, Any]:
    """Slice per-sample fit parameters down to a fold's training subset.

    Any array-like value whose length equals ``n_samples`` (e.g.
    ``sample_weight``) is indexed to ``indices``; everything else passes
    through unchanged. Mirrors sklearn's ``_check_method_params`` behavior
    for cross-validation routines.

    Args:
        fit_params: Keyword arguments destined for an estimator's ``fit``.
        n_samples: Number of rows in the full training data.
        indices: Row indices of the fold's training subset.

    Returns:
        A dict with per-sample parameters sliced and all others unchanged.
    """
    if not fit_params:
        return fit_params
    sliced: dict[str, Any] = {}
    for key, value in fit_params.items():
        if (
            isinstance(value, (np.ndarray, pd.Series, pd.DataFrame, list, tuple))
            and len(value) == n_samples
        ):
            if isinstance(value, (pd.Series, pd.DataFrame)):
                sliced[key] = value.iloc[indices]
            else:
                sliced[key] = np.asarray(value)[indices]
        else:
            sliced[key] = value
    return sliced


def validate_target(y: Any) -> np.ndarray:
    """Convert a target to a numpy array.

    Preserves 2D shape for multi-output targets.

    Args:
        y: Target values. Accepts pandas Series/DataFrame, numpy array, or list.

    Returns:
        A numpy array of target values (1D or 2D for multi-output).
    """
    if isinstance(y, (pd.Series, pd.DataFrame)):
        return y.to_numpy()
    return np.asarray(y)


def reset_fitted_state(estimator: Any) -> None:
    """Delete fitted attributes left over from a previous ``fit`` call.

    Fitted attributes follow the sklearn convention of a trailing
    underscore (``models_``, ``_conformal_mode_``). Several of them are
    only set on some code paths (e.g. ``residual_predictor_`` when
    ``normalize=True``, ``feature_names_in_`` for DataFrame input), so a
    refit with different parameters or data would otherwise keep stale
    state from the earlier fit. Constructor parameters never end with an
    underscore and are left untouched.

    Args:
        estimator: The estimator about to be (re)fitted.
    """
    for name in [k for k in vars(estimator) if k.endswith("_") and not k.startswith("__")]:
        delattr(estimator, name)


def _scalar_id_kind(value: Any) -> str:
    """Kind of a single Python/numpy ID value (see ``id_kind``)."""
    if isinstance(value, (bool, int, float, np.number, np.bool_)):
        return "numeric"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (datetime.datetime, datetime.date, np.datetime64)):
        return "datetime"
    if isinstance(value, (datetime.timedelta, np.timedelta64)):
        return "timedelta"
    return type(value).__name__


def id_kind(ids: Any) -> str:
    """Classify an ID collection by how its values hash and compare.

    IDs are matched with dict lookups, so ``1``, ``1.0`` and ``np.int64(1)``
    match each other, but ``"1"`` never matches ``1`` and a string never
    matches a datetime. The returned kind captures exactly that:
    ``"numeric"``, ``"string"``, ``"datetime"``, ``"timedelta"``, a type
    name for other objects, or ``"mixed"`` when values of several kinds
    are present.

    Args:
        ids: Array-like of IDs.

    Returns:
        The kind string.
    """
    arr = np.asarray(ids)
    kind = arr.dtype.kind
    if kind in "biuf":
        return "numeric"
    if kind in "US":
        return "string"
    if kind == "M":
        return "datetime"
    if kind == "m":
        return "timedelta"
    kinds = {_scalar_id_kind(v) for v in arr.ravel().tolist()}
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if kinds else "numeric"


def check_id_kind(train_kind: str, ids: Any, *, strict: bool) -> None:
    """Fail loudly when prediction IDs can never match the training IDs.

    A type mismatch (e.g. string IDs at predict time for a model trained
    on integer IDs) makes every lookup miss, so every row — including
    training rows — would silently be scored by the general model, i.e.
    in-sample.

    Args:
        train_kind: ``id_kind`` of the training IDs.
        ids: Prediction IDs.
        strict: Raise ``ValueError`` if True, otherwise warn.
    """
    pred_kind = id_kind(ids)
    if pred_kind == train_kind:
        return
    message = (
        f"Prediction IDs are {pred_kind} but the model was trained with {train_kind} "
        "IDs, so no prediction ID can match a training ID: every row would be scored "
        "by the general model, which is in-sample for training rows. Convert the IDs "
        "to the training type."
    )
    if strict:
        raise ValueError(message + " Pass strict=False to only warn.")
    import warnings

    warnings.warn(message, UserWarning, stacklevel=4)
