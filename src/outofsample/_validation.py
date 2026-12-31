"""Input validation and ID extraction utilities.

Provides functions to separate identifier columns from feature matrices
and convert various input formats into a consistent representation for
the OOS estimators.
"""

from __future__ import annotations

import datetime
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import DataConversionWarning

from ._polars import is_polars, to_pandas
from ._routing import as_id_array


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
            When None, row positions (0..n-1) are used as IDs.
        ids: Explicit ID array that overrides ``id_col`` extraction.
            Must match the number of rows in X.

    Returns:
        A tuple of ``(X_features, id_array, id_col_name)`` where:
            - ``X_features`` is the feature DataFrame with the ID column removed.
            - ``id_array`` is a 1-D numpy array of identifiers.
            - ``id_col_name`` is the resolved column name, or None when IDs
              are row positions or came from the explicit ``ids`` argument.

    Raises:
        ValueError: If ``ids`` length doesn't match X, or ``id_col`` is out
            of range or not found in the DataFrame columns.
        TypeError: If X cannot be converted to a DataFrame.
    """
    X_df = to_dataframe(X)

    if len(X_df) == 0:
        raise ValueError("X has no rows")

    if ids is not None:
        ids_arr = as_id_array(ids)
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
            raise ValueError(
                f"id_col '{id_col}' not found in X. Name the ID column with id_col=..., pass "
                "ids=..., or use id_col=None to recognize training rows by their content."
            )
        col_name = id_col

    id_array = X_df[col_name].to_numpy()
    X_features = X_df.drop(columns=[col_name])
    return X_features, id_array, col_name


def split_groups(
    X: Any, X_features: pd.DataFrame, group_col: str | None
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Separate the group column from the features.

    Args:
        X: The original input data.
        X_features: X without its ID column.
        group_col: Name of the group column, or None.

    Returns:
        ``(X_features, groups)``; ``groups`` is None without ``group_col`` or
        when X does not have that column.
    """
    if group_col is None:
        return X_features, None
    if isinstance(group_col, (list, np.ndarray, pd.Index, pd.Series)):
        raise TypeError(
            f"group_col must be the name of one column, got {list(group_col)!r}. Combine the "
            "columns first, e.g. X['group'] = X[['a', 'b']].astype(str).agg('_'.join, axis=1)."
        )
    if group_col in X_features.columns:
        groups = X_features[group_col].to_numpy()
        return X_features.drop(columns=[group_col]), groups
    # The ID column can serve as the group column too
    if isinstance(X, pd.DataFrame) and group_col in X.columns:
        return X_features, X[group_col].to_numpy()
    return X_features, None


def to_dataframe(X: Any) -> pd.DataFrame:
    """Convert input to a pandas DataFrame.

    Avoids copying if X is already a DataFrame. For numpy arrays, uses
    zero-copy wrapping. A Polars DataFrame is converted column by column.
    For other iterables, materializes into a DataFrame.

    Args:
        X: Input data to convert.

    Returns:
        A pandas DataFrame representation of the input.

    Raises:
        TypeError: If X cannot be converted to a DataFrame, or is sparse or
            a Polars LazyFrame.
        ValueError: If X is one-dimensional.
    """
    if isinstance(X, pd.DataFrame):
        return X
    if is_polars(X):
        return to_pandas(X)
    if sparse.issparse(X):
        raise TypeError(
            "Sparse X is not supported, dense data is required. Use X.toarray(), or "
            "pd.DataFrame.sparse.from_spmatrix(X) for estimators that accept sparse frames."
        )
    if not isinstance(X, (np.ndarray, pd.Series)) and hasattr(X, "__array__"):
        X = np.asarray(X)
    if isinstance(X, (np.ndarray, pd.Series)):
        if X.ndim != 2:
            raise ValueError(
                f"Expected a 2D array, got a {X.ndim}D array instead. Reshape your data with "
                "X.reshape(-1, 1) if it has one feature or X.reshape(1, -1) if it is one row."
            )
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
        value = to_pandas(value)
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


def validate_target(y: Any, *, single_output_for: str | None = None) -> np.ndarray:
    """Convert a target to a numpy array.

    A single column (shape ``(n, 1)``, e.g. ``df[["y"]]``) is flattened with
    a ``DataConversionWarning``, as scikit-learn does. Left as it is, it would
    broadcast against 1-D predictions to an ``(n, n)`` matrix. Targets with
    several columns keep their 2-D shape.

    Args:
        y: Target values. Accepts pandas Series/DataFrame, numpy array, or list.
        single_output_for: Name of a wrapper that supports one target only.

    Returns:
        A numpy array of target values (1D or 2D for multi-output).

    Raises:
        ValueError: If ``single_output_for`` is given and ``y`` has several
            columns.
    """
    if y is None:
        raise ValueError("fit requires y to be passed, but the target y is None")
    y = to_pandas(y)
    y_arr = y.to_numpy() if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        warnings.warn(
            "A column-vector y was passed when a 1d array was expected. It is flattened "
            "to shape (n_samples,); pass a 1d array, for example y.ravel(), to silence "
            "this warning.",
            DataConversionWarning,
            stacklevel=3,
        )
        y_arr = y_arr.ravel()
    if single_output_for is not None and y_arr.ndim != 1:
        raise ValueError(
            f"{single_output_for} supports single-output targets only, got y of shape "
            f"{y_arr.shape}. Fit one wrapper per target column."
        )
    return y_arr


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


def _type_id_kind(tp: type) -> str:
    """Kind of the ID values of one Python/numpy type (see ``id_kind``)."""
    # Temporal types first: np.timedelta64 is a subclass of np.signedinteger
    if issubclass(tp, (datetime.date, np.datetime64)):
        return "datetime"
    if issubclass(tp, (datetime.timedelta, np.timedelta64)):
        return "timedelta"
    if issubclass(tp, (bool, int, float, np.number, np.bool_)):
        return "numeric"
    if issubclass(tp, str):
        return "string"
    if issubclass(tp, bytes):
        return "bytes"
    return tp.__name__


def id_kind(ids: Any) -> str:
    """Classify an ID collection by how its values hash and compare.

    IDs are matched with dict lookups on normalized keys (see
    ``_routing.id_keys``), so ``1``, ``1.0`` and ``np.int64(1)`` match each
    other, and so do dates and datetimes of any unit, but ``"1"`` never
    matches ``1`` and a string never matches a datetime. The returned kind
    captures exactly that: ``"numeric"``, ``"string"``, ``"bytes"``,
    ``"datetime"``, ``"timezone-aware datetime"``, ``"timedelta"``, a type
    name for other objects, or ``"mixed"`` when values of several kinds are
    present. Missing values are ignored.

    Args:
        ids: Array-like of IDs.

    Returns:
        The kind string.
    """
    arr = as_id_array(ids)
    kind = {"U": "string", "S": "bytes", "M": "datetime", "m": "timedelta"}.get(arr.dtype.kind)
    if kind is not None:
        return kind
    if arr.dtype.kind in "biuf":
        return "numeric"
    values = arr.ravel()
    values = values[~pd.isna(values)].tolist()
    kinds = {_type_id_kind(t) for t in set(map(type, values))}
    if "datetime" in kinds:
        # Aware and naive datetimes never compare equal
        kinds.remove("datetime")
        kinds.update(
            "timezone-aware datetime" if getattr(v, "tzinfo", None) is not None else "datetime"
            for v in values
            if _type_id_kind(type(v)) == "datetime"
        )
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if kinds else "numeric"


def _id_value_issue(ids: np.ndarray) -> str | None:
    """Describe ID values that cannot identify a row, or None if all can.

    Missing IDs never match anything, and a float with more digits than its
    type can hold no longer equals the integer it came from (integer ID
    columns become ``float64`` when a missing value is added).
    """
    n_missing = int(np.count_nonzero(pd.isna(ids)))
    if n_missing:
        return (
            f"{n_missing} of {len(ids)} IDs are missing (NaN, NaT or None), so the rows "
            "cannot be matched to a fold and would be scored by the general model, which "
            "may have been trained on them. Give every row an ID."
        )
    floats: Any = None
    if ids.dtype.kind == "f":
        floats, limit = ids, 2.0 ** (np.finfo(ids.dtype).nmant + 1)
    elif ids.dtype.kind == "O":
        floats = [v for v in ids.ravel().tolist() if isinstance(v, (float, np.floating))]
        limit = 2.0**53
    if floats is not None and len(floats) and np.max(np.abs(floats)) >= limit:
        return (
            f"IDs are floats of {limit:.0f} or more, which cannot represent every integer: "
            "different IDs can become equal and the original integers no longer match. "
            "Pass the IDs as integers or strings."
        )
    return None


def _report(message: str, *, strict: bool) -> None:
    if strict:
        raise ValueError(message + " Pass strict=False to only warn.")
    warnings.warn(message, UserWarning, stacklevel=5)


def training_id_kind(ids: np.ndarray, *, strict: bool) -> str:
    """Validate training IDs and return their kind.

    Args:
        ids: 1-D array of training IDs.
        strict: Raise on missing or inexact IDs if True, otherwise warn.

    Returns:
        The kind string (see ``id_kind``).

    Raises:
        ValueError: If the IDs mix several kinds, or under ``strict`` if
            some IDs are missing or are floats too large to be exact.
    """
    issue = _id_value_issue(ids)
    if issue is not None:
        _report(issue, strict=strict)
    kind = id_kind(ids)
    if kind == "mixed":
        types = sorted({type(v).__name__ for v in ids.tolist()})
        raise ValueError(
            f"IDs mix several types ({', '.join(types)}). Fold routing matches IDs "
            "by value and type, so use a single ID type (e.g. convert all IDs to str)."
        )
    return kind


def check_id_kind(train_kind: str, ids: Any, *, strict: bool, what: str = "ID") -> None:
    """Fail loudly when prediction IDs cannot match the training IDs.

    A type mismatch (e.g. string IDs at predict time for a model trained
    on integer IDs) makes every lookup miss, so every row — including
    training rows — would silently be scored by the general model, i.e.
    in-sample. Missing IDs and floats too large to be exact are refused for
    the same reason.

    Args:
        train_kind: ``id_kind`` of the training IDs.
        ids: Prediction IDs.
        strict: Raise ``ValueError`` if True, otherwise warn.
        what: ``"ID"`` or ``"group"``, for the message.
    """
    arr = as_id_array(ids)
    issue = _id_value_issue(arr)
    if issue is not None:
        _report(issue, strict=strict)
    pred_kind = id_kind(arr)
    if pred_kind == train_kind:
        return
    rows = "rows" if what == "ID" else "groups"
    _report(
        f"Prediction {what}s are {pred_kind} but the model was trained with {train_kind} "
        f"{what}s, so no prediction {what} can match a training {what}: every row would be "
        f"scored by the general model, which is in-sample for training {rows}. Convert the "
        f"{what}s to the training type.",
        strict=strict,
    )
