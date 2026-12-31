"""Vectorized fold-dispatch prediction logic.

Routes each sample to the appropriate fold model based on its ID,
falling back to the general model for unseen IDs. Converts to numpy
once and uses boolean masks for efficient batched prediction.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ._time import UNSCORED


def align_proba(probs: np.ndarray, model_classes: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Align a probability matrix from a class-deficient model to the full class set.

    A fold model whose training split lacked a rare class outputs fewer
    probability columns than the full model. This zero-fills the missing
    classes so every fold's output shares the column layout of ``classes``.

    Args:
        probs: Probability matrix of shape ``(n, len(model_classes))``.
        model_classes: Sorted class labels known to the producing model.
        classes: Sorted full class labels (superset of model_classes).

    Returns:
        Probability matrix of shape ``(n, len(classes))``.
    """
    if len(model_classes) == len(classes) and np.array_equal(model_classes, classes):
        return probs
    aligned = np.zeros((probs.shape[0], len(classes)), dtype=probs.dtype)
    col_idx = np.searchsorted(classes, model_classes)
    aligned[:, col_idx] = probs
    return aligned


def align_output(out: Any, method: str, model: Any, classes: Any) -> Any:
    """Align class-wise model output to the full class set.

    Args:
        out: Output of ``predict_proba`` or ``decision_function``; a list
            with one matrix per output for multi-output models.
        method: The method that produced ``out``.
        model: The model, whose ``classes_`` may miss rare classes.
        classes: Full class labels, a list of arrays for multi-output models,
            or None to return ``out`` as it is.

    Returns:
        ``out`` with one column per class. Missing classes have probability 0
        and the lowest possible decision value.
    """
    known = getattr(model, "classes_", None)
    if classes is None or known is None:
        return out
    if isinstance(out, list):
        return [align_proba(o, k, c) for o, k, c in zip(out, known, classes, strict=True)]
    if method == "predict_proba":
        return align_proba(out, known, classes)
    if method != "decision_function" or len(known) == len(classes):
        return out
    out = np.asarray(out, dtype=float)
    if out.ndim == 1:  # two of several classes: positive for the second one
        out = np.column_stack([-out, out])
    if out.shape[1] != len(known):
        raise ValueError(
            f"A fold model has seen {len(known)} of {len(classes)} classes and its "
            "decision_function has no column per class (decision_function_shape='ovo'?), "
            "so it cannot be matched to the other folds. Use fewer folds or 'ovr'."
        )
    aligned = np.full((len(out), len(classes)), np.finfo(float).min)
    aligned[:, np.searchsorted(classes, known)] = out
    return aligned


def metric_scores(model: Any, X: Any, classes: Any) -> Any:
    """What the metrics get besides the labels.

    Class probabilities, or, for a binary classifier without them, the decision
    values of the positive class (one-dimensional). None if it has neither.
    """
    if hasattr(model, "predict_proba"):
        return align_output(model.predict_proba(X), "predict_proba", model, classes)
    if not isinstance(classes, list) and len(classes) == 2 and hasattr(model, "decision_function"):
        values = np.asarray(model.decision_function(X), dtype=float)
        return values if values.ndim == 1 else None
    return None


def routing_stats(
    fold_indices: np.ndarray, n_folds: int | None, new_rows: str = "global"
) -> dict[str, Any]:
    """Summarize where a batch of rows is routed.

    Args:
        fold_indices: Fold index per row, ``-1`` for rows routed to the
            general model (IDs not seen during training) and ``-2`` for rows
            without a score (the first block of ``TimeFolds``).
        n_folds: Number of fold models, or None when the backend has no
            per-fold routing (bagging); ``fold_counts`` is then empty.
        new_rows: What scores the general rows: ``"global"`` or ``"average"``.

    Returns:
        Dict with ``n_rows``, ``n_seen`` (rows routed to a held-out model),
        ``n_general`` (rows routed to the general model), ``n_unscored``,
        ``new_rows`` (which kind of model scored the general rows), ``share_general``
        (``n_general / n_rows``) and ``fold_counts`` (``{fold: n_rows}``
        for every fold, including empty ones).
    """
    fold_indices = np.asarray(fold_indices, dtype=np.int64)
    n_rows = len(fold_indices)
    n_general = int(np.count_nonzero(fold_indices == -1))
    n_unscored = int(np.count_nonzero(fold_indices == UNSCORED))
    fold_counts: dict[int, int] = {}
    if n_folds is not None:
        counts = np.bincount(fold_indices[fold_indices >= 0], minlength=n_folds)
        fold_counts = {int(k): int(c) for k, c in enumerate(counts)}
    return {
        "n_rows": n_rows,
        "n_seen": n_rows - n_general - n_unscored,
        "n_general": n_general,
        "n_unscored": n_unscored,
        "new_rows": new_rows,
        "share_general": n_general / n_rows if n_rows else 0.0,
        "fold_counts": fold_counts,
    }


def assemble(n_samples: int, parts: list[tuple[Any, np.ndarray]]) -> np.ndarray:
    """Put per-fold outputs back into row order.

    Args:
        n_samples: Number of rows.
        parts: ``(rows, output)`` pairs, ``rows`` being row numbers or a slice.

    Returns:
        Array whose dtype can hold every output: string labels differ in
        length when a model does not know the longest class. Rows in no part
        are NaN, for which integers become floats and strings objects.
    """
    first = parts[0][1]
    shapes = {out.shape[1:] for _rows, out in parts}
    if len(shapes) > 1:
        raise ValueError(
            "The fold models return different numbers of columns "
            f"({sorted(shape[0] for shape in shapes if shape)}), for example because a "
            "category is missing from a fold. Fix the columns (e.g. OneHotEncoder(categories="
            "...)), or use OOSPipeline, which fits transformer and model together."
        )
    dtype = np.result_type(*(out.dtype for _rows, out in parts))
    covered = np.zeros(n_samples, dtype=bool)
    for rows, _out in parts:
        covered[rows] = True
    if covered.all():
        result = np.empty((n_samples, *first.shape[1:]), dtype)
    else:
        dtype = np.result_type(dtype, np.float32) if dtype.kind in "biuf" else np.dtype(object)
        result = np.full((n_samples, *first.shape[1:]), np.nan, dtype)
    for rows, out in parts:
        result[rows] = out
    return result


def pick_labels(classes: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Most probable label of every row, NaN for rows without probabilities."""
    scored = np.flatnonzero(~np.isnan(probs).any(axis=1))
    if len(scored) == 0:
        return np.full(len(probs), np.nan)
    return assemble(len(probs), [(scored, classes[np.argmax(probs[scored], axis=1)])])


def drop_unscored(
    predictions: np.ndarray, y: Any, sample_weight: Any | None
) -> tuple[np.ndarray, np.ndarray, Any | None]:
    """``(y, predictions, sample_weight)`` of the rows that have a prediction."""
    y = np.asarray(y)
    missing = pd.isna(predictions)
    if missing.ndim > 1:
        missing = missing.any(axis=1)
    if not missing.any():
        return y, predictions, sample_weight
    keep = ~missing
    predictions = predictions[keep]
    if predictions.dtype == object or y.dtype.kind in "biu":
        predictions = predictions.astype(y.dtype)
    weight = None if sample_weight is None else np.asarray(sample_weight)[keep]
    return y[keep], predictions, weight


def dispatch_predict(
    models: list[Any],
    general_model: Any,
    X_features: pd.DataFrame | np.ndarray,
    fold_indices: np.ndarray,
    method: str = "predict",
    classes: Any = None,
) -> np.ndarray:
    """Route each row to its fold model and assemble predictions.

    Each row is directed to the fold model that held it out during training,
    ensuring out-of-sample predictions. Rows with IDs not seen during training
    are routed to the general model (fold index -1).

    Args:
        models: Trained fold models, indexed by fold number.
        general_model: Fallback model trained on all data, used for unseen IDs.
        X_features: Feature matrix with the ID column already removed.
        fold_indices: Fold of every row, ``-1`` for the general model.
        method: Name of the model method to call. Typically ``"predict"``,
            ``"predict_proba"``, ``"decision_function"``, or ``"transform"``.
        classes: Full class labels (see ``align_output``), or None.

    Returns:
        Predictions assembled in the original row order. Shape depends on
        the called method: ``(n_samples,)`` for predict/decision_function,
        ``(n_samples, n_classes)`` for predict_proba.

    Raises:
        ValueError: If the input is empty and no predictions are generated.
    """
    is_df = isinstance(X_features, pd.DataFrame)
    # Avoid materializing a full array copy for DataFrame input
    X_arr = np.asarray(X_features) if not is_df else None
    n_samples = len(X_features)
    unique_folds = np.unique(fold_indices)
    unscored = fold_indices == UNSCORED
    if unscored.any():
        warnings.warn(
            f"{int(unscored.sum())} of {n_samples} rows are from the start of the training "
            "period, for which no model trained on earlier data exists. Their predictions "
            "are NaN.",
            UserWarning,
            stacklevel=4,
        )
        unique_folds = unique_folds[unique_folds != UNSCORED]
    # Nothing to score: one row through the general model gives the output format
    probe = len(unique_folds) == 0 and n_samples > 0
    if probe:
        unique_folds = np.array([-1])

    parts: list[tuple[Any, Any]] = []
    for fold in unique_folds:
        # One model for all rows (e.g. only new IDs): no copies
        single = len(unique_folds) == 1 and not unscored.any()
        mask: Any = slice(None) if single else np.flatnonzero(fold_indices == fold)
        if probe:
            mask = slice(0, 1)
        model = general_model if fold == -1 else models[fold]
        if isinstance(X_features, pd.DataFrame):
            # Preserve DataFrame type to avoid feature name warnings
            X_slice = X_features if single else X_features.iloc[mask]
        else:
            assert X_arr is not None
            X_slice = X_arr[mask]
        sub_result = getattr(model, method)(X_slice)

        # Sparse transformer outputs are densified for row-order assembly
        if sparse.issparse(sub_result):
            sub_result = sub_result.toarray()

        sub_result = align_output(sub_result, method, model, classes)
        if method == "transform":
            sub_result = np.asarray(sub_result)  # set_output("pandas") gives frames
        if probe:
            is_list = isinstance(sub_result, list)
            sub_result = [out[:0] for out in sub_result] if is_list else sub_result[:0]
            mask = slice(0, 0)
        parts.append((mask, sub_result))

    if not parts:
        raise ValueError("No predictions generated — empty input")
    # Multi-output predict_proba returns a list of arrays
    if isinstance(parts[0][1], list):
        outputs: Any = [
            assemble(n_samples, [(mask, out[i]) for mask, out in parts])
            for i in range(len(parts[0][1]))
        ]
        return outputs
    return assemble(n_samples, parts)
