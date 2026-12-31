"""Vectorized fold-dispatch prediction logic.

Routes each sample to the appropriate fold model based on its ID,
falling back to the general model for unseen IDs. Converts to numpy
once and uses boolean masks for efficient batched prediction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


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


def routing_stats(fold_indices: np.ndarray, n_folds: int | None) -> dict[str, Any]:
    """Summarize where a batch of rows is routed.

    Args:
        fold_indices: Fold index per row, ``-1`` for rows routed to the
            general model (IDs not seen during training).
        n_folds: Number of fold models, or None when the backend has no
            per-fold routing (bagging); ``fold_counts`` is then empty.

    Returns:
        Dict with ``n_rows``, ``n_seen`` (rows routed to a held-out model),
        ``n_general`` (rows routed to the general model), ``share_general``
        (``n_general / n_rows``) and ``fold_counts`` (``{fold: n_rows}``
        for every fold, including empty ones).
    """
    fold_indices = np.asarray(fold_indices, dtype=np.int64)
    n_rows = len(fold_indices)
    n_general = int(np.count_nonzero(fold_indices < 0))
    fold_counts: dict[int, int] = {}
    if n_folds is not None:
        counts = np.bincount(fold_indices[fold_indices >= 0], minlength=n_folds)
        fold_counts = {int(k): int(c) for k, c in enumerate(counts)}
    return {
        "n_rows": n_rows,
        "n_seen": n_rows - n_general,
        "n_general": n_general,
        "share_general": n_general / n_rows if n_rows else 0.0,
        "fold_counts": fold_counts,
    }


def assemble(n_samples: int, parts: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Put per-fold outputs back into row order.

    Args:
        n_samples: Number of rows.
        parts: ``(rows, output)`` pairs, ``rows`` being a mask or row numbers.

    Returns:
        Array whose dtype can hold every output: string labels differ in
        length when a model does not know the longest class.
    """
    first = parts[0][1]
    result = np.empty((n_samples, *first.shape[1:]), np.result_type(*(o.dtype for _, o in parts)))
    for rows, out in parts:
        result[rows] = out
    return result


def dispatch_predict(
    models: list[Any],
    general_model: Any,
    X_features: pd.DataFrame | np.ndarray,
    fold_indices: np.ndarray,
    method: str = "predict",
    classes: np.ndarray | None = None,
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
        classes: Full sorted class labels. When given and ``method`` is
            ``"predict_proba"``, each model's output columns are aligned to
            this class set (fold models trained on splits missing a rare
            class output fewer columns).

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

    parts: list[tuple[np.ndarray, Any]] = []
    for fold in unique_folds:
        mask = fold_indices == fold
        model = general_model if fold == -1 else models[fold]
        if isinstance(X_features, pd.DataFrame):
            # Preserve DataFrame type to avoid feature name warnings
            X_slice = X_features.iloc[mask.nonzero()[0]]
        else:
            assert X_arr is not None
            X_slice = X_arr[mask]
        sub_result = getattr(model, method)(X_slice)

        # Sparse transformer outputs are densified for row-order assembly
        if sparse.issparse(sub_result):
            sub_result = sub_result.toarray()

        if (
            classes is not None
            and method == "predict_proba"
            and not isinstance(sub_result, list)
            and hasattr(model, "classes_")
        ):
            sub_result = align_proba(sub_result, model.classes_, classes)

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
