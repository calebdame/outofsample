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

from ._routing import route_ids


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


def dispatch_predict(
    models: list[Any],
    general_model: Any,
    X_features: pd.DataFrame | np.ndarray,
    id_to_fold: dict[Any, int],
    ids: np.ndarray,
    method: str = "predict",
    classes: np.ndarray | None = None,
    routing: dict[str, Any] | None = None,
) -> np.ndarray:
    """Route each row to its fold model and assemble predictions.

    Each row is directed to the fold model that held it out during training,
    ensuring out-of-sample predictions. Rows with IDs not seen during training
    are routed to the general model (fold index -1).

    Args:
        models: Trained fold models, indexed by fold number.
        general_model: Fallback model trained on all data, used for unseen IDs.
        X_features: Feature matrix with the ID column already removed.
        id_to_fold: Mapping from sample ID to its assigned fold index.
        ids: 1-D array of identifiers, one per row of X_features.
        method: Name of the model method to call. Typically ``"predict"``,
            ``"predict_proba"``, ``"decision_function"``, or ``"transform"``.
        classes: Full sorted class labels. When given and ``method`` is
            ``"predict_proba"``, each model's output columns are aligned to
            this class set (fold models trained on splits missing a rare
            class output fewer columns).
        routing: Optional dict that is filled with the routing statistics
            of this call (see ``routing_stats``). Costs one ``bincount``.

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
    fold_indices = route_ids(id_to_fold, ids)
    unique_folds = np.unique(fold_indices)
    if routing is not None:
        routing.update(routing_stats(fold_indices, len(models)))

    # Result is an ndarray, or a list of ndarrays for multi-output predict_proba
    result: Any = None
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

        # Multi-output predict_proba returns a list of arrays
        if isinstance(sub_result, list):
            if result is None:
                result = [
                    np.empty((n_samples, arr.shape[1]), dtype=arr.dtype) for arr in sub_result
                ]
            for i, arr in enumerate(sub_result):
                result[i][mask] = arr
        else:
            if result is None:
                if sub_result.ndim == 1:
                    result = np.empty(n_samples, dtype=sub_result.dtype)
                else:
                    result = np.empty((n_samples, *sub_result.shape[1:]), dtype=sub_result.dtype)
            result[mask] = sub_result

    if result is None:
        raise ValueError("No predictions generated — empty input")
    return result
