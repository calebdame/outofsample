"""Convenience functions for out-of-sample workflows.

Provides ``predict_oos`` for one-shot OOS predictions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Pickles written by outofsample <= 1.1.0 refer to these names in this module
from ._pipeline import OOSPipeline  # noqa: F401
from ._splits import _FixedSplitter  # noqa: F401


def predict_oos(
    estimator: Any,
    X: Any,
    y: Any,
    *,
    id_col: str | int | None = "id",
    ids: Any | None = None,
    cv: int | Any = 5,
    random_state: int | None = None,
    stratified: bool = True,
    scoring: str | list[str] | dict[str, Any] | None = None,
    verbose: int = 0,
    group_col: str | None = None,
    strict: bool = True,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Fit and return out-of-sample predictions in one call.

    Constructs a temporary OOS wrapper, fits it, extracts results in
    original row order, and discards the model. Use this when you only
    need the OOS predictions and don't need the fitted model.

    Args:
        estimator: Any scikit-learn-compatible estimator.
        X: Training data, optionally containing the ID column.
        y: Target values.
        id_col: Column name or index for unique identifiers, or None.
        ids: Explicit ID array when X does not contain an ID column.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for fold splitting.
        stratified: Use StratifiedKFold for binary classification.
        scoring: Metrics to compute. Same format as ``OOSClassifier.scoring``.
        verbose: Verbosity level. 0 = silent, 1 = progress bar.
        group_col: Column name for group-aware fold splitting.
        strict: Raise instead of warn when the CV splitter breaks the
            out-of-sample guarantee or a metric name is unknown.
        n_jobs: Number of folds fitted at the same time, in threads.

    Returns:
        Dict with the following keys, all in **original row order**
        (``result[i]`` corresponds to ``X[i]``) as long as the splitter holds
        every row out exactly once (always true for integer ``cv``; a custom
        splitter such as ``TimeSeriesSplit`` that never holds some rows out
        yields only the held-out rows, sorted by row position — use
        ``"ids"`` to align them):

        - ``"predictions"`` — OOS predictions (ndarray)
        - ``"probabilities"`` — OOS probabilities, classifiers only (ndarray or None)
        - ``"ids"`` — sample IDs (ndarray)
        - ``"fold_indices"`` — which fold model made each prediction (ndarray)
        - ``"cv_results"`` — overall and per-fold metrics (dict)

    Examples:
        >>> from outofsample import predict_oos
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> result = predict_oos(RandomForestClassifier(), X, y, id_col="id", cv=5)
        >>> result["predictions"]  # OOS predictions in original row order
    """
    from ._estimators import OOSModel

    wrapper = OOSModel(
        estimator,
        id_col=id_col,
        cv=cv,
        random_state=random_state,
        stratified=stratified,
        scoring=scoring,
        verbose=verbose,
        group_col=group_col,
        strict=strict,
        n_jobs=n_jobs,
    )
    wrapper.fit(X, y, ids=ids)

    oos = wrapper.get_oos_predictions()

    # Reorder from fold order to original row order
    # oos_index_ contains the original row indices for each fold
    all_orig_indices = np.concatenate(wrapper.oos_index_)
    sort_order = np.argsort(all_orig_indices)

    result: dict[str, Any] = {
        "predictions": oos["predictions"][sort_order],
        "ids": oos["ids"][sort_order],
        "fold_indices": oos["fold_indices"][sort_order],
        "cv_results": wrapper.cv_results_,
        "probabilities": None,
    }

    if "probabilities" in oos:
        probs = oos["probabilities"]
        result["probabilities"] = (
            [p[sort_order] for p in probs] if isinstance(probs, list) else probs[sort_order]
        )

    return result
