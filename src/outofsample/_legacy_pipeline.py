"""Prediction with ``OOSPipeline`` models saved by outofsample 1.1.0 or earlier.

Those pipelines wrapped every step in an ``OOSTransformer`` and passed its
out-of-sample output on to the next step. With target-dependent steps they
also held one chain of transformers per fold (``fold_chains_``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ._prediction import dispatch_predict
from ._rows import predict_rows, route_rows, with_group_column


def final_step_input(pipeline: Any, X: Any, ids: Any | None) -> tuple[pd.DataFrame, np.ndarray]:
    """Run X through the transformer steps of an old pipeline.

    Args:
        pipeline: The loaded ``OOSPipeline``.
        X: Input data.
        ids: Explicit ID array.

    Returns:
        Input frame and IDs for the final estimator.
    """
    transformers = pipeline.transformers_
    final = pipeline.final_estimator_
    if isinstance(pipeline.id_col, int) and transformers:
        raise ValueError(
            "This pipeline was fitted with an integer id_col by outofsample 1.1.0 or "
            "earlier, which used a feature as the ID after the first step. Fit it again."
        )
    rows = predict_rows(pipeline, X, ids)
    fold_chains = vars(pipeline).get("fold_chains_") or []
    nested_from = vars(pipeline).get("nested_from_") if fold_chains else None
    regular = transformers if nested_from is None else transformers[:nested_from]
    current = rows.features
    for name, step in regular:
        out = dispatch_predict(
            step.models_,
            step.general_model_,
            _as_fitted_frame(current, step),
            route_rows(step, rows),
            "transform",
        )
        current = _stage_frame(out, name)
    if nested_from is not None:
        current = _through_fold_chains(
            current, transformers[nested_from:], fold_chains, route_rows(final, rows)
        )
    # The final estimator routes new rows of known groups by their group
    return with_group_column(pipeline, _as_fitted_frame(current, final), rows), rows.ids


def _through_fold_chains(
    current: pd.DataFrame, transformers: list[Any], fold_chains: list[Any], folds: np.ndarray
) -> pd.DataFrame:
    """Transform each row with the chain of its fold, new rows with the general one."""
    pieces: dict[int, np.ndarray] = {}
    for fold in np.unique(folds).tolist():
        part = current.iloc[np.flatnonzero(folds == fold)].reset_index(drop=True)
        for i, (name, step) in enumerate(transformers):
            if fold == -1:
                out = step.general_model_.transform(_as_fitted_frame(part, step))
            else:
                out = fold_chains[fold][i].transform(part)
            part = _stage_frame(out, name)
        pieces[fold] = part.to_numpy()
    result = np.empty((len(folds), next(iter(pieces.values())).shape[1]))
    for fold, values in pieces.items():
        result[folds == fold] = values
    return pd.DataFrame(result)


def _stage_frame(out: Any, name: str) -> pd.DataFrame:
    """Output of step ``name`` with the column names the next step was fitted on."""
    out = np.asarray(out.toarray() if sparse.issparse(out) else out)
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    return pd.DataFrame(out, columns=[f"{name}_{i}" for i in range(out.shape[1])])


def _as_fitted_frame(frame: pd.DataFrame, step: Any) -> pd.DataFrame:
    """Label a pure feature frame the way the models of a fitted step were trained."""
    names = getattr(step, "feature_names_in_", None)
    if names is not None and len(names) == frame.shape[1]:
        return frame.set_axis([c if not isinstance(c, str) else str(c) for c in names], axis=1)
    return frame.set_axis(range(frame.shape[1]), axis=1)
