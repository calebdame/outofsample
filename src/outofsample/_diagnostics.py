"""Diagnostics: conformal interval coverage, routing and distribution shift.

Pure functions returning pandas DataFrames or dicts, with no plotting
dependencies. The interval diagnostics are also exposed as thin methods on
``OOSConformalRegressor``; ``routing_report`` is a
public function.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ._binning import assign_bins, occupied_cuts
from ._polars import like_input
from ._prediction import routing_stats
from ._rows import check_ids, predict_rows, route_rows
from ._validation import extract_ids_and_features, validate_target

_DEFAULT_ALPHAS = (0.01, 0.05, 0.10, 0.20, 0.32, 0.50)


def coverage_curve(
    model: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None = None,
    alphas: Any | None = None,
) -> pd.DataFrame:
    """Empirical coverage and mean width across a grid of alphas.

    Rides on multi-alpha intervals — the model is not refit.

    Args:
        model: A fitted ``OOSConformalRegressor``.
        X: Input data.
        y: True targets.
        ids: Explicit ID array.
        alphas: Iterable of miscoverage rates. Defaults to
            ``(0.01, 0.05, 0.10, 0.20, 0.32, 0.50)``.

    Returns:
        DataFrame with columns ``alpha``, ``target_coverage``,
        ``empirical_coverage``, ``mean_width`` — one row per alpha.
    """
    alpha_grid = _DEFAULT_ALPHAS if alphas is None else tuple(alphas)
    y_arr = validate_target(y, single_output_for=type(model).__name__)
    rows = []
    parts = model._interval_parts(X, ids)  # the models predict once for all alphas
    for a in alpha_grid:
        if not 0 < a < 1:
            raise ValueError(f"alpha must be in (0, 1), got {a}")
        intervals = model._interval_from_parts(parts, a)
        intervals = intervals[scored := ~np.isnan(intervals[:, 0])]
        covered = (y_arr[scored] >= intervals[:, 0]) & (y_arr[scored] <= intervals[:, 1])
        rows.append(
            {
                "alpha": a,
                "target_coverage": 1 - a,
                "empirical_coverage": float(covered.mean()),
                "mean_width": float((intervals[:, 1] - intervals[:, 0]).mean()),
            }
        )
    return like_input(X, pd.DataFrame(rows))


def conditional_coverage(
    model: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None = None,
    by: Any = None,
    bins: int = 10,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Coverage and mean width per bin of a conditioning variable.

    Reveals conditional under-coverage that marginal coverage hides —
    the failure mode Mondrian conformal fixes.

    Args:
        model: A fitted ``OOSConformalRegressor``.
        X: Input data.
        y: True targets.
        ids: Explicit ID array.
        by: Conditioning variable: ``None`` resolves to the Mondrian
            binning variable when Mondrian is fitted, otherwise
            ``"prediction"``; ``"prediction"`` bins by the point
            prediction; ``"difficulty"`` bins by predicted residual
            magnitude (requires a fitted residual predictor); a column
            name bins by that column of X, which does not have to be a
            feature of the model; an array or Series with one value per row
            bins by these values.
        bins: Number of quantile bins for numeric variables. A variable with
            at most this many distinct values gets one bin per value.
            Categorical variables bin by category.
        alpha: Override miscoverage rate. None uses the fitted alpha.

    Returns:
        DataFrame with columns ``bin``, ``bin_lower``, ``bin_upper``,
        ``n``, ``coverage``, ``mean_width``. For categorical variables,
        ``bin`` holds the category and the edge columns are NaN. Missing
        values of a numeric variable form the last bin, with NaN edges.
    """
    y_arr = validate_target(y, single_output_for=type(model).__name__)
    if not (by is None or isinstance(by, (str, int))):
        by = np.asarray(by)
        if by.shape != (len(y_arr),):
            raise ValueError(
                f"by must have one value per row, got shape {by.shape} for {len(y_arr)} rows"
            )
    elif by not in (None, "prediction", "difficulty") and _is_extra_column(model, X, by):
        by, X = X[by].to_numpy(), X.drop(columns=[by])
    intervals = model.predict_interval(X, ids=ids, alpha=alpha)
    covered = (y_arr >= intervals[:, 0]) & (y_arr <= intervals[:, 1])
    widths = intervals[:, 1] - intervals[:, 0]
    values = _resolve_by(model, X, ids, by)
    scored = ~np.isnan(widths)  # rows without an interval (time folds)
    covered, widths, values = covered[scored], widths[scored], values[scored]

    if values.dtype.kind in ("O", "U", "S"):
        values = values.astype(str)
        rows = []
        for cat in np.unique(values):
            mask = values == cat
            rows.append(
                {
                    "bin": cat,
                    "bin_lower": np.nan,
                    "bin_upper": np.nan,
                    "n": int(mask.sum()),
                    "coverage": float(covered[mask].mean()),
                    "mean_width": float(widths[mask].mean()),
                }
            )
        return like_input(X, pd.DataFrame(rows))

    values = np.asarray(values, dtype=float)
    missing = np.isnan(values)
    present = values[~missing]
    cuts = occupied_cuts(present, bins) if len(present) else np.array([])
    edges = np.r_[present.min(initial=np.inf), cuts, present.max(initial=-np.inf)]
    # Missing values form their own bin, after the others
    idx = np.where(missing, len(cuts) + 1, assign_bins(values, cuts))
    rows = []
    for b in np.unique(idx).tolist():
        mask = idx == b
        is_missing = b == len(cuts) + 1
        rows.append(
            {
                "bin": b,
                "bin_lower": np.nan if is_missing else float(edges[b]),
                "bin_upper": np.nan if is_missing else float(edges[b + 1]),
                "n": int(mask.sum()),
                "coverage": float(covered[mask].mean()),
                "mean_width": float(widths[mask].mean()),
            }
        )
    return like_input(X, pd.DataFrame(rows))


def _is_extra_column(model: Any, X: Any, by: Any) -> bool:
    """True for a column that the model does not know."""
    if not isinstance(X, pd.DataFrame) or by not in X.columns:
        return False
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return False
    time_col = getattr(getattr(model, "cv", None), "time_col", None)
    used = {model.id_col, model.group_col, getattr(model, "mondrian", None), time_col}
    return by not in used and by not in names


def _resolve_by(model: Any, X: Any, ids: Any | None, by: Any) -> np.ndarray:
    """Resolve the conditioning variable (see ``conditional_coverage``)."""
    if isinstance(by, np.ndarray):
        return by
    if by is None:
        by = model.mondrian if getattr(model, "mondrian", None) is not None else "prediction"
    if by == "prediction":
        return np.asarray(model.predict(X, ids=ids))
    if by == "difficulty":
        if not hasattr(model, "residual_predictor_"):
            raise ValueError(
                "by='difficulty' requires a fitted residual predictor "
                "(use normalize=True or mondrian='difficulty')"
            )
        return np.asarray(model.residual_predictor_.predict(X, ids=ids))
    X_features, _, _ = extract_ids_and_features(X, model.id_col, ids=ids)
    if by not in X_features.columns:
        raise ValueError(f"conditioning column '{by}' not found in X")
    return X_features[by].to_numpy()


# ----------------------------------------------------------------------
# Routing
# ----------------------------------------------------------------------


def _router(model: Any) -> tuple[Any, int | None]:
    """Find the fitted wrapper whose ID map routes the predictions of ``model``.

    Returns:
        ``(owner, n_folds)``: the wrapper that holds the ID map and the
        number of fold models (None for bagging PU, which routes to
        out-of-bag models instead of folds).
    """
    if hasattr(model, "repeats_"):  # OOSRepeated: every repeat knows the same IDs
        return _router(model.repeats_[0])
    if hasattr(model, "meta_models_"):  # stacking (its final_estimator_ is the meta-model)
        return model, len(model.meta_models_)
    if hasattr(model, "final_estimator_"):  # OOSPipeline
        return _router(model.final_estimator_)
    if hasattr(model, "pu_estimator_"):  # OOSPUClassifier
        if getattr(model, "method", None) == "bagging":
            return model, None
        return _router(model.pu_estimator_)
    inner = getattr(model, "oos_classifier_", None)
    if inner is None:
        inner = getattr(model, "oos_regressor_", None)
    if inner is None:
        inner = getattr(model, "lower_regressor_", None)
    if inner is not None:  # calibrated / conformal / CQR wrappers
        return _router(inner)
    if hasattr(model, "id_to_fold_") and hasattr(model, "models_"):
        return model, len(model.models_)
    raise TypeError(f"{type(model).__name__} is not a fitted outofsample wrapper with ID routing")


def routing_report(model: Any, X: Any, *, ids: Any | None = None) -> dict[str, Any]:
    """Report how prediction rows would be routed, without predicting.

    Rows whose ID was seen during training are scored by the fold model
    that held them out (out-of-sample), and so are new rows of a known group
    when ``X`` has the ``group_col``; other rows with unseen IDs are scored by
    the general model. A high ``share_general`` on data you expected to
    overlap with the training set usually means an ID mismatch (e.g. IDs
    re-keyed or re-typed upstream); on genuinely new data it is expected.

    Works for every fitted wrapper (``OOSClassifier``, ``OOSRegressor``,
    ``OOSTransformer``, ``OOSCalibratedClassifier``,
    ``OOSConformalRegressor``, ``OOSConformalQuantileRegressor``,
    ``OOSConformalClassifier``, ``OOSPUClassifier``, the stacking
    estimators, ``OOSPipeline``),
    including models restored with ``load_model``. The statistics match
    the ``last_routing_`` attribute that a prediction call on the same rows
    records.

    Args:
        model: A fitted outofsample wrapper.
        X: Input data containing the ID column (or pass ``ids``).
        ids: Explicit ID array when ``X`` does not contain an ID column.

    Returns:
        Dict with ``n_rows``, ``n_seen``, ``n_general``, ``share_general``
        and ``fold_counts`` (``{fold: n_rows}``; empty for bagging PU, whose
        out-of-bag routing is not per fold).

    Raises:
        TypeError: If ``model`` is not a fitted outofsample wrapper.
        ValueError: Under ``strict=True``, if the IDs cannot match the
            training IDs' type (the same check prediction applies).
    """
    check_is_fitted(model)
    owner, n_folds = _router(model)
    # Pipelines and PU models hand their inner models explicit IDs
    source = model if hasattr(model, "_id_source_") else owner
    rows = predict_rows(source, X, ids)
    if source is not owner:
        check_ids(owner, rows.ids)
    # Bagging has row numbers of the out-of-bag matrix, not folds
    bagging = n_folds is None
    folds = np.minimum(owner._bag_rows(rows), 0) if bagging else route_rows(owner, rows)
    setting: Any = getattr(model, "new_rows", None) or getattr(owner, "new_rows", "global")
    return routing_stats(folds, n_folds, setting)
