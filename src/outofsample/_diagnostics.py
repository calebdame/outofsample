"""Diagnostics: conformal interval coverage, routing and distribution shift.

Pure functions returning pandas DataFrames or dicts, with no plotting
dependencies. The interval diagnostics are also exposed as thin methods on
``OOSConformalRegressor``; ``routing_report``, ``drift_report`` and
``classifier_two_sample_test`` are public functions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from ._binning import assign_bins, occupied_cuts, quantile_cuts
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
    return pd.DataFrame(rows)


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
        return pd.DataFrame(rows)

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
    return pd.DataFrame(rows)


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
    return routing_stats(folds, n_folds)


# ----------------------------------------------------------------------
# Distribution shift
# ----------------------------------------------------------------------

#: PSI thresholds for the ``severity`` column of ``drift_report``.
PSI_MODERATE = 0.1
PSI_MAJOR = 0.25
_PSI_EPS = 1e-4


def _feature_frames(
    X_reference: Any,
    X_current: Any,
    model: Any | None,
    id_col: str | int | None,
    group_col: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strip ID/group columns and align the two frames' feature columns."""
    if model is not None:
        id_col = getattr(model, "id_col", id_col) if id_col is None else id_col
        group_col = getattr(model, "group_col", group_col) if group_col is None else group_col
    frames = []
    for X in (X_reference, X_current):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if id_col is not None:
            df, _, _ = extract_ids_and_features(df, id_col)
        if group_col is not None and group_col in df.columns:
            df = df.drop(columns=[group_col])
        frames.append(df)
    ref, cur = frames
    missing = [c for c in ref.columns if c not in cur.columns]
    if missing:
        raise ValueError(f"X_current is missing reference columns: {missing}")
    return ref, cur[list(ref.columns)]


def _is_numeric(series: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    ) or pd.api.types.is_datetime64_any_dtype(series)


def _as_float(series: pd.Series) -> np.ndarray:
    """Numeric (or datetime) column as float with NaN for missing values."""
    if pd.api.types.is_datetime64_any_dtype(series):
        values = series.to_numpy(dtype="datetime64[ns]").astype("int64").astype(float)
        values[series.isna().to_numpy()] = np.nan
        return values
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _psi(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    """Population stability index of two count vectors over the same bins."""
    p = np.clip(ref_counts / max(ref_counts.sum(), 1), _PSI_EPS, None)
    q = np.clip(cur_counts / max(cur_counts.sum(), 1), _PSI_EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _numeric_drift(ref: np.ndarray, cur: np.ndarray, bins: int) -> dict[str, Any]:
    ref_ok, cur_ok = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref_ok) == 0 or len(cur_ok) == 0:
        return {"psi": np.nan, "test": "ks", "statistic": np.nan, "p_value": np.nan}
    # Quantile bins of the reference; outer bins are open-ended
    cuts = quantile_cuts(ref_ok, bins)
    ref_counts = np.bincount(assign_bins(ref_ok, cuts), minlength=len(cuts) + 1)
    cur_counts = np.bincount(assign_bins(cur_ok, cuts), minlength=len(cuts) + 1)
    # Missing values form their own bin
    ref_counts = np.append(ref_counts, len(ref) - len(ref_ok))
    cur_counts = np.append(cur_counts, len(cur) - len(cur_ok))
    ks = stats.ks_2samp(ref_ok, cur_ok)
    return {
        "psi": _psi(ref_counts, cur_counts),
        "test": "ks",
        "statistic": float(ks.statistic),
        "p_value": float(ks.pvalue),
    }


def _categorical_drift(ref: pd.Series, cur: pd.Series) -> dict[str, Any]:
    ref_str = ref.astype(object).where(ref.notna(), "<missing>").astype(str)
    cur_str = cur.astype(object).where(cur.notna(), "<missing>").astype(str)
    categories = sorted(set(ref_str.unique()) | set(cur_str.unique()))
    ref_counts = ref_str.value_counts().reindex(categories, fill_value=0).to_numpy()
    cur_counts = cur_str.value_counts().reindex(categories, fill_value=0).to_numpy()
    if len(categories) < 2:
        statistic, p_value = 0.0, 1.0
    else:
        result = stats.chi2_contingency(np.vstack([ref_counts, cur_counts]))
        statistic, p_value = float(result[0]), float(result[1])
    return {
        "psi": _psi(ref_counts, cur_counts),
        "test": "chi2",
        "statistic": statistic,
        "p_value": p_value,
    }


def _severity(psi: float) -> str:
    if np.isnan(psi):
        return "unknown"
    if psi >= PSI_MAJOR:
        return "major"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "none"


def drift_report(
    X_reference: Any,
    X_current: Any,
    *,
    model: Any | None = None,
    id_col: str | int | None = None,
    group_col: str | None = None,
    bins: int = 10,
) -> pd.DataFrame:
    """Per-feature distribution shift between training and scoring data.

    For every feature column, compares the reference sample (typically
    the training data) with the current sample (the data being scored):

    - **PSI** (population stability index) over the reference's quantile
      bins for numeric features (outer bins open-ended, values that fill a
      whole bin separate), or over the categories for categorical ones;
      missing values are a bin of their own and empty bins are smoothed to
      a proportion of ``1e-4``.
    - A two-sample test: Kolmogorov-Smirnov for numeric features (on the
      non-missing values), chi-square on the category counts for
      categorical features (bool, object, string and category dtypes).
    - The share of missing values in each sample and its change.
    - ``severity`` from the conventional PSI thresholds: ``"none"`` below
      0.1, ``"moderate"`` from 0.1, ``"major"`` from 0.25 (``"unknown"``
      when a sample has no non-missing values).

    p-values are per feature and not adjusted for multiple testing; with
    large samples tiny, irrelevant shifts are "significant", so read them
    together with PSI. Nothing is stored on the model: pass the reference
    data explicitly.

    Args:
        X_reference: Reference data (DataFrame or array).
        X_current: Data to compare against the reference; must contain the
            reference's feature columns.
        model: Optional fitted wrapper whose ``id_col`` and ``group_col``
            are dropped from both samples (explicit arguments win).
        id_col: ID column to drop (name or position), or None.
        group_col: Group column to drop, or None.
        bins: Number of quantile bins for numeric features.

    Returns:
        DataFrame with one row per feature (in reference column order) and
        columns ``feature``, ``kind``, ``psi``, ``severity``, ``test``,
        ``statistic``, ``p_value``, ``missing_reference``,
        ``missing_current``, ``missing_delta``.
    """
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
        raise ValueError(f"bins must be an integer >= 2, got {bins!r}")
    ref_df, cur_df = _feature_frames(X_reference, X_current, model, id_col, group_col)
    rows = []
    for col in ref_df.columns:
        ref, cur = ref_df[col], cur_df[col]
        if _is_numeric(ref) and _is_numeric(cur):
            kind = "numeric"
            result = _numeric_drift(_as_float(ref), _as_float(cur), bins)
        else:
            kind = "categorical"
            result = _categorical_drift(ref, cur)
        miss_ref = float(ref.isna().mean())
        miss_cur = float(cur.isna().mean())
        rows.append(
            {
                "feature": col,
                "kind": kind,
                "psi": result["psi"],
                "severity": _severity(result["psi"]),
                "test": result["test"],
                "statistic": result["statistic"],
                "p_value": result["p_value"],
                "missing_reference": miss_ref,
                "missing_current": miss_cur,
                "missing_delta": miss_cur - miss_ref,
            }
        )
    return pd.DataFrame(rows)


def _encode_for_default(df: pd.DataFrame) -> tuple[pd.DataFrame, list[bool]]:
    """Prepare mixed-type columns for HistGradientBoostingClassifier.

    Categories are passed as integer codes with a column mask, which every
    supported scikit-learn version accepts (dtype detection needs 1.4).

    Returns:
        ``(encoded, is_categorical)``.
    """
    out = {}
    categorical = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            out[col] = _as_float(series)
        elif _is_numeric(series):
            out[col] = series
        else:
            codes = series.astype(object).where(series.notna(), None).astype("category").cat.codes
            out[col] = codes.astype(float).where(codes >= 0)  # NaN marks missing values
            categorical.append(True)
            continue
        categorical.append(False)
    return pd.DataFrame(out, index=df.index), categorical


def classifier_two_sample_test(
    X_reference: Any,
    X_current: Any,
    *,
    estimator: Any | None = None,
    model: Any | None = None,
    id_col: str | int | None = None,
    group_col: str | None = None,
    cv: int = 5,
    random_state: int | None = None,
    n_top_features: int = 10,
) -> dict[str, Any]:
    """Classifier two-sample test for multivariate distribution shift.

    Trains a domain classifier to tell reference rows (label 0) from
    current rows (label 1) and scores every row out-of-sample with
    stratified ``cv``-fold cross-validation. If the samples come from the
    same distribution the out-of-sample AUC is about 0.5; an AUC well above
    0.5 means the classifier found a difference — including interactions
    between features that per-feature tests miss.

    The p-value is the one-sided Mann-Whitney U test of the current rows'
    OOS scores against the reference rows' (the U statistic is the AUC
    times ``n_reference * n_current``). Scores from different folds come
    from different models, so it is an approximation; prefer the AUC as an
    effect size and the p-value as a screen.

    Args:
        X_reference: Reference data (typically the training data).
        X_current: Data to compare (typically the data being scored).
        estimator: Classifier with ``predict_proba`` or
            ``decision_function``. Defaults to
            ``HistGradientBoostingClassifier`` with categorical support
            (non-numeric columns are converted to ``category``; custom
            estimators receive the columns unchanged).
        model: Optional fitted wrapper whose ``id_col`` and ``group_col``
            are dropped from both samples.
        id_col: ID column to drop, or None.
        group_col: Group column to drop, or None.
        cv: Number of stratified folds.
        random_state: Seed for the folds (and the default estimator).
        n_top_features: Number of features listed in ``top_features``.

    Returns:
        Dict with ``auc``, ``p_value``, ``n_reference``, ``n_current`` and
        ``top_features`` — a Series of the largest feature importances of
        the domain classifier refitted on all rows, or None when the
        estimator exposes neither ``feature_importances_`` nor ``coef_``
        (the default does not; pass e.g. a ``RandomForestClassifier`` to
        get them).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    ref_df, cur_df = _feature_frames(X_reference, X_current, model, id_col, group_col)
    X_all = pd.concat([ref_df, cur_df], ignore_index=True)
    y_all = np.concatenate([np.zeros(len(ref_df), dtype=int), np.ones(len(cur_df), dtype=int)])
    if estimator is None:
        X_all, categorical = _encode_for_default(X_all)
        est: Any = HistGradientBoostingClassifier(
            categorical_features=categorical, random_state=random_state
        )
    else:
        est = clone(estimator)

    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    method = "predict_proba" if hasattr(est, "predict_proba") else "decision_function"
    scores = cross_val_predict(est, X_all, y_all, cv=splitter, method=method)
    if scores.ndim == 2:
        scores = scores[:, 1]
    auc = float(roc_auc_score(y_all, scores))
    p_value = float(
        stats.mannwhitneyu(scores[y_all == 1], scores[y_all == 0], alternative="greater").pvalue
    )

    top_features = None
    importances = None
    if estimator is not None:  # the default estimator exposes no importances
        full = clone(est).fit(X_all, y_all)
        importances = getattr(full, "feature_importances_", None)
        if importances is None and hasattr(full, "coef_"):
            importances = np.abs(np.ravel(full.coef_))
    if importances is not None and len(importances) == X_all.shape[1]:
        top_features = (
            pd.Series(importances, index=X_all.columns, name="importance")
            .sort_values(ascending=False)
            .head(n_top_features)
        )

    return {
        "auc": auc,
        "p_value": p_value,
        "n_reference": len(ref_df),
        "n_current": len(cur_df),
        "top_features": top_features,
    }
