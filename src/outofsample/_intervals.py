"""Conformal prediction intervals for regression.

Provides ``OOSConformalRegressor`` which wraps an ``OOSRegressor`` and
computes prediction intervals from the out-of-sample residuals
(cross-conformal), or CV+ intervals for new rows.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, MetaEstimatorMixin, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from ._binning import assign_bins, occupied_cuts
from ._diagnostics import conditional_coverage as _conditional_coverage
from ._diagnostics import coverage_curve as _coverage_curve
from ._estimators import OOSRegressor
from ._prediction import drop_unscored
from ._routing import (
    migrate_fitted_state,
    subfold_splits,
    unit_codes,
)
from ._rows import Rows, predict_rows, record_subfolds, route_rows, route_subfolds, with_general
from ._sklearn import WrapperTagsMixin, merge_sample_weight
from ._time import TimeFolds
from ._validation import (
    extract_ids_and_features,
    reset_fitted_state,
    validate_target,
)

# Minimum scores per (fold, bin) cell before Mondrian falls back to the
# corresponding non-Mondrian quantile
_MIN_MONDRIAN_BIN = 30

# CV+ searches one sorted residual list per fold up to this number of folds and
# sorts all shifted residuals for more (leave-one-out)
_MAX_CV_PLUS_LISTS = 50


def conformal_ranks(n: int, alpha: float) -> tuple[int, int]:
    """Ranks ``floor(alpha * (n + 1))`` and ``ceil((1 - alpha) * (n + 1))``.

    Rounding errors such as ``10 * (1 - 0.7) = 3.0000000000000004`` must not
    move a rank.
    """
    slack = 1e-12 * (n + 1)
    lower = int(np.floor(alpha * (n + 1) + slack))
    return lower, int(np.ceil((1 - alpha) * (n + 1) - slack))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Conformal quantile of nonconformity scores with finite-sample correction.

    Shared by every conformal wrapper in the package so the quantile rule
    is defined in one place. Returns the exact conformal order statistic:
    the k-th smallest score with ``k = ceil((n+1)(1-alpha))``, which
    covers an exchangeable score with probability ``>= 1-alpha``. When ``k > n`` (fewer than
    ``1/alpha - 1`` scores) no finite quantile reaches that and the
    result is ``inf``. NaN scores are ignored.

    Args:
        scores: Nonconformity scores (may be signed).
        alpha: Miscoverage rate in (0, 1).

    Returns:
        The k-th smallest score, or ``inf`` when ``k > n``.
    """
    scores = np.asarray(scores, dtype=float)
    scores = scores[~np.isnan(scores)]
    n = len(scores)
    if n == 0:
        return np.inf
    _low, k = conformal_ranks(n, alpha)
    if k > n:
        # Capping at the largest score would silently lower the coverage
        return np.inf
    # Exact order statistic; linear interpolation at level k/n would land
    # between the k-th and (k+1)-th scores (valid but wider)
    return float(np.partition(scores, k - 1)[k - 1])


def calibration_rows(fold_indices: np.ndarray, fold: int, *, forward: bool) -> np.ndarray:
    """Mask of the scores fold ``fold`` may use: other folds, or only earlier ones."""
    return fold_indices < fold if forward else fold_indices != fold


def cross_conformal_quantiles(
    scores: np.ndarray,
    fold_indices: np.ndarray,
    n_folds: int,
    alpha: float,
    *,
    forward: bool = False,
) -> tuple[np.ndarray, float]:
    """Cross-conformal quantiles: fold ``i`` uses the scores of all other folds.

    Args:
        scores: Nonconformity scores, one per OOS row.
        fold_indices: Fold that held out each row.
        n_folds: Number of folds.
        alpha: Miscoverage rate in (0, 1).
        forward: Use the scores of earlier folds only (time folds). The first
            fold then has no quantile (infinity).

    Returns:
        ``(per_fold, general)``: an array with one quantile per fold (for
        training IDs routed to that fold) and the quantile over all scores
        (for unseen IDs).
    """
    per_fold = np.array(
        [
            conformal_quantile(scores[calibration_rows(fold_indices, i, forward=forward)], alpha)
            for i in range(n_folds)
        ]
    )
    return per_fold, conformal_quantile(scores, alpha)


def interval_coverage(y: np.ndarray, intervals: np.ndarray) -> float:
    """Share of targets inside their interval, among the rows that have one."""
    lower, upper = intervals.T
    scored = ~np.isnan(lower)
    return float(np.mean(((y >= lower) & (y <= upper))[scored]))


def default_normalize_estimator(n_samples: int, random_state: Any) -> Any:
    """Model of the residual magnitude when ``normalize_estimator`` is None."""
    from sklearn.ensemble import ExtraTreesRegressor

    # Scale depth with dataset size: log2(n) clamped to [4, 12]
    depth = min(max(int(np.log2(max(n_samples, 16))), 4), 12)
    return ExtraTreesRegressor(n_estimators=50, max_depth=depth, random_state=random_state)


def _shifted_order_stat(shifts: np.ndarray, lists: list[np.ndarray], k: int) -> np.ndarray:
    """0-based ``k``-th smallest of ``{shifts[i, j] + r : r in lists[j]}`` for every row ``i``.

    Bisects the value with sorted-list rank counts (O(K log n) per step and
    row instead of O(n)), then selects exactly among the elements next to
    the converged cut, so the returned value is one of the sums.
    """
    keep = [j for j, r in enumerate(lists) if len(r)]
    lists = [lists[j] for j in keep]
    shifts = shifts[:, keep]
    lo = (shifts + np.array([r[0] for r in lists])).min(axis=1)
    hi = (shifts + np.array([r[-1] for r in lists])).max(axis=1)
    active = np.arange(len(shifts))
    lo_c, hi_c = lo.copy(), hi.copy()

    def counts(v: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.searchsorted(r, v - s[:, j], side="right") for j, r in enumerate(lists)]
        )

    # Invariant: rank(lo) <= k < rank(hi)
    c_lo = np.zeros(shifts.shape, dtype=np.int64)
    c_hi = np.broadcast_to(np.array([len(r) for r in lists]), shifts.shape).copy()
    width = 16
    for _ in range(80):
        busy = (c_hi[active] - c_lo[active]).sum(axis=1) > width
        active = active[busy]
        if not len(active):
            break
        mid = 0.5 * (lo_c[active] + hi_c[active])
        stuck = (mid <= lo_c[active]) | (mid >= hi_c[active])
        active, mid = active[~stuck], mid[~stuck]
        if not len(active):
            break
        c = counts(mid, shifts[active])
        above = c.sum(axis=1) > k
        up, dn = active[above], active[~above]
        hi_c[up], c_hi[up] = mid[above], c[above]
        lo_c[dn], c_lo[dn] = mid[~above], c[~above]
    # Many equal sums at the cut (e.g. residuals of 0): the interval never gets
    # small enough to hold few of them. They are all equal to its first one
    tied = (c_hi - c_lo).sum(axis=1) > width
    first = np.column_stack(
        [shifts[:, j] + np.append(r, np.inf)[c_lo[:, j]] for j, r in enumerate(lists)]
    ).min(axis=1)
    # Exact selection in a window around the cut of every list
    pad = 2
    span = width + 2 * pad
    start = np.maximum(c_lo - pad, 0)
    cand = np.empty((len(shifts), len(lists) * span))
    for j, r in enumerate(lists):
        at = start[:, j, None] + np.arange(span)
        vals = np.append(r, np.inf)[np.minimum(at, len(r))]
        cand[:, j * span : (j + 1) * span] = shifts[:, j, None] + vals
    cand.sort(axis=1)
    at = np.where(tied, 0, k - start.sum(axis=1))
    return np.where(tied, first, cand[np.arange(len(shifts)), at])


class OOSConformalRegressor(WrapperTagsMixin, RegressorMixin, MetaEstimatorMixin, BaseEstimator):
    """Cross-conformal prediction intervals for regression.

    Wraps an ``OOSRegressor`` and computes prediction intervals using the
    OOS residuals as nonconformity scores, without an assumption about the
    distribution of the errors.

    The coverage of the default method is close to ``1 - alpha`` but not
    guaranteed. New rows are predicted by the general model, while the
    residuals come from the fold models. This is accurate for models that
    change little when a fold is added to their training rows. It fails
    when the number of rows is close to the number of features of an
    unregularized model: 100 rows and 100 features give a linear regression
    a coverage of 0.66 at ``alpha=0.1``. ``interval_method="cv_plus"``
    covers at least ``1 - 2 * alpha`` of new rows for any model (up to a
    term that shrinks with the number of rows; Barber et al., 2021). Both
    need new rows from the same population as the training rows.

    Args:
        estimator: A scikit-learn-compatible regressor.
        id_col: Column name or index for unique identifiers.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for fold splitting.
        verbose: Verbosity level.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        scoring: Metrics to compute on OOS folds.
        alpha: Miscoverage rate. Default 0.1 gives 90% prediction intervals.
        conformal_cv: Calibration strategy for residual quantiles:
            - ``"cross"`` (default) — quantile for fold i trained on
              residuals from all folds except i (fully OOS).
            - An integer ``C >= 2`` — sub-fold quantiles within each fold,
              analogous to ``calibration_cv`` in ``OOSCalibratedClassifier``.

    Attributes:
        oos_regressor_: The fitted inner OOSRegressor.
        quantiles_: Per-fold residual quantiles (for cross mode) or
            per-fold sub-fold quantile data (for cv mode).
        general_quantile_: Quantile for unseen IDs.
        n_features_in_: Number of features.
        feature_names_in_: Feature names (only for string column names).

    Examples:
        >>> from outofsample import OOSConformalRegressor
        >>> from sklearn.ensemble import GradientBoostingRegressor
        >>> model = OOSConformalRegressor(
        ...     GradientBoostingRegressor(n_estimators=100),
        ...     id_col="id", cv=5, alpha=0.1,
        ... )
        >>> model.fit(X, y)
        >>> intervals = model.predict_interval(X)  # (n, 2): [lower, upper]
        >>> point = model.predict(X)
    """

    _supports_time_folds = True

    def __init__(
        self,
        estimator: Any = None,
        *,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        verbose: int = 0,
        scoring: str | list[str] | dict[str, Any] | None = None,
        alpha: float = 0.1,
        conformal_cv: str | int = "cross",
        hybrid_cv_weight: float = 2.0,
        normalize: bool = False,
        normalize_estimator: Any = None,
        symmetric: bool = True,
        group_col: str | None = None,
        interval_method: str = "quantile",
        mondrian: str | None = None,
        mondrian_bins: int = 10,
        strict: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        """Initialize the conformal regressor.

        Args:
            estimator: Any sklearn-compatible regressor.
            id_col: Column name, index, or None for row indices.
            cv: Number of OOS folds or sklearn CV splitter.
            random_state: Seed for splitting.
            verbose: 0 = silent, 1 = progress bar.
            scoring: Metrics for OOS folds.
            alpha: Miscoverage rate (0.1 = 90% intervals).
            conformal_cv: ``"cross"``, ``"hybrid"``, or int >= 2 for
                sub-fold quantiles. ``"hybrid"`` pools cross-model
                residuals with model-specific CV residuals, weighting
                CV residuals by ``hybrid_cv_weight``.
            hybrid_cv_weight: Weight given to each CV residual relative
                to each cross residual when ``conformal_cv="hybrid"``.
                Default 2.0 (CV residuals count double). Ignored for
                other modes.
            normalize: If True, train a secondary model to predict residual
                magnitude from features, then normalize nonconformity scores
                by predicted difficulty. Produces adaptive-width intervals
                (wider in noisy regions, tighter in clean regions) with
                the same average coverage.
            normalize_estimator: Estimator for the residual predictor when
                ``normalize=True``. Any sklearn regressor. Defaults to
                ``ExtraTreesRegressor(n_estimators=50)`` with max_depth
                scaled by log2(n_samples), clamped to [4, 12].
            symmetric: If True (default), intervals are symmetric around the
                point prediction. If False and ``normalize=True``, trains
                separate upper/lower residual predictors for asymmetric
                intervals that adapt independently above and below the
                prediction. Useful for skewed error distributions.
            interval_method: ``"quantile"`` (default) — fold-routed point
                prediction ± a conformal residual quantile. ``"cv_plus"`` —
                the CV+ construction of Barber et al. (2019): interval
                endpoints are order statistics of ``{yhat_k(i)(x) ± R_i}``
                over all training residuals, using every fold model. For
                new rows CV+ covers with probability >= 1-2*alpha for any
                model and sample size (typically ~1-alpha). Training rows
                get cross-conformal intervals from the model that held them
                out. ``normalize`` has no effect. True jackknife+ is CV+ with ``cv="loo"``
                (guarded above n=2000 — pass ``cv=n`` to override).
            mondrian: Bin-conditional (Mondrian) conformal. ``None``
                (default) disables. ``"difficulty"`` bins samples by
                predicted residual magnitude (the residual predictor is
                fitted for binning even when ``normalize=False``). A column
                name bins by that feature — categorical/string columns bin
                by category (and are dropped from the features passed to
                the estimator); numeric columns get ``mondrian_bins``
                quantile bins (and stay in the feature matrix). Coverage
                then holds *within each bin*, not just on average.
                Requires ``conformal_cv="cross"`` and
                ``interval_method="quantile"``.
            mondrian_bins: Number of quantile bins for numeric/difficulty
                Mondrian binning. Ignored for categorical columns.
            strict: If True (default), conditions that would silently produce
                in-sample predictions or drop requested metrics raise a
                ``ValueError``: a CV splitter that never holds some rows out
                or splits duplicate IDs or groups across folds, prediction IDs whose
                type differs from the training IDs, and unknown
                metric names. If False, these conditions only emit a
                ``UserWarning``.
        """
        self.estimator = estimator
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.scoring = scoring
        self.alpha = alpha
        self.conformal_cv = conformal_cv
        self.hybrid_cv_weight = hybrid_cv_weight
        self.normalize = normalize
        self.normalize_estimator = normalize_estimator
        self.symmetric = symmetric
        self.group_col = group_col
        self.interval_method = interval_method
        self.mondrian = mondrian
        self.mondrian_bins = mondrian_bins
        self.strict = strict
        self.n_jobs = n_jobs

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "oos_regressor_") and self.oos_regressor_.__sklearn_is_fitted__()

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        migrate_fitted_state(self)

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Overall and per-fold metrics from the inner OOS regressor."""
        check_is_fitted(self)
        return self.oos_regressor_.cv_results_

    @property
    def id_to_fold_(self) -> dict[Any, int]:
        """ID-to-fold mapping from the inner OOS regressor."""
        check_is_fitted(self)
        return self.oos_regressor_.id_to_fold_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        Delegates to the inner OOS regressor (see ``OOSClassifier.last_routing_``).
        """
        check_is_fitted(self)
        return self.oos_regressor_.last_routing_

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSConformalRegressor:
        """Fit the OOS regressor and compute conformal quantiles.

        Args:
            X: Training data, optionally containing the ID column.
            y: Target values.
            ids: Explicit ID array when X does not contain an ID column.
            sample_weight: Sample weights, passed to the underlying ``fit``.
            **fit_params: Passed to the underlying estimator's ``fit``.

        Returns:
            self
        """
        fit_params = merge_sample_weight(fit_params, sample_weight)
        conf_cv = self.conformal_cv
        is_int = isinstance(conf_cv, int) and not isinstance(conf_cv, bool)
        if not (is_int or conf_cv in ("cross", "hybrid")):
            raise ValueError(
                f"conformal_cv must be 'cross', 'hybrid', or an int >= 2, got {conf_cv!r}"
            )
        if is_int and int(conf_cv) < 2:
            raise ValueError(f"conformal_cv int must be >= 2, got {conf_cv}")
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.interval_method not in ("quantile", "cv_plus"):
            raise ValueError(
                f"interval_method must be 'quantile' or 'cv_plus', got {self.interval_method!r}"
            )
        if self.mondrian is not None:
            if self.conformal_cv != "cross":
                raise ValueError("mondrian requires conformal_cv='cross'")
            if self.interval_method == "cv_plus":
                raise ValueError("mondrian cannot be combined with interval_method='cv_plus'")
        if self._forward():
            refused = {
                "conformal_cv other than 'cross'": self.conformal_cv != "cross",
                "interval_method='cv_plus'": self.interval_method == "cv_plus",
                "normalize=True": self.normalize,
                "mondrian='difficulty'": self.mondrian == "difficulty",
            }
            if any(refused.values()):
                names = ", ".join(name for name, used in refused.items() if used)
                raise ValueError(f"cv=TimeFolds(...) does not support {names}")
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        reset_fitted_state(self)
        cv_param = self.cv
        if isinstance(cv_param, str) and cv_param == "loo":
            n_rows = len(X)
            if n_rows > 2000:
                raise ValueError(
                    f"cv='loo' with n={n_rows} would fit {n_rows} models. "
                    "Pass cv=<n> explicitly to override the guard."
                )
            if n_rows > 500:
                warnings.warn(
                    f"cv='loo' fits {n_rows} models — this may be slow.",
                    UserWarning,
                    stacklevel=2,
                )
            cv_param = n_rows
        if self.interval_method == "cv_plus" and self.conformal_cv != "cross":
            warnings.warn(
                "conformal_cv is ignored when interval_method='cv_plus'",
                UserWarning,
                stacklevel=2,
            )

        # Non-numeric Mondrian columns are used for binning only and are
        # dropped from the features passed to the estimator
        X_inner = self._strip_mondrian_col(X)

        # 1. Fit inner OOS regressor
        self.oos_regressor_ = OOSRegressor(
            estimator=self.estimator,
            id_col=self.id_col,
            cv=cv_param,
            random_state=self.random_state,
            verbose=self.verbose,
            scoring=self.scoring,
            group_col=self.group_col,
            strict=self.strict,
            n_jobs=self.n_jobs,
        )
        self.oos_regressor_.fit(X_inner, y_arr, ids=ids, **fit_params)

        if self._forward():
            # The first fold has no earlier residuals
            self.oos_regressor_._time_plan_["first_scored"] = 1

        # Copy sklearn attributes
        self.n_features_in_ = self.oos_regressor_.n_features_in_
        if hasattr(self.oos_regressor_, "feature_names_in_"):
            self.feature_names_in_ = self.oos_regressor_.feature_names_in_

        # 2. Get OOS predictions and compute residuals
        oos_data = self.oos_regressor_._oos_by_fold()
        all_oos_indices = np.concatenate(self.oos_regressor_.oos_index_)
        y_true_oos = y_arr[all_oos_indices]
        y_pred_oos = oos_data["predictions"]
        fold_indices = oos_data["fold_indices"]
        signed_residuals = y_true_oos - y_pred_oos
        abs_residuals = np.abs(signed_residuals)
        # Raw (un-normalized) residuals, kept for the CV+ construction
        self.raw_abs_residuals_ = abs_residuals.copy()

        n_folds = len(self.oos_regressor_.models_)

        # 2b. Optionally normalize residuals by predicted difficulty
        self._asymmetric_ = self.normalize and not self.symmetric
        if self.normalize:
            if self._asymmetric_:
                # Train separate upper (positive residual) and lower (negative) predictors
                upper_residuals = np.maximum(signed_residuals, 0)
                lower_residuals = np.maximum(-signed_residuals, 0)
                self._fit_residual_predictor(
                    X_inner,
                    upper_residuals,
                    all_oos_indices,
                    ids,
                    attr_name="residual_predictor_upper_",
                )
                self._fit_residual_predictor(
                    X_inner,
                    lower_residuals,
                    all_oos_indices,
                    ids,
                    attr_name="residual_predictor_lower_",
                )
                # Normalize upper and lower separately
                sigma_upper = np.maximum(
                    self.residual_predictor_upper_.predict(X_inner, ids=ids)[all_oos_indices], 1e-6
                )
                sigma_lower = np.maximum(
                    self.residual_predictor_lower_.predict(X_inner, ids=ids)[all_oos_indices], 1e-6
                )
                # Normalize: positive residuals by upper sigma, negative by lower sigma
                norm_upper = upper_residuals / sigma_upper
                norm_lower = lower_residuals / sigma_lower
                # Use max of both as the symmetric-ish nonconformity score for quantile computation
                abs_residuals = np.maximum(norm_upper, norm_lower)
            else:
                self._fit_residual_predictor(X_inner, abs_residuals, all_oos_indices, ids)
                sigma = self.residual_predictor_.predict(X_inner, ids=ids)
                sigma_oos = np.maximum(sigma[all_oos_indices], 1e-6)
                abs_residuals = abs_residuals / sigma_oos

        # Store nonconformity scores so intervals at any alpha can be
        # recomputed at predict time without refitting
        self.conformal_scores_ = abs_residuals
        self._score_fold_indices_ = fold_indices

        # 3. Compute quantiles based on strategy
        if self.conformal_cv == "cross":
            self._fit_cross_quantiles(abs_residuals, fold_indices, n_folds)
        elif self.conformal_cv == "hybrid":
            self._fit_hybrid_quantiles(abs_residuals, fold_indices, n_folds)
        elif isinstance(self.conformal_cv, int):
            rows = predict_rows(self.oos_regressor_, X, ids, check=False)
            oos_groups = None if rows.groups is None else rows.groups[all_oos_indices]
            self._fit_cv_quantiles(
                abs_residuals, fold_indices, n_folds, rows.ids[all_oos_indices], oos_groups
            )
        else:
            raise ValueError(f"Invalid conformal_cv: {self.conformal_cv!r}")

        # 4. General quantile from all residuals (for unseen IDs)
        self.general_quantile_ = self._conformal_quantile(abs_residuals)

        self._warn_if_unbounded()

        # 5. Mondrian: per-(fold, bin) quantile tables
        if self.mondrian is not None:
            if self.mondrian == "difficulty" and not hasattr(self, "residual_predictor_"):
                # Fit the residual predictor solely for binning
                self._fit_residual_predictor(X_inner, self.raw_abs_residuals_, all_oos_indices, ids)
            bin_var = self._mondrian_variable(X, ids)
            self._fit_mondrian_bins(bin_var[all_oos_indices], abs_residuals, fold_indices, n_folds)

        return self

    def _forward(self) -> bool:
        """True if calibration sets may only hold earlier rows."""
        return isinstance(self.cv, TimeFolds)

    def _warn_if_unbounded(self) -> None:
        """Warn when some calibration set is too small for a finite margin."""
        values = [self.general_quantile_]
        if self._conformal_mode_ in ("cross", "hybrid"):
            values.extend(self.quantiles_[int(self._forward()) :])
        else:
            values.extend(q for fold in self._fold_quantile_data_ for q, _pos in fold)
        if not np.all(np.isfinite(values)):
            warnings.warn(
                f"Some conformal calibration sets have fewer than 1/alpha - 1 = "
                f"{1 / self.alpha - 1:.0f} residuals; the affected intervals are "
                "infinite (so few residuals cannot show how large the margin must be). "
                "Use a larger alpha, fewer sub-folds or more data.",
                UserWarning,
                stacklevel=3,
            )

    def _fit_hybrid_quantiles(
        self, abs_residuals: np.ndarray, fold_indices: np.ndarray, n_folds: int
    ) -> None:
        """Hybrid: pool cross residuals + CV residuals with configurable weighting.

        For fold i, computes a single quantile from:
        - Cross residuals: absolute residuals from folds != i (weight 1.0 each)
        - CV residuals: absolute residuals from fold i's own sub-fold holdout
          (weight ``hybrid_cv_weight`` each)

        The weighted pool is built by repeating CV residuals proportionally,
        then computing the quantile from the combined pool.

        Args:
            abs_residuals: Absolute OOS residuals.
            fold_indices: Fold assignment per residual.
            n_folds: Number of folds.
        """
        w = self.hybrid_cv_weight
        rng = np.random.RandomState(self.random_state)
        # Use 2 sub-folds for the CV component
        cv_cal = 2

        self.quantiles_ = []
        # CV-train positions per fold/sub-fold, kept for any-alpha recomputation
        self._hybrid_train_pos_: list[list[np.ndarray]] = []

        for fold_i in range(n_folds):
            fold_mask = fold_indices == fold_i
            fold_positions = np.where(fold_mask)[0]
            cross_mask = fold_indices != fold_i
            cross_residuals = abs_residuals[cross_mask]

            n_fold = len(fold_positions)
            if n_fold < cv_cal:
                # Not enough for sub-folding; use cross residuals only
                q = self._conformal_quantile(cross_residuals)
                self.quantiles_.append(q)
                self._hybrid_train_pos_.append([])
                continue

            # Split fold i into sub-folds for CV residuals
            sub_splitter = KFold(n_splits=cv_cal, shuffle=True, random_state=rng)
            fold_quantiles_per_subfold: list[float] = []
            fold_train_pos: list[np.ndarray] = []

            for sub_train_idx, _sub_test_idx in sub_splitter.split(fold_positions):
                cv_train_pos = fold_positions[sub_train_idx]
                cv_residuals = abs_residuals[cv_train_pos]
                fold_train_pos.append(cv_train_pos)

                # Build weighted pool: repeat CV residuals to achieve weighting
                # If w=2.0 and we have 100 cross + 50 cv, effective pool is
                # 100 cross + 100 cv (each cv residual counted twice)
                n_cv_repeats = max(1, round(w))
                cv_repeated = np.repeat(cv_residuals, n_cv_repeats)
                pooled = np.concatenate([cross_residuals, cv_repeated])

                q = self._conformal_quantile(pooled)
                fold_quantiles_per_subfold.append(q)

            # Average quantiles across sub-folds for this fold
            self.quantiles_.append(float(np.mean(fold_quantiles_per_subfold)))
            self._hybrid_train_pos_.append(fold_train_pos)

        self._conformal_mode_ = "hybrid"

    def _fit_cross_quantiles(
        self, abs_residuals: np.ndarray, fold_indices: np.ndarray, n_folds: int
    ) -> None:
        """Cross-conformal: quantile i from residuals of all folds except i.

        Args:
            abs_residuals: Absolute OOS residuals.
            fold_indices: Fold assignment per residual.
            n_folds: Number of folds.
        """
        self.quantiles_ = []
        for fold_i in range(n_folds):
            mask = calibration_rows(fold_indices, fold_i, forward=self._forward())
            q = self._conformal_quantile(abs_residuals[mask])
            self.quantiles_.append(q)
        self._conformal_mode_ = "cross"

    def _fit_cv_quantiles(
        self,
        abs_residuals: np.ndarray,
        fold_indices: np.ndarray,
        n_folds: int,
        oos_ids: np.ndarray,
        oos_groups: np.ndarray | None,
    ) -> None:
        """CV sub-fold quantiles within each fold.

        Args:
            abs_residuals: Absolute OOS residuals.
            fold_indices: Fold assignment per residual.
            n_folds: Number of folds.
            oos_ids: ID of each residual.
            oos_groups: Group of each residual, or None.
        """
        cv_cal = self.conformal_cv
        assert isinstance(cv_cal, int)  # guaranteed by the fit() dispatch
        rng = np.random.RandomState(self.random_state)
        oos_units = unit_codes(oos_ids, oos_groups)

        self._fold_quantile_data_: list[list[tuple[float, np.ndarray]]] = []
        codes = fold_indices * cv_cal  # fold * cv_cal + sub_fold
        # Quantile-source positions per fold/sub-fold, kept for any-alpha
        # recomputation at predict time
        self._subfold_train_pos_: list[list[np.ndarray]] = []

        for fold_i in range(n_folds):
            fold_mask = fold_indices == fold_i
            fold_positions = np.where(fold_mask)[0]

            # Rows that share an ID or a group stay in one sub-fold
            sub_splits = subfold_splits(oos_units[fold_positions], cv_cal, rng)
            if sub_splits is None:
                # Too few samples for sub-folding — fall back to cross-conformal
                # (quantile from OTHER folds' residuals to stay OOS)
                cross_mask = fold_indices != fold_i
                q = self._conformal_quantile(abs_residuals[cross_mask])
                self._fold_quantile_data_.append([(q, fold_positions)])
                self._subfold_train_pos_.append([np.flatnonzero(cross_mask)])
                continue

            sub_data: list[tuple[float, np.ndarray]] = []
            fold_train_pos: list[np.ndarray] = []

            for sub_j, (sub_train_idx, sub_test_idx) in enumerate(sub_splits):
                train_pos = fold_positions[sub_train_idx]
                test_pos = fold_positions[sub_test_idx]
                q = self._conformal_quantile(abs_residuals[train_pos])
                sub_data.append((q, test_pos))
                fold_train_pos.append(train_pos)
                codes[test_pos] += sub_j

            self._fold_quantile_data_.append(sub_data)
            self._subfold_train_pos_.append(fold_train_pos)

        record_subfolds(self, oos_ids, oos_groups, codes, cv_cal)
        self._conformal_mode_ = "cv_calibrate"

    def _fit_residual_predictor(
        self,
        X: Any,
        abs_residuals: np.ndarray,
        all_oos_indices: np.ndarray,
        ids: Any | None,
        attr_name: str = "residual_predictor_",
    ) -> None:
        """Train an OOS model to predict residual magnitude from features.

        The residual predictor is itself an OOSRegressor to avoid leakage —
        each fold's difficulty estimate comes from a model that never saw
        that fold's residuals.

        Args:
            X: Original training features (with ID column).
            abs_residuals: Residual magnitudes (or signed components) in fold order.
            all_oos_indices: Original row indices for each OOS residual.
            ids: Explicit ID array (if used).
            attr_name: Name of the attribute to store the fitted predictor on self.
        """
        # Build target: absolute residuals mapped back to original row order
        n_samples = len(X)
        residual_target = np.zeros(n_samples)
        residual_target[all_oos_indices] = abs_residuals

        # Resolve the residual predictor estimator
        if self.normalize_estimator is not None:
            norm_est = self.normalize_estimator
        else:
            norm_est = default_normalize_estimator(n_samples, self.random_state)

        # Train OOS residual predictor using the same fold structure: the
        # resolved cv of the point model (cv="loo" is expanded to n there)
        # and the same group column, so groups never straddle folds and the
        # group column is not used as a feature
        predictor = OOSRegressor(
            estimator=norm_est,
            id_col=self.id_col,
            cv=self.oos_regressor_.cv,
            random_state=self.random_state,
            group_col=self.group_col,
            strict=self.strict,
            n_jobs=self.n_jobs,
        )
        predictor.fit(X, residual_target, ids=ids)
        setattr(self, attr_name, predictor)

    def _conformal_quantile(self, residuals: np.ndarray, alpha: float | None = None) -> float:
        """Compute the conformal quantile with finite-sample correction.

        Returns the exact conformal order statistic: the k-th smallest
        residual with ``k = ceil((n+1)(1-alpha))``. When ``k > n`` (fewer than
        ``1/alpha - 1`` residuals) no finite quantile is large enough
        and the margin is infinite.

        Args:
            residuals: Absolute residuals.
            alpha: Miscoverage rate. Defaults to the fitted ``self.alpha``.

        Returns:
            The k-th smallest residual, or ``inf`` when ``k > n``.
        """
        return conformal_quantile(residuals, self.alpha if alpha is None else alpha)

    # ------------------------------------------------------------------
    # Mondrian binning
    # ------------------------------------------------------------------

    def _strip_mondrian_col(self, X: Any) -> Any:
        """Drop a non-numeric Mondrian column from the estimator's features."""
        if (
            self.mondrian is not None
            and self.mondrian != "difficulty"
            # The steps of an OOSPipeline can encode the column
            and not getattr(self, "_mondrian_col_is_feature", False)
            and isinstance(X, pd.DataFrame)
            and self.mondrian in X.columns
            and not np.issubdtype(np.asarray(X[self.mondrian]).dtype, np.number)
        ):
            return X.drop(columns=[self.mondrian])
        return X

    def _mondrian_variable(self, X: Any, ids: Any | None) -> np.ndarray:
        """Binning variable per row of X (difficulty predictions or a column)."""
        if self.mondrian == "difficulty":
            return np.asarray(self.residual_predictor_.predict(X, ids=ids))
        X_features, _, _ = extract_ids_and_features(X, self.id_col, ids=ids)
        if self.mondrian not in X_features.columns:
            raise ValueError(f"mondrian column '{self.mondrian}' not found in X")
        return X_features[self.mondrian].to_numpy()

    def _assign_bins(self, values: np.ndarray) -> np.ndarray:
        """Map binning-variable values to bin indices (-1 = unknown category)."""
        if self.mondrian_categories_ is not None:
            values = np.asarray(values).astype(str)
            idx = np.searchsorted(self.mondrian_categories_, values)
            idx = np.clip(idx, 0, len(self.mondrian_categories_) - 1)
            known = self.mondrian_categories_[idx] == values
            return np.where(known, idx, -1)
        assert self.mondrian_bin_edges_ is not None  # numeric binning
        values = np.asarray(values, dtype=float)
        idx = assign_bins(values, self.mondrian_bin_edges_[1:-1])
        # Missing values have a bin only if there were some in training
        missing_bin = getattr(self, "_mondrian_missing_bin_", None)
        return np.where(np.isnan(values), -1 if missing_bin is None else missing_bin, idx)

    def _fit_mondrian_bins(
        self,
        bin_var: np.ndarray,
        scores: np.ndarray,
        fold_indices: np.ndarray,
        n_folds: int,
    ) -> None:
        """Learn bin edges/categories and per-(fold, bin) conformal quantiles.

        Args:
            bin_var: Binning-variable values in score (fold-concatenated) order.
            scores: Nonconformity scores in the same order.
            fold_indices: Fold assignment per score.
            n_folds: Number of folds.
        """
        is_categorical = bin_var.dtype.kind in ("O", "U", "S") or isinstance(
            bin_var.dtype, pd.CategoricalDtype
        )
        self.mondrian_categories_: np.ndarray | None = None
        self.mondrian_bin_edges_: np.ndarray | None = None
        self._mondrian_missing_bin_: int | None = None
        if is_categorical:
            self.mondrian_categories_ = np.unique(np.asarray(bin_var).astype(str))
            n_bins = len(self.mondrian_categories_)
        else:
            values = np.asarray(bin_var, dtype=float)
            missing = np.isnan(values)
            present = values[~missing]
            if len(present) == 0:
                raise ValueError(f"mondrian column {self.mondrian!r} has only missing values")
            cuts = occupied_cuts(present, self.mondrian_bins)
            self.mondrian_bin_edges_ = np.r_[present.min(), cuts, present.max()]
            n_bins = len(cuts) + 1
            if missing.any():
                self._mondrian_missing_bin_ = n_bins
                n_bins += 1
        self._row_bins_ = self._assign_bins(bin_var)
        self.mondrian_quantiles_, self.mondrian_general_quantiles_ = self._mondrian_tables(
            scores, fold_indices, n_folds, n_bins, self.alpha
        )

    def _mondrian_tables(
        self,
        scores: np.ndarray,
        fold_indices: np.ndarray,
        n_folds: int,
        n_bins: int,
        alpha: float,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Quantile tables at a given alpha.

        Cells with fewer than ``_MIN_MONDRIAN_BIN`` scores fall back to the
        corresponding non-Mondrian quantile (one warning listing the bins).
        """
        starved: set[int] = set()
        general = np.empty(n_bins)
        for b in range(n_bins):
            in_bin = self._row_bins_ == b
            if in_bin.sum() < _MIN_MONDRIAN_BIN:
                general[b] = self._conformal_quantile(scores, alpha)
                starved.add(b)
            else:
                general[b] = self._conformal_quantile(scores[in_bin], alpha)
        per_fold = []
        for f in range(n_folds):
            row = np.empty(n_bins)
            not_fold = calibration_rows(fold_indices, f, forward=self._forward())
            for b in range(n_bins):
                cell = scores[not_fold & (self._row_bins_ == b)]
                if len(cell) < _MIN_MONDRIAN_BIN:
                    row[b] = self._conformal_quantile(scores[not_fold], alpha)
                    starved.add(b)
                else:
                    row[b] = self._conformal_quantile(cell, alpha)
            per_fold.append(row)
        if starved:
            warnings.warn(
                f"Mondrian bins {sorted(starved)} have fewer than "
                f"{_MIN_MONDRIAN_BIN} scores in at least one cell; those "
                "cells fall back to non-Mondrian quantiles.",
                UserWarning,
                stacklevel=3,
            )
        return per_fold, general

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict target values using fold-routed OOS predictions.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Point predictions of shape ``(n_samples,)``.
        """
        check_is_fitted(self)
        return self.oos_regressor_.predict(self._strip_mondrian_col(X), ids=ids)

    def predict_interval(
        self, X: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> np.ndarray:
        """Predict intervals [lower, upper] that aim at a coverage of ``1 - alpha``.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate for this call. If None, uses
                the fitted alpha. Any value in (0, 1) is supported without
                refitting — quantiles are recomputed from the stored
                nonconformity scores.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        check_is_fitted(self)
        if alpha is not None and not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        return self._interval_from_parts(self._interval_parts(X, ids), alpha)

    def _interval_parts(self, X: Any, ids: Any | None) -> dict[str, Any]:
        """Everything ``predict_interval`` needs that does not depend on alpha."""
        X_inner = self._strip_mondrian_col(X)
        parts: dict[str, Any] = {"point": self.oos_regressor_.predict(X_inner, ids=ids)}
        rows = predict_rows(self.oos_regressor_, X_inner, ids, check=False)
        parts["rows"] = rows
        parts["bins"] = None
        if self.interval_method == "cv_plus":
            # Only rows that no fold model was trained on
            parts["folds"] = route_rows(self.oos_regressor_, rows)
            new = np.flatnonzero(parts["folds"] == -1)
            if len(new):
                X_new = rows.features.iloc[new]
                parts["fold_preds"] = np.column_stack(
                    [m.predict(X_new) for m in self.oos_regressor_.models_]
                )
            return parts
        difficulty = None  # shared by the scale and the difficulty bins
        if (self.normalize and not self._asymmetric_) or self.mondrian == "difficulty":
            difficulty = np.asarray(self.residual_predictor_.predict(X_inner, ids=ids))
        if self.mondrian is not None:
            by_difficulty = self.mondrian == "difficulty"
            values = difficulty if by_difficulty else self._mondrian_variable(X, ids)
            parts["bins"] = self._assign_bins(np.asarray(values))
        if self.normalize:
            if self._asymmetric_:
                parts["scale"] = tuple(
                    np.maximum(predictor.predict(X_inner, ids=ids), 1e-6)
                    for predictor in (
                        self.residual_predictor_lower_,
                        self.residual_predictor_upper_,
                    )
                )
            else:
                assert difficulty is not None  # predicted above
                scale = np.maximum(difficulty, 1e-6)
                parts["scale"] = (scale, scale)
        return parts

    def _interval_from_parts(self, parts: dict[str, Any], alpha: float | None) -> np.ndarray:
        """Intervals at ``alpha`` (None: the fitted one) from ``_interval_parts``."""
        if self.interval_method == "cv_plus":
            return self._cv_plus_or_cross(parts, self.alpha if alpha is None else alpha)
        if alpha is None or alpha == self.alpha:
            margins = self._get_margins(parts["rows"], row_bins=parts["bins"])
        else:
            margins = self._margins_for_alpha(parts["rows"], alpha, row_bins=parts["bins"])
        # Margins are scaled by the predicted difficulty if normalized
        lower_scale, upper_scale = parts.get("scale", (1.0, 1.0))
        point = parts["point"]
        return np.column_stack([point - margins * lower_scale, point + margins * upper_scale])

    def _cv_plus_or_cross(self, parts: dict[str, Any], alpha: float) -> np.ndarray:
        """CV+ for new rows, cross-conformal intervals for training rows.

        CV+ needs all fold models, and all but one of them were trained on a
        given training row. That row gets the prediction of the one that was
        not, plus or minus a quantile of the other folds' residuals.
        """
        per_fold, _general = cross_conformal_quantiles(
            self.raw_abs_residuals_,
            self._score_fold_indices_,
            len(self.oos_regressor_.models_),
            alpha,
        )
        margins = with_general(per_fold, np.nan)[parts["folds"]]
        intervals = np.column_stack([parts["point"] - margins, parts["point"] + margins])
        if "fold_preds" in parts:
            intervals[parts["folds"] == -1] = self._cv_plus_interval(parts["fold_preds"], alpha)
        return intervals

    def _get_margins(self, rows: Rows, row_bins: np.ndarray | None = None) -> np.ndarray:
        """Get the interval half-width for each sample.

        When ``normalize=True``, these are the *normalized* quantiles
        (before scaling by difficulty). The caller multiplies by sigma.

        Args:
            rows: The prediction rows.
            row_bins: Mondrian bin per sample (-1 = unknown category), or
                None when Mondrian is not fitted.

        Returns:
            1-D array of margin values.
        """
        if row_bins is not None:
            return self._mondrian_margins(
                rows,
                row_bins,
                self.mondrian_quantiles_,
                self.mondrian_general_quantiles_,
                self.general_quantile_,
            )
        if self._conformal_mode_ in ("cross", "hybrid"):
            folds = route_rows(self.oos_regressor_, rows)
            # The last entry of the table is the general quantile (fold -1)
            margins = with_general(self.quantiles_, self.general_quantile_)[folds]
        elif self._conformal_mode_ == "cv_calibrate":
            margins = np.full(len(rows.ids), self.general_quantile_)
            folds, subs = route_subfolds(self, rows)
            for i in np.flatnonzero(folds >= 0):
                margins[i] = self._fold_quantile_data_[folds[i]][subs[i]][0]
        else:
            margins = np.full(len(rows.ids), self.general_quantile_)

        return margins

    def _mondrian_margins(
        self,
        rows: Rows,
        row_bins: np.ndarray,
        quantile_table: list[np.ndarray],
        general_table: np.ndarray,
        global_q: float,
    ) -> np.ndarray:
        """Route each sample to its (fold, bin) Mondrian quantile.

        Unknown categories (bin -1) use the global quantile; unseen IDs use
        the per-bin general quantile.
        """
        # Last row: general table (unseen IDs); last column: global quantile
        table = with_general(quantile_table, general_table)
        table = np.column_stack([table, np.full(len(table), global_q)])
        return table[route_rows(self.oos_regressor_, rows), row_bins]

    def _margins_for_alpha(
        self, rows: Rows, alpha: float, row_bins: np.ndarray | None = None
    ) -> np.ndarray:
        """Recompute per-sample margins for an arbitrary alpha.

        Uses the nonconformity scores stored at fit time and the exact same
        fold/sub-fold (and Mondrian bin) routing as the fitted alpha, so any
        miscoverage rate is available at predict time without refitting.

        Args:
            rows: The prediction rows.
            alpha: Miscoverage rate in (0, 1).
            row_bins: Mondrian bin per sample, or None when Mondrian is not
                fitted.

        Returns:
            1-D array of margin values.
        """
        scores = self.conformal_scores_
        fold_indices = self._score_fold_indices_
        n_folds = len(self.oos_regressor_.models_)
        general_q = self._conformal_quantile(scores, alpha)

        if row_bins is not None:
            n_bins = len(self.mondrian_general_quantiles_)
            with warnings.catch_warnings():
                # The starved-cell warning already fired at fit time
                warnings.simplefilter("ignore", UserWarning)
                table, general_table = self._mondrian_tables(
                    scores, fold_indices, n_folds, n_bins, alpha
                )
            return self._mondrian_margins(rows, row_bins, table, general_table, general_q)

        if self._conformal_mode_ == "cross":
            quantiles = [
                self._conformal_quantile(
                    scores[calibration_rows(fold_indices, i, forward=self._forward())], alpha
                )
                for i in range(n_folds)
            ]
        elif self._conformal_mode_ == "hybrid":
            n_cv_repeats = max(1, round(self.hybrid_cv_weight))
            quantiles = []
            for fold_i in range(n_folds):
                cross_scores = scores[fold_indices != fold_i]
                train_pos_list = self._hybrid_train_pos_[fold_i]
                if not train_pos_list:
                    # This fold fell back to cross-only at fit time
                    quantiles.append(self._conformal_quantile(cross_scores, alpha))
                    continue
                sub_qs = [
                    self._conformal_quantile(
                        np.concatenate([cross_scores, np.repeat(scores[train_pos], n_cv_repeats)]),
                        alpha,
                    )
                    for train_pos in train_pos_list
                ]
                quantiles.append(float(np.mean(sub_qs)))
        else:
            # cv_calibrate mode: quantile per (fold, sub-fold)
            margins = np.full(len(rows.ids), general_q)
            quantile_cache: dict[tuple[int, int], float] = {}
            folds, subs = route_subfolds(self, rows)
            for i in np.flatnonzero(folds >= 0):
                key = (int(folds[i]), int(subs[i]))
                if key not in quantile_cache:
                    train_pos = self._subfold_train_pos_[key[0]][key[1]]
                    quantile_cache[key] = self._conformal_quantile(scores[train_pos], alpha)
                margins[i] = quantile_cache[key]
            return margins

        folds = route_rows(self.oos_regressor_, rows)
        return with_general(quantiles, general_q)[folds]

    def _cv_plus_interval(self, fold_preds: np.ndarray, alpha: float) -> np.ndarray:
        """CV+ intervals (Barber et al. 2019).

        Endpoints are order statistics of ``{yhat_k(i)(x) - R_i}`` and
        ``{yhat_k(i)(x) + R_i}`` over all training residuals, where k(i) is
        the fold that held row i out and R_i its raw absolute OOS residual.
        Only for new rows: the fold models have seen the training rows.

        Args:
            fold_preds: Predictions of every fold model, shape ``(m, n_folds)``.
            alpha: Miscoverage rate in (0, 1).

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        scores = self.raw_abs_residuals_
        k_i = self._score_fold_indices_
        n = len(scores)
        # 1-based order statistics; out of range means too few residuals
        # for this alpha, and the guarantee requires an unbounded endpoint
        lo_k, hi_k = conformal_ranks(n, alpha)
        lo_idx = min(max(lo_k - 1, 0), n - 1)
        hi_idx = min(max(hi_k - 1, 0), n - 1)

        n_folds = fold_preds.shape[1]
        if n_folds <= _MAX_CV_PLUS_LISTS and n > 200:
            sorted_scores = [np.sort(scores[k_i == k]) for k in range(n_folds)]
            # k-th smallest of yhat - R is minus the k-th largest of R - yhat
            lower = -_shifted_order_stat(-fold_preds, sorted_scores, n - 1 - lo_idx)
            upper = _shifted_order_stat(fold_preds, sorted_scores, hi_idx)
            if lo_k < 1:
                lower[:] = -np.inf
            if hi_k > n:
                upper[:] = np.inf
            return np.column_stack([lower, upper])

        m = fold_preds.shape[0]
        # Chunk rows so the (rows x n) work matrices stay bounded in memory
        # (~80 MB each)
        chunk = max(1, int(1e7 // max(n, 1)))
        lower = np.empty(m)
        upper = np.empty(m)
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            yhat = fold_preds[start:stop][:, k_i]  # (chunk, n)
            # Only one order statistic per row is needed: an in-place
            # partition selects it exactly in O(n) instead of a full sort
            work = yhat - scores[None, :]
            work.partition(lo_idx, axis=1)
            lower[start:stop] = work[:, lo_idx]
            np.add(yhat, scores[None, :], out=work)
            work.partition(hi_idx, axis=1)
            upper[start:stop] = work[:, hi_idx]
        if lo_k < 1:
            lower[:] = -np.inf
        if hi_k > n:
            upper[:] = np.inf
        return np.column_stack([lower, upper])

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return R^2 score using point predictions.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            sample_weight: Sample weights.

        Returns:
            R^2 score.
        """
        from sklearn.metrics import r2_score

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return r2_score(y_scored, preds, sample_weight=weight)

    def coverage(
        self, X: Any, y: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> float:
        """Compute empirical coverage on given data.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            alpha: Override miscoverage rate. None uses the fitted alpha.

        Returns:
            Fraction of samples where y falls within the predicted interval.
        """
        check_is_fitted(self)
        intervals = self.predict_interval(X, ids=ids, alpha=alpha)
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        return interval_coverage(y_arr, intervals)

    def interval_width(
        self, X: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> np.ndarray:
        """Return the width of each prediction interval.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate. None uses the fitted alpha.

        Returns:
            1-D array of interval widths.
        """
        check_is_fitted(self)
        intervals = self.predict_interval(X, ids=ids, alpha=alpha)
        return intervals[:, 1] - intervals[:, 0]

    def coverage_curve(
        self, X: Any, y: Any, *, ids: Any | None = None, alphas: Any | None = None
    ) -> pd.DataFrame:
        """Empirical coverage and mean width across a grid of alphas.

        See :func:`outofsample._diagnostics.coverage_curve`.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            alphas: Iterable of miscoverage rates (default six-point grid).

        Returns:
            DataFrame with one row per alpha.
        """
        check_is_fitted(self)
        return _coverage_curve(self, X, y, ids=ids, alphas=alphas)

    def conditional_coverage(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        by: Any = None,
        bins: int = 10,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        """Coverage and mean width per bin of a conditioning variable.

        See :func:`outofsample._diagnostics.conditional_coverage`.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            by: ``None`` (Mondrian variable when fitted, else prediction),
                ``"prediction"``, ``"difficulty"``, a column of X (also one that is not a
                feature), or an array with one value per row.
            bins: Quantile bins for numeric conditioning variables.
            alpha: Override miscoverage rate. None uses the fitted alpha.

        Returns:
            DataFrame with one row per bin.
        """
        check_is_fitted(self)
        return _conditional_coverage(self, X, y, ids=ids, by=by, bins=bins, alpha=alpha)
