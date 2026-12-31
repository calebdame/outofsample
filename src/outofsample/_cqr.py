"""Conformalized quantile regression (CQR).

Provides ``OOSConformalQuantileRegressor``, which fits out-of-sample
lower and upper quantile models on shared folds and conformalizes their
band with cross-conformal scores (Romano, Patterson & Candes, 2019).
Intervals adapt to local noise through the quantile models, and the
conformal margin corrects their average coverage.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from ._estimators import OOSRegressor, _OOSBase
from ._intervals import cross_conformal_quantiles, interval_coverage
from ._rows import fit_rows, with_general
from ._sklearn import WrapperTagsMixin, merge_sample_weight
from ._splits import _FixedSplitter
from ._time import TimeFolds
from ._validation import reset_fitted_state, validate_target


def _quantile_params(estimator: Any, quantile: float, quantile_param: str | None) -> dict:
    """Parameters that turn ``estimator`` into a ``quantile`` regressor.

    Args:
        estimator: A regressor (or an sklearn ``Pipeline`` ending in one).
        quantile: Target quantile level in (0, 1).
        quantile_param: Explicit parameter name to set, or ``None``/``"auto"``
            to detect the estimator family.

    Returns:
        Keyword arguments for ``set_params``.

    Raises:
        ValueError: If the estimator family is not recognized.
    """
    if quantile_param not in (None, "auto"):
        return {quantile_param: quantile}

    prefix = ""
    inner = estimator
    steps = getattr(estimator, "steps", None)
    if isinstance(steps, list) and steps:
        # sklearn Pipeline: configure the final step
        prefix = f"{steps[-1][0]}__"
        inner = steps[-1][1]

    name = type(inner).__name__
    params: dict[str, Any]
    if name == "GradientBoostingRegressor":
        params = {"loss": "quantile", "alpha": quantile}
    elif name == "HistGradientBoostingRegressor":
        params = {"loss": "quantile", "quantile": quantile}
    elif name == "QuantileRegressor":
        params = {"quantile": quantile}
    elif name == "LGBMRegressor":
        params = {"objective": "quantile", "alpha": quantile}
    elif name == "XGBRegressor":
        params = {"objective": "reg:quantileerror", "quantile_alpha": quantile}
    elif name == "CatBoostRegressor":
        params = {"loss_function": f"Quantile:alpha={quantile}"}
    else:
        raise ValueError(
            f"Cannot configure {name} for quantile regression automatically. Pass "
            "quantile_param (the name of its quantile-level parameter, with the "
            "quantile loss already selected) or explicit lower_estimator and "
            "upper_estimator."
        )
    return {prefix + k: v for k, v in params.items()}


def _ordered(q_lo: np.ndarray, q_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The quantile predictions in order. Two separate models can cross."""
    return np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)


class OOSConformalQuantileRegressor(
    WrapperTagsMixin, RegressorMixin, MetaEstimatorMixin, BaseEstimator
):
    """Conformalized quantile regression with out-of-sample quantile models.

    Fits a lower (``alpha/2``) and an upper (``1 - alpha/2``) quantile
    regressor as out-of-sample wrappers on identical folds. The OOS
    nonconformity score of a training row is
    ``E = max(q_lo(x) - y, y - q_hi(x))`` and the interval for a new row is
    ``[q_lo(x) - Q, q_hi(x) + Q]``, where ``Q`` is the conformal quantile of
    the scores. Widths follow the quantile models (wider where the data is
    noisier). The coverage is close to ``1 - alpha`` under the same
    conditions as for ``OOSConformalRegressor``.

    Routing follows the package's out-of-sample rule: training IDs use the
    quantile models of the fold that held them out and a ``Q`` computed
    from the other folds' scores (cross-conformal); unseen IDs use the
    general quantile models and ``Q`` from all scores. As elsewhere, ``Q``
    is infinite when a calibration set has fewer than ``1/alpha - 1``
    scores.

    Args:
        estimator: A quantile-capable regressor, cloned for the lower and
            upper quantile. Recognized automatically:
            ``GradientBoostingRegressor``, ``HistGradientBoostingRegressor``,
            ``QuantileRegressor``, LightGBM ``LGBMRegressor``, XGBoost
            ``XGBRegressor`` and CatBoost ``CatBoostRegressor`` (also as the
            last step of an sklearn ``Pipeline``). Ignored when both
            ``lower_estimator`` and ``upper_estimator`` are given.
        id_col: Column name or index for unique identifiers.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for fold splitting.
        verbose: Verbosity level.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
            is one general model trained on all rows. ``"average"`` is the mean
            of the fold models; no general model is trained.
        scoring: Metrics computed on the OOS folds of the quantile models.
        alpha: Miscoverage rate. Default 0.1 gives 90% intervals; the
            quantile models target ``alpha/2`` and ``1 - alpha/2``.
        quantile_param: ``"auto"`` (default) detects how to set the quantile
            level from the estimator class. Otherwise the name of the
            parameter to set to the quantile level (the estimator must
            already use a quantile loss).
        lower_estimator: Explicit, already configured lower-quantile
            regressor (overrides ``estimator`` together with
            ``upper_estimator``).
        upper_estimator: Explicit, already configured upper-quantile
            regressor.
        symmetric: If True (default), one score ``max(q_lo - y, y - q_hi)``
            widens or shrinks both ends by the same ``Q``. If False, the two
            one-sided scores are conformalized separately at ``alpha/2``
            each (asymmetric CQR; slightly wider, but each tail is
            controlled on its own).
        group_col: Column for group-aware fold splitting.
        strict: Raise instead of warn when the out-of-sample guarantee would
            be silently broken (see ``OOSRegressor``).

    Attributes:
        lower_regressor_: Fitted OOS wrapper of the lower quantile model.
        upper_regressor_: Fitted OOS wrapper of the upper quantile model.
        conformal_scores_: OOS nonconformity scores (symmetric mode), or
            ``None``.
        quantiles_: Per-fold conformal margins (symmetric mode).
        general_quantile_: Margin for unseen IDs (symmetric mode).
        n_features_in_: Number of features.
        feature_names_in_: Feature names (DataFrame input only).

    Note:
        ``predict_interval`` accepts any ``alpha`` at predict time: the
        margin is recomputed from the stored scores, so the coverage
        is close to the target for that alpha. The quantile models themselves stay
        at the fitted levels, so intervals for an alpha far from the fitted
        one are valid but less efficient (refit for the best widths).

    Examples:
        >>> from outofsample import OOSConformalQuantileRegressor
        >>> from sklearn.ensemble import HistGradientBoostingRegressor
        >>> model = OOSConformalQuantileRegressor(
        ...     HistGradientBoostingRegressor(), id_col="id", cv=5, alpha=0.1
        ... )
        >>> model.fit(X, y)
        >>> intervals = model.predict_interval(X)  # (n, 2): [lower, upper]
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
        quantile_param: str | None = "auto",
        lower_estimator: Any = None,
        upper_estimator: Any = None,
        symmetric: bool = True,
        group_col: str | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str = "global",
    ) -> None:
        """Initialize the CQR wrapper. See the class docstring for arguments."""
        self.estimator = estimator
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.scoring = scoring
        self.alpha = alpha
        self.quantile_param = quantile_param
        self.lower_estimator = lower_estimator
        self.upper_estimator = upper_estimator
        self.symmetric = symmetric
        self.group_col = group_col
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def _wrapped_estimators(self) -> list[Any]:
        return [self.estimator, self.lower_estimator, self.upper_estimator]

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "upper_regressor_") and self.upper_regressor_.__sklearn_is_fitted__()

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Fold metrics of the lower and upper quantile models."""
        check_is_fitted(self)
        return {
            "lower": self.lower_regressor_.cv_results_,
            "upper": self.upper_regressor_.cv_results_,
        }

    @property
    def id_to_fold_(self) -> dict[Any, int]:
        """ID-to-fold mapping shared by both quantile models."""
        check_is_fitted(self)
        return self.lower_regressor_.id_to_fold_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        Both quantile models share folds and route identically, so this
        delegates to the lower one (see ``OOSClassifier.last_routing_``).
        """
        check_is_fitted(self)
        return self.lower_regressor_.last_routing_

    def _quantile_estimators(self) -> tuple[Any, Any]:
        """Resolve the (unfitted) lower and upper quantile estimators."""
        if self.lower_estimator is not None or self.upper_estimator is not None:
            if self.lower_estimator is None or self.upper_estimator is None:
                raise ValueError("lower_estimator and upper_estimator must be given together")
            return clone(self.lower_estimator), clone(self.upper_estimator)
        if self.estimator is None:
            raise ValueError("estimator is required unless lower/upper estimators are given")
        lo, hi = self.alpha / 2, 1 - self.alpha / 2
        lower = clone(self.estimator).set_params(
            **_quantile_params(self.estimator, lo, self.quantile_param)
        )
        upper = clone(self.estimator).set_params(
            **_quantile_params(self.estimator, hi, self.quantile_param)
        )
        return lower, upper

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
    ) -> OOSConformalQuantileRegressor:
        """Fit both quantile models on shared folds and compute the margins.

        Args:
            X: Training data, optionally containing the ID column.
            y: Target values.
            ids: Explicit ID array when X does not contain an ID column.
            sample_weight: Sample weights, passed to the underlying ``fit``.
            **fit_params: Passed to both quantile models' ``fit``.

        Returns:
            self
        """
        fit_params = merge_sample_weight(fit_params, sample_weight)
        if isinstance(self.alpha, bool) or not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        reset_fitted_state(self)
        lower_est, upper_est = self._quantile_estimators()

        # Resolve the folds once so both quantile models share them exactly
        rows = fit_rows(self, X, ids)
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        fold_cv: Any = self.cv  # TimeFolds gives both models the same folds
        if not self._forward():
            temp = _OOSBase(
                estimator=lower_est,
                cv=self.cv,
                random_state=self.random_state,
                group_col=self.group_col,
                strict=self.strict,
            )
            fold_cv = _FixedSplitter(temp._make_splits(rows, y_arr))

        common: dict[str, Any] = {
            "id_col": self.id_col,
            "cv": fold_cv,
            "random_state": self.random_state,
            "verbose": self.verbose,
            "scoring": self.scoring,
            "group_col": self.group_col,
            "strict": self.strict,
            "n_jobs": self.n_jobs,
            "new_rows": self.new_rows,
        }
        self.lower_regressor_ = OOSRegressor(estimator=lower_est, **common)
        self.lower_regressor_.fit(X, y_arr, ids=ids, **fit_params)
        self.upper_regressor_ = OOSRegressor(estimator=upper_est, **common)
        self.upper_regressor_.fit(X, y_arr, ids=ids, **fit_params)

        if self._forward():
            # The first fold has no earlier scores
            for model in (self.lower_regressor_, self.upper_regressor_):
                model._time_plan_["first_scored"] = 1

        self.n_features_in_ = self.lower_regressor_.n_features_in_
        if hasattr(self.lower_regressor_, "feature_names_in_"):
            self.feature_names_in_ = self.lower_regressor_.feature_names_in_

        # OOS scores in fold-concatenated order (identical for both models)
        oos_index = np.concatenate(self.lower_regressor_.oos_index_)
        lo_oos = self.lower_regressor_._oos_by_fold()
        hi_oos = self.upper_regressor_._oos_by_fold()
        y_oos = np.asarray(y_arr[oos_index], dtype=float)
        q_lo, q_hi = _ordered(lo_oos["predictions"], hi_oos["predictions"])
        lower_scores = q_lo - y_oos
        upper_scores = y_oos - q_hi
        self._score_fold_indices_ = lo_oos["fold_indices"]
        self.lower_scores_ = lower_scores
        self.upper_scores_ = upper_scores
        self.conformal_scores_ = np.maximum(lower_scores, upper_scores) if self.symmetric else None

        margins = self._fold_margins(self.alpha)
        if self.symmetric:
            self.quantiles_, self.general_quantile_ = margins[0]
        else:
            (self.lower_quantiles_, self.general_lower_quantile_) = margins[0]
            (self.upper_quantiles_, self.general_upper_quantile_) = margins[1]
        first = int(self._forward())
        finite = all(np.all(np.isfinite(q[first:])) and np.isfinite(g) for q, g in margins)
        if not finite:
            warnings.warn(
                "Some conformal calibration sets have too few scores for a finite "
                f"margin at alpha={self.alpha}; the affected intervals are infinite. "
                "Use a larger alpha or more data.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _forward(self) -> bool:
        """True if calibration sets may only hold earlier rows."""
        return isinstance(self.cv, TimeFolds)

    def _fold_margins(self, alpha: float) -> list[tuple[np.ndarray, float]]:
        """Per-fold and general margins: one pair (symmetric) or lower/upper pairs."""
        folds = self._score_fold_indices_
        n_folds = len(self.lower_regressor_.models_)
        if self.symmetric:
            assert self.conformal_scores_ is not None
            return [
                cross_conformal_quantiles(
                    self.conformal_scores_, folds, n_folds, alpha, forward=self._forward()
                )
            ]
        return [
            cross_conformal_quantiles(
                self.lower_scores_, folds, n_folds, alpha / 2, forward=self._forward()
            ),
            cross_conformal_quantiles(
                self.upper_scores_, folds, n_folds, alpha / 2, forward=self._forward()
            ),
        ]

    def predict_interval(
        self, X: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> np.ndarray:
        """Predict conformalized quantile intervals.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate for this call (see the class
                note on efficiency). None uses the fitted alpha.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        check_is_fitted(self)
        if alpha is not None and (isinstance(alpha, bool) or not 0 < alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        for model in (self.lower_regressor_, self.upper_regressor_):
            model.new_rows = self.new_rows
        q_lo, q_hi = _ordered(
            self.lower_regressor_.predict(X, ids=ids), self.upper_regressor_.predict(X, ids=ids)
        )

        if alpha is None or alpha == self.alpha:
            if self.symmetric:
                margins = [(self.quantiles_, self.general_quantile_)]
            else:
                margins = [
                    (self.lower_quantiles_, self.general_lower_quantile_),
                    (self.upper_quantiles_, self.general_upper_quantile_),
                ]
        else:
            margins = self._fold_margins(alpha)

        folds = self.lower_regressor_._route(X, ids)

        def _route(per_fold: np.ndarray, general: float) -> np.ndarray:
            return with_general(per_fold, general)[folds]

        m_lo = _route(*margins[0])
        m_hi = m_lo if self.symmetric else _route(*margins[1])
        lower = q_lo - m_lo
        upper = q_hi + m_hi
        # A negative margin can be larger than half the band. No value scores low
        # enough then, and the narrowest interval stands for the empty one
        crossed = lower > upper
        if np.any(crossed):
            mid = (lower[crossed] + upper[crossed]) / 2
            lower[crossed] = mid
            upper[crossed] = mid
        return np.column_stack([lower, upper])

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Midpoint of the conformalized interval (CQR has no point model).

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples,)``.
        """
        with np.errstate(invalid="ignore"):
            middle = self.predict_interval(X, ids=ids).mean(axis=1)
        # Rows without a score are NaN in the quantile models, too
        unbounded = ~np.isfinite(middle)
        if unbounded.any():
            # Infinite margins have no midpoint: use the quantile models' own
            q_lo = self.lower_regressor_.predict(X, ids=ids)
            q_hi = self.upper_regressor_.predict(X, ids=ids)
            middle[unbounded] = (0.5 * (q_lo + q_hi))[unbounded]
        return middle

    def coverage(
        self, X: Any, y: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> float:
        """Fraction of samples whose target falls inside its interval.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            alpha: Override miscoverage rate.

        Returns:
            Empirical coverage in [0, 1].
        """
        intervals = self.predict_interval(X, ids=ids, alpha=alpha)
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        return interval_coverage(y_arr, intervals)

    def interval_width(
        self, X: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> np.ndarray:
        """Width of each prediction interval.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate.

        Returns:
            1-D array of widths.
        """
        intervals = self.predict_interval(X, ids=ids, alpha=alpha)
        return intervals[:, 1] - intervals[:, 0]
