"""Conformal prediction sets for classification.

Provides ``OOSConformalClassifier``, which turns the out-of-sample class
probabilities of an ``OOSClassifier`` into prediction sets that contain
the true label with a probability of about ``1 - alpha`` (see
``OOSConformalRegressor`` for the conditions). Supports the LAC, APS (Romano, Sesia &
Candes, 2020) and RAPS (Angelopoulos et al., 2021) scores, randomized or
not, and class-conditional (Mondrian) coverage.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from ._estimators import OOSClassifier
from ._intervals import cross_conformal_quantiles
from ._refresh import stable_uniforms
from ._rows import predict_rows, with_general
from ._sklearn import WrapperTagsMixin, merge_sample_weight
from ._time import TimeFolds
from ._validation import reset_fitted_state, validate_target

_METHODS = ("lac", "aps", "raps")


def class_scores(
    probs: np.ndarray,
    method: str,
    u: np.ndarray | float = 0.0,
    *,
    lam: float = 0.0,
    k_reg: int = 1,
) -> np.ndarray:
    """Nonconformity score of every candidate label.

    Args:
        probs: Probability matrix of shape ``(n, n_classes)``.
        method: ``"lac"`` (``1 - p_y``), ``"aps"`` (probability mass of the
            labels ranked above ``y`` plus ``u * p_y``) or ``"raps"`` (APS
            plus ``lam * max(0, rank(y) - k_reg)``).
        u: Share of its own probability in a label's score: one uniform draw
            per row for the randomized scores, 0 for the others.
        lam: RAPS penalty weight.
        k_reg: RAPS rank from which the penalty applies (1-based).

    Returns:
        Score matrix of shape ``(n, n_classes)`` (lower = more conforming).
    """
    probs = np.asarray(probs, dtype=float)
    if method == "lac":
        return 1.0 - probs
    n, n_classes = probs.shape
    # Stable descending order: ties are broken by column index, identically
    # for calibration and prediction
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    above = np.cumsum(sorted_p, axis=1) - sorted_p  # mass strictly ranked above
    weight = np.broadcast_to(np.asarray(u, dtype=float), n)[:, None]
    sorted_scores = above + weight * sorted_p
    if method == "raps":
        ranks = np.arange(1, n_classes + 1)
        sorted_scores = sorted_scores + lam * np.maximum(0, ranks - k_reg)[None, :]
    scores = np.empty_like(sorted_scores)
    np.put_along_axis(scores, order, sorted_scores, axis=1)
    return scores


class OOSConformalClassifier(WrapperTagsMixin, ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Cross-conformal prediction sets from out-of-sample probabilities.

    Wraps an ``OOSClassifier``. The OOS probability of each training row's
    true label gives its nonconformity score; a label enters a row's
    prediction set when its score is at most the conformal quantile of the
    calibration scores. Training IDs use the fold model that held them out
    and a quantile from the other folds' scores (cross-conformal); unseen
    IDs use the general model and the quantile of all scores. Quantiles are
    infinite (every label included) when a calibration set has fewer than
    ``1/alpha - 1`` scores.

    Args:
        estimator: A scikit-learn-compatible classifier with
            ``predict_proba``.
        id_col: Column name or index for unique identifiers.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for fold splitting and the randomized scores.
        stratified: Stratified folds (see ``OOSClassifier``).
        verbose: Verbosity level.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
            is one general model trained on all rows. ``"average"`` is the mean
            of the fold models; no general model is trained.
        scoring: Metrics computed on the OOS folds.
        alpha: Miscoverage rate. Default 0.1: sets contain the true label
            for at least 90% of rows.
        method: ``"aps"`` (default, adaptive sets), ``"raps"`` (APS with a
            rank penalty that discourages large sets) or ``"lac"`` (least
            ambiguous set-valued classifier, ``1 - p_y``; smallest sets on
            average, least adaptive).
        lam: RAPS penalty per rank beyond ``k_reg``.
        k_reg: RAPS: number of top-ranked labels that are not penalized.
        randomized: Randomize APS/RAPS scores (``u ~ U(0, 1)`` per row) for
            exact rather than conservative coverage. The draw of a row depends
            on ``random_state`` and its ID only. Without randomization the
            score of a label is the mass ranked above it, so a set is the
            smallest group of top labels that reaches the threshold.
        allow_empty: If False (default), an empty set is replaced by the
            most probable label (only increases coverage).
        mondrian: ``None`` for marginal coverage, or ``"class"`` for
            class-conditional coverage: each label uses a quantile computed
            from the calibration rows of that class, so coverage holds
            within every true class.
        group_col: Column for group-aware fold splitting.
        strict: Raise instead of warn when the out-of-sample guarantee would
            be silently broken (see ``OOSClassifier``).

    Attributes:
        oos_classifier_: The fitted inner ``OOSClassifier``.
        classes_: Class labels; columns of ``predict_set`` follow this order.
        conformal_scores_: OOS score of each training row's true label.
        quantiles_: Per-fold thresholds; shape ``(n_folds,)``, or
            ``(n_folds, n_classes)`` with ``mondrian="class"``.
        general_quantile_: Threshold for unseen IDs (per class with
            ``mondrian="class"``).
        n_features_in_: Number of features.
        feature_names_in_: Feature names (DataFrame input only).

    Examples:
        >>> from outofsample import OOSConformalClassifier
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> model = OOSConformalClassifier(RandomForestClassifier(), alpha=0.1)
        >>> model.fit(X, y)
        >>> sets = model.predict_set(X)          # (n, n_classes) booleans
        >>> labels = model.predict_set(X, return_labels=True)
    """

    _supports_time_folds = True

    def __init__(
        self,
        estimator: Any = None,
        *,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        stratified: bool = True,
        verbose: int = 0,
        scoring: str | list[str] | dict[str, Any] | None = None,
        alpha: float = 0.1,
        method: str = "aps",
        lam: float = 0.01,
        k_reg: int = 1,
        randomized: bool = False,
        allow_empty: bool = False,
        mondrian: str | None = None,
        group_col: str | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str = "global",
    ) -> None:
        """Initialize the conformal classifier. See the class docstring."""
        self.estimator = estimator
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.stratified = stratified
        self.verbose = verbose
        self.scoring = scoring
        self.alpha = alpha
        self.method = method
        self.lam = lam
        self.k_reg = k_reg
        self.randomized = randomized
        self.allow_empty = allow_empty
        self.mondrian = mondrian
        self.group_col = group_col
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "oos_classifier_") and self.oos_classifier_.__sklearn_is_fitted__()

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Overall and per-fold metrics from the inner OOS classifier."""
        check_is_fitted(self)
        return self.oos_classifier_.cv_results_

    @property
    def id_to_fold_(self) -> dict[Any, int]:
        """ID-to-fold mapping from the inner OOS classifier."""
        check_is_fitted(self)
        return self.oos_classifier_.id_to_fold_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        Delegates to the inner OOS classifier (see ``OOSClassifier.last_routing_``).
        """
        check_is_fitted(self)
        return self.oos_classifier_.last_routing_

    def _validate_params(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}")
        if isinstance(self.alpha, bool) or not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.mondrian not in (None, "class"):
            raise ValueError(f"mondrian must be None or 'class', got {self.mondrian!r}")
        if self.lam < 0:
            raise ValueError(f"lam must be >= 0, got {self.lam}")
        if isinstance(self.k_reg, bool) or not isinstance(self.k_reg, (int, np.integer)):
            raise ValueError(f"k_reg must be an int, got {self.k_reg!r}")
        if self.randomized and self.method == "lac":
            raise ValueError("randomized applies to method='aps' or 'raps' only")

    def _own_mass_share(self, X: Any, ids: Any | None) -> np.ndarray | float:
        """Share of its own probability in each label's APS/RAPS score, per row.

        Random draws depend on the ID, so a row gets the same draw whether it
        is scored alone or in a batch.
        """
        if not self.randomized:
            # Models saved by 1.1.0 have calibration scores with the full mass
            return getattr(self, "_own_mass_", 1.0)
        rows = predict_rows(self.oos_classifier_, X, ids, check=False)
        return stable_uniforms(rows.ids, getattr(self, "_draw_seed_", self.random_state or 0))

    def _scores(self, probs: np.ndarray, u: np.ndarray | float) -> np.ndarray:
        return class_scores(probs, self.method, u, lam=self.lam, k_reg=int(self.k_reg))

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
    ):
        """Fit the OOS classifier and compute the conformal thresholds.

        Args:
            X: Training data, optionally containing the ID column.
            y: Class labels.
            ids: Explicit ID array when X does not contain an ID column.
            sample_weight: Sample weights, passed to the underlying ``fit``.
            **fit_params: Passed to the underlying estimator's ``fit``.

        Returns:
            self
        """
        fit_params = merge_sample_weight(fit_params, sample_weight)
        self._validate_params()
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        reset_fitted_state(self)
        self.oos_classifier_ = OOSClassifier(
            estimator=self.estimator,
            id_col=self.id_col,
            cv=self.cv,
            random_state=self.random_state,
            stratified=self.stratified,
            verbose=self.verbose,
            scoring=self.scoring,
            group_col=self.group_col,
            strict=self.strict,
            n_jobs=self.n_jobs,
            new_rows=self.new_rows,
        )
        self.oos_classifier_.fit(X, y_arr, ids=ids, **fit_params)
        if not hasattr(self.oos_classifier_._any_model(), "predict_proba"):
            raise ValueError(
                f"{type(self.estimator).__name__} does not implement predict_proba, "
                "which conformal prediction sets require"
            )

        if self._forward():
            # The first fold has no earlier scores
            self.oos_classifier_._time_plan_["first_scored"] = 1

        self.classes_ = self.oos_classifier_.classes_
        self.n_features_in_ = self.oos_classifier_.n_features_in_
        if hasattr(self.oos_classifier_, "feature_names_in_"):
            self.feature_names_in_ = self.oos_classifier_.feature_names_in_

        oos = self.oos_classifier_._oos_by_fold()
        oos_index = np.concatenate(self.oos_classifier_.oos_index_)
        label_idx = np.searchsorted(self.classes_, y_arr[oos_index])
        probs = oos["probabilities"]
        self._own_mass_ = 0.0
        self._draw_seed_ = int(check_random_state(self.random_state).randint(2**31 - 1))
        share = np.broadcast_to(self._own_mass_share(X, ids), len(y_arr))
        all_scores = self._scores(probs, share[oos_index])
        self.conformal_scores_ = all_scores[np.arange(len(probs)), label_idx]
        self._score_labels_ = label_idx
        self._score_fold_indices_ = oos["fold_indices"]

        self.quantiles_, self.general_quantile_ = self._thresholds(self.alpha)
        first = int(self._forward())  # the first time fold has no threshold
        thresholds = (self.quantiles_[first:], self.general_quantile_)
        if not all(np.all(np.isfinite(t)) for t in thresholds):
            warnings.warn(
                "Some conformal calibration sets have fewer than 1/alpha - 1 = "
                f"{1 / self.alpha - 1:.0f} scores (per class with mondrian='class'); "
                "the affected labels are always included in the prediction sets.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _forward(self) -> bool:
        """True if calibration sets may only hold earlier rows."""
        return isinstance(self.cv, TimeFolds)

    def _thresholds(self, alpha: float) -> tuple[np.ndarray, Any]:
        """Per-fold and general thresholds at ``alpha`` (per class for Mondrian)."""
        scores = self.conformal_scores_
        folds = self._score_fold_indices_
        n_folds = len(self.oos_classifier_.models_)
        if self.mondrian is None:
            return cross_conformal_quantiles(scores, folds, n_folds, alpha, forward=self._forward())
        n_classes = len(self.classes_)
        per_fold = np.empty((n_folds, n_classes))
        general = np.empty(n_classes)
        for c in range(n_classes):
            in_class = self._score_labels_ == c
            per_fold[:, c], general[c] = cross_conformal_quantiles(
                scores[in_class], folds[in_class], n_folds, alpha, forward=self._forward()
            )
        return per_fold, general

    def predict_set(
        self,
        X: Any,
        *,
        ids: Any | None = None,
        alpha: float | None = None,
        return_labels: bool = False,
    ) -> Any:
        """Conformal prediction sets.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate for this call; thresholds are
                recomputed from the stored scores (no refit). None uses the
                fitted alpha.
            return_labels: If True, return a list with the array of labels
                in each row's set instead of the membership matrix.

        Returns:
            Boolean array of shape ``(n_samples, n_classes)`` whose column
            ``j`` says whether ``classes_[j]`` is in the row's set, or a list
            of label arrays when ``return_labels=True``.
        """
        check_is_fitted(self)
        if alpha is not None and (isinstance(alpha, bool) or not 0 < alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.oos_classifier_.new_rows = self.new_rows
        probs = self.oos_classifier_.predict_proba(X, ids=ids)
        scores = self._scores(probs, self._own_mass_share(X, ids))

        if alpha is None or alpha == self.alpha:
            per_fold, general = self.quantiles_, self.general_quantile_
        else:
            per_fold, general = self._thresholds(alpha)
        folds = self.oos_classifier_._route(X, ids)
        thresholds = with_general(per_fold, general)[folds]
        if self.mondrian is None:
            thresholds = thresholds[:, None]
        # Rows without a score (time folds): nothing is known, so every label
        sets = (scores <= thresholds) | np.isnan(probs)

        if not self.allow_empty:
            empty = ~sets.any(axis=1)
            sets[empty, np.argmax(probs[empty], axis=1)] = True
        if return_labels:
            return [self.classes_[row] for row in sets]
        return sets

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Most probable class from the fold-routed OOS model.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples,)``.
        """
        check_is_fitted(self)
        self.oos_classifier_.new_rows = self.new_rows
        return self.oos_classifier_.predict(X, ids=ids)

    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Fold-routed OOS class probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, n_classes)``.
        """
        check_is_fitted(self)
        self.oos_classifier_.new_rows = self.new_rows
        return self.oos_classifier_.predict_proba(X, ids=ids)

    def coverage(
        self, X: Any, y: Any, *, ids: Any | None = None, alpha: float | None = None
    ) -> float:
        """Fraction of rows whose true label is in the prediction set.

        Args:
            X: Input data.
            y: True labels.
            ids: Explicit ID array.
            alpha: Override miscoverage rate.

        Returns:
            Empirical coverage in [0, 1].
        """
        sets = self.predict_set(X, ids=ids, alpha=alpha)
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        idx = np.searchsorted(self.classes_, y_arr)
        known = (idx < len(self.classes_)) & (
            self.classes_[np.minimum(idx, len(self.classes_) - 1)] == y_arr
        )
        covered = np.zeros(len(y_arr), dtype=bool)
        covered[known] = sets[np.flatnonzero(known), idx[known]]
        scored = ~np.isnan(self.oos_classifier_.predict_proba(X, ids=ids)).any(axis=1)
        return float(covered[scored].mean())

    def set_size(self, X: Any, *, ids: Any | None = None, alpha: float | None = None) -> np.ndarray:
        """Number of labels in each row's prediction set.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Override miscoverage rate.

        Returns:
            Integer array of shape ``(n_samples,)``.
        """
        return self.predict_set(X, ids=ids, alpha=alpha).sum(axis=1)
