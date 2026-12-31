"""Calibrated out-of-sample classifier.

Provides ``OOSCalibratedClassifier`` which wraps an ``OOSClassifier`` and
fits probability calibrators on OOS predictions. Two calibration strategies
are supported:

- **Cross-calibration** (``calibration_cv="cross"``): calibrator i is trained
  on OOS predictions from all folds except fold i. Fast, abundant data per
  calibrator, but assumes all fold models share similar miscalibration.

- **CV-calibrate** (``calibration_cv=<int>``): each fold's OOS data is
  further split into sub-folds, and calibrators are fit in a leave-one-out
  fashion within each fold. Each calibrator is trained on its own fold
  model's predictions — model-specific, no cross-model assumption. Rows that
  share an ID or a group stay in the same sub-fold.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from ._estimators import OOSClassifier
from ._prediction import drop_unscored, pick_labels
from ._routing import (
    migrate_fitted_state,
    subfold_splits,
    unit_codes,
)
from ._rows import Rows, predict_rows, record_subfolds, route_rows, route_subfolds
from ._sklearn import WrapperTagsMixin, merge_sample_weight
from ._time import UNSCORED, TimeFolds
from ._validation import (
    reset_fitted_state,
    validate_target,
)
from ._venn_abers import venn_abers_interval, venn_abers_table

_PLATT_ALIASES = frozenset({"sigmoid", "platt"})


_AUTO_METHODS = ("platt", "beta", "isotonic", "temperature")
_METHODS = ("auto", "beta", "sigmoid", "platt", "isotonic", "temperature", "venn-abers")


class OOSCalibratedClassifier(WrapperTagsMixin, ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Calibrated out-of-sample classifier.

    Wraps an ``OOSClassifier`` and fits probability calibrators on the
    OOS predictions generated during fit.

    Args:
        estimator: A scikit-learn-compatible classifier.
        id_col: Column name or index for unique identifiers.
        cv: Number of folds or a scikit-learn CV splitter for the base OOS model.
        random_state: Seed for fold splitting.
        stratified: Use StratifiedKFold for binary classification.
        verbose: Verbosity level.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        scoring: Metrics to compute on OOS folds.
        calibration_method: Calibration algorithm. One of:
            - ``"beta"`` — Beta calibration: logistic regression without
              penalty on ``[log(s), -log(1-s)]``. 3 parameters.
            - ``"sigmoid"`` or ``"platt"`` (default) — Platt scaling:
              logistic regression without penalty on the log-odds of the
              score, with Platt's smoothed targets. 2 parameters.
            - ``"isotonic"`` — Isotonic regression. Non-parametric.
            - ``"venn-abers"`` — Venn-ABERS, binary targets only. Also gives
              probability intervals (``predict_proba_interval``).
            - ``"temperature"`` — divides the log-odds by one number. It
              cannot shift the average probability, so a model that is too
              high or too low on average stays so.
            - ``"auto"`` — Platt, beta, isotonic or temperature, whichever
              has the best cross-validated Brier score on the pooled
              out-of-sample scores. Every fold uses the same method
              (``best_calibration_method_``).
        calibration_cv: Calibration strategy. One of:
            - ``"cross"`` (default) — Cross-calibration: calibrator i trained
              on OOS predictions from all folds except fold i.
            - An integer ``C >= 2`` — CV-calibrate: each OOS fold is split
              into C sub-folds, and C calibrators are fit per fold model in
              a leave-one-sub-fold-out fashion. Higher C means more data per
              calibrator. Each calibrator is model-specific.
            - ``"hybrid"`` — Average of cross-calibrated and CV-calibrated
              probabilities. Blends cross-model and model-specific calibration.
              Use ``hybrid_cv_cal`` to set the number of sub-folds for the
              CV-calibrate component (default 2).
        hybrid_cv_cal: Number of sub-folds for the CV-calibrate component
            when ``calibration_cv="hybrid"``. Default 2. Ignored for other
            calibration_cv values.

    Note:
        Each fold has its own calibrator, because a calibrator must not see
        the rows it scores. With few rows of the rarest class these
        calibrators differ by chance, and the calibrated scores rank the
        training rows a little worse than the raw scores. ``fit`` warns below
        25 such rows per calibrator (100 for isotonic and Venn-ABERS). New
        rows share one calibrator and keep their ranking.

    Attributes:
        oos_classifier_: The fitted inner OOSClassifier.
        calibrators_: Calibrator data (structure depends on calibration_cv).
        general_calibrator_: Calibrator for unseen IDs (general model).
        classes_: Unique class labels.
        n_features_in_: Number of features.
        feature_names_in_: Feature names (only for string column names).

    Examples:
        Cross-calibration (default):

        >>> model = OOSCalibratedClassifier(estimator, id_col="id", cv=5)
        >>> model.fit(X, y)

        CV-calibrate with 5 sub-folds per OOS fold:

        >>> model = OOSCalibratedClassifier(
        ...     estimator, id_col="id", cv=5, calibration_cv=5,
        ... )
        >>> model.fit(X, y)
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
        calibration_method: str = "platt",
        calibration_cv: str | int = "cross",
        hybrid_cv_cal: int = 2,
        group_col: str | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        """Initialize the calibrated OOS classifier.

        Args:
            estimator: Any sklearn-compatible classifier with predict_proba.
            id_col: Column name, index, or None for row indices.
            cv: Number of base OOS folds or an sklearn CV splitter.
            random_state: Seed for all splitting (base folds + calibration sub-folds).
            stratified: Use StratifiedKFold for binary targets.
            verbose: 0 = silent, 1 = progress bar.
            scoring: Metrics to compute. String, list, dict, or None.
            calibration_method: ``"platt"`` (or ``"sigmoid"``), ``"beta"``, ``"isotonic"``,
                ``"venn-abers"``, ``"temperature"`` or ``"auto"``.
            calibration_cv: ``"cross"``, ``"hybrid"``, or an int >= 2.
            hybrid_cv_cal: Sub-fold count for hybrid's CV-calibrate component.
            group_col: Column name for group-aware fold splitting.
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
        self.stratified = stratified
        self.verbose = verbose
        self.scoring = scoring
        self.calibration_method = calibration_method
        self.calibration_cv = calibration_cv
        self.hybrid_cv_cal = hybrid_cv_cal
        self.group_col = group_col
        self.strict = strict
        self.n_jobs = n_jobs

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "oos_classifier_") and self.oos_classifier_.__sklearn_is_fitted__()

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        migrate_fitted_state(self)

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
    ) -> OOSCalibratedClassifier:
        """Fit the OOS classifier and calibrate probabilities.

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
        self._validate_params()
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        if self.calibration_method == "venn-abers" and len(np.unique(y_arr)) > 2:
            raise ValueError("calibration_method='venn-abers' supports binary classification only")
        reset_fitted_state(self)
        # 1. Fit inner OOS classifier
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
        )
        self.oos_classifier_.fit(X, y_arr, ids=ids, **fit_params)

        timed = isinstance(self.cv, TimeFolds)
        if timed:
            # The first fold has no earlier out-of-sample scores to calibrate with
            self.oos_classifier_._time_plan_["first_scored"] = 1

        # Copy sklearn attributes
        self.classes_ = self.oos_classifier_.classes_
        self.n_features_in_ = self.oos_classifier_.n_features_in_
        if hasattr(self.oos_classifier_, "feature_names_in_"):
            self.feature_names_in_ = self.oos_classifier_.feature_names_in_

        # 2. Get OOS predictions with probabilities
        oos_data = self.oos_classifier_.get_oos_predictions()
        if "probabilities" not in oos_data:
            raise ValueError(
                "The underlying estimator does not support predict_proba. "
                "Calibration requires probability estimates."
            )

        oos_probs = oos_data["probabilities"]
        oos_fold_indices = oos_data["fold_indices"]

        # Recover true labels in fold order
        all_oos_indices = np.concatenate(self.oos_classifier_.oos_index_)
        oos_y = y_arr[all_oos_indices]
        # Weighted rows count the same way in the calibrators as in the model;
        # unweighted calibration would undo the shift the weights ask for
        weight = fit_params.get("sample_weight")
        oos_w = None if weight is None else np.asarray(weight, dtype=float)[all_oos_indices]

        n_folds = len(self.oos_classifier_.models_)
        is_binary = len(self.classes_) == 2

        rows = predict_rows(self.oos_classifier_, X, ids, check=False)
        oos_ids = rows.ids[all_oos_indices]
        oos_groups = None if rows.groups is None else rows.groups[all_oos_indices]

        oos_units = unit_codes(oos_ids, oos_groups)

        self._method_ = self.calibration_method
        if self.calibration_method == "auto":
            self._method_ = self._choose_method(
                oos_probs, oos_y, oos_w, oos_fold_indices, oos_units, is_binary
            )
            self.best_calibration_method_ = self._method_

        # 3. Dispatch to calibration strategy
        if isinstance(self.calibration_cv, int):
            self._fit_cv_calibrate(
                oos_probs,
                oos_y,
                oos_w,
                oos_fold_indices,
                n_folds,
                is_binary,
                (oos_ids, oos_groups, oos_units),
            )
        elif self.calibration_cv == "cross":
            self._fit_cross_calibrate(
                oos_probs, oos_y, oos_w, oos_fold_indices, n_folds, is_binary, oos_units
            )
        elif self.calibration_cv == "hybrid":
            self._fit_cross_calibrate(
                oos_probs, oos_y, oos_w, oos_fold_indices, n_folds, is_binary, oos_units
            )
            self._fit_cv_calibrate(
                oos_probs,
                oos_y,
                oos_w,
                oos_fold_indices,
                n_folds,
                is_binary,
                (oos_ids, oos_groups, oos_units),
                cv_cal=self.hybrid_cv_cal,
            )
            self._calibration_mode_ = "hybrid"
        else:
            raise ValueError(
                f"calibration_cv must be 'cross', 'hybrid', or an int >= 2, "
                f"got {self.calibration_cv!r}"
            )

        # 4. General model calibrator — trained on raw OOS probs
        # (not fold-calibrated probs, to avoid indirect leakage through fold calibrators)
        self.general_calibrator_ = self._fit_calibrator(oos_probs, oos_y, oos_w, is_binary)
        self._warn_if_few_cases(oos_y, oos_fold_indices)

        return self

    def _warn_if_few_cases(self, y: np.ndarray, folds: np.ndarray) -> None:
        """Warn when the calibrators of the folds must differ by chance.

        A calibrated probability has a relative error of about ``1 / sqrt(m)``
        for ``m`` rows of the rarer class. The calibrator of every fold has its
        own error, so rows of different folds are ranked against each other with
        this error on top. In simulations the ROC AUC of the training rows drops
        by about ``0.16 / m`` with Platt scaling and by 0.02 with isotonic
        regression at ``m = 100``.
        """
        # Rows of each class (first axis) in the calibration set of each fold
        n = folds.max() + 1
        cases = np.stack([np.bincount(folds[y == c], minlength=n) for c in self.classes_])
        if isinstance(self.cv, TimeFolds):
            cases = cases[:, :1]  # the first calibrator has the fewest rows
        elif isinstance(self.calibration_cv, int):
            cases = cases * (self.calibration_cv - 1) // self.calibration_cv
        else:
            cases = cases.sum(axis=1, keepdims=True) - cases
        fewest = int(np.minimum(cases, cases.sum(axis=0) - cases).min())
        needed = 100 if self._method_ in ("isotonic", "venn-abers") else 25
        if fewest < needed:
            warnings.warn(
                f"The smallest calibration set has about {fewest} rows of the rarest class; "
                f"calibration_method={self._method_!r} needs about {needed}. The calibrators of "
                "the folds differ by chance, which lowers the ranking (ROC AUC) of the training "
                "rows. Rank them with the uncalibrated scores, or use fewer sub-folds, "
                "calibration_method='platt' or more data.",
                UserWarning,
                stacklevel=3,
            )

    def _validate_params(self) -> None:
        """Validate constructor parameters (at fit time, per sklearn convention)."""
        if self.calibration_method not in _METHODS:
            raise ValueError(
                f"Unknown calibration_method {self.calibration_method!r}. "
                f"Supported: {', '.join(map(repr, _METHODS))}."
            )
        cal_cv = self.calibration_cv
        is_int = isinstance(cal_cv, int) and not isinstance(cal_cv, bool)
        if not (is_int or cal_cv in ("cross", "hybrid")):
            raise ValueError(
                f"calibration_cv must be 'cross', 'hybrid', or an int >= 2, got {cal_cv!r}"
            )
        if is_int and int(cal_cv) < 2:
            raise ValueError(f"calibration_cv int must be >= 2, got {cal_cv}")
        if isinstance(self.cv, TimeFolds) and cal_cv != "cross":
            raise ValueError(
                "cv=TimeFolds(...) needs calibration_cv='cross': sub-folds would calibrate a "
                "row with later rows of its block."
            )
        hyb = self.hybrid_cv_cal
        if isinstance(hyb, bool) or not isinstance(hyb, int) or hyb < 2:
            raise ValueError(f"hybrid_cv_cal must be an int >= 2, got {hyb!r}")

    # ------------------------------------------------------------------
    # Calibration strategies
    # ------------------------------------------------------------------

    def _fit_cross_calibrate(
        self,
        oos_probs: np.ndarray,
        oos_y: np.ndarray,
        oos_w: np.ndarray | None,
        oos_fold_indices: np.ndarray,
        n_folds: int,
        is_binary: bool,
        oos_units: np.ndarray,
    ) -> None:
        """Cross-calibration: calibrator i trained on all folds except i.

        Args:
            oos_probs: OOS probability predictions in fold order.
            oos_y: True labels in fold order.
            oos_w: Sample weights in fold order, or None.
            oos_fold_indices: Fold index for each OOS prediction.
            n_folds: Number of folds.
            is_binary: Whether this is binary classification.
            oos_units: Unit (linked IDs and groups) of each OOS prediction.
        """
        self.calibrators_: list[Any] = []
        for fold_i in range(n_folds):
            if isinstance(self.cv, TimeFolds):
                # Earlier folds only, without the IDs and groups of this fold
                if fold_i == 0:
                    self.calibrators_.append(None)
                    continue
                own = oos_units[oos_fold_indices == fold_i]
                mask = (oos_fold_indices < fold_i) & ~np.isin(oos_units, own)
                if not mask.any():
                    raise ValueError(
                        f"Time fold {fold_i} cannot be calibrated: every earlier score belongs "
                        "to an ID or group that is in the fold as well."
                    )
            else:
                mask = oos_fold_indices != fold_i
            calibrator = self._fit_calibrator(
                oos_probs[mask], oos_y[mask], _take(oos_w, mask), is_binary
            )
            self.calibrators_.append(calibrator)
        self._calibration_mode_ = "cross"

    def _fit_cv_calibrate(
        self,
        oos_probs: np.ndarray,
        oos_y: np.ndarray,
        oos_w: np.ndarray | None,
        oos_fold_indices: np.ndarray,
        n_folds: int,
        is_binary: bool,
        oos_keys: tuple[np.ndarray, np.ndarray | None, np.ndarray],
        cv_cal: int | None = None,
    ) -> None:
        """CV-calibrate: sub-fold calibration within each OOS fold.

        For each fold model i, its OOS predictions are split into C sub-folds.
        Calibrator (i, j) is trained on all sub-folds except j and applied
        to sub-fold j. This gives model-specific calibrators with no
        cross-model assumptions.

        Args:
            oos_probs: OOS probability predictions in fold order.
            oos_y: True labels in fold order.
            oos_w: Sample weights in fold order, or None.
            oos_fold_indices: Fold index for each OOS prediction.
            n_folds: Number of folds.
            is_binary: Whether this is binary classification.
            oos_keys: ID, group and unit (linked IDs and groups) of each OOS
                prediction; the groups are None without ``group_col``.
            cv_cal: Number of sub-folds. If None, uses ``self.calibration_cv``.
        """
        if cv_cal is None:
            cv_cal = self.calibration_cv if isinstance(self.calibration_cv, int) else None
        if not isinstance(cv_cal, int) or cv_cal < 2:
            raise ValueError(f"calibration_cv must be >= 2, got {cv_cal}")

        # For each fold, build sub-fold calibrators
        # Store: per fold, a list of (calibrator, sub_fold_mask) pairs
        self._fold_cal_data_: list[list[tuple[Any, np.ndarray]]] = []
        oos_ids, oos_groups, oos_units = oos_keys
        # Number fold * cv_cal + sub_fold of every OOS sample
        codes = oos_fold_indices * cv_cal

        rng = np.random.RandomState(self.random_state)

        for fold_i in range(n_folds):
            fold_mask = oos_fold_indices == fold_i
            fold_indices = np.where(fold_mask)[0]

            # Rows that share an ID or a group stay in one sub-fold
            sub_splits = subfold_splits(oos_units[fold_indices], cv_cal, rng)
            if sub_splits is None:
                # Too few samples for sub-folding: fall back to cross-calibration
                # (other folds' OOS data) so the calibrator never sees the rows
                # it is applied to
                other = oos_fold_indices != fold_i
                cal = self._fit_calibrator(
                    oos_probs[other], oos_y[other], _take(oos_w, other), is_binary
                )
                self._fold_cal_data_.append([(cal, fold_indices)])
                continue

            sub_fold_cals: list[tuple[Any, np.ndarray]] = []

            for sub_j, (sub_train_idx, sub_test_idx) in enumerate(sub_splits):
                # sub_train_idx/sub_test_idx are indices INTO fold_indices
                cal_train_pos = fold_indices[sub_train_idx]
                cal_test_pos = fold_indices[sub_test_idx]

                calibrator = self._fit_calibrator(
                    oos_probs[cal_train_pos],
                    oos_y[cal_train_pos],
                    _take(oos_w, cal_train_pos),
                    is_binary,
                )
                sub_fold_cals.append((calibrator, cal_test_pos))
                codes[cal_test_pos] += sub_j

            self._fold_cal_data_.append(sub_fold_cals)

        self._calibration_mode_ = "cv_calibrate"

        record_subfolds(self, oos_ids, oos_groups, codes, cv_cal)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict calibrated class probabilities.

        Routes each sample to its fold model, gets raw probabilities,
        then applies the appropriate calibrator based on the calibration
        strategy.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Calibrated probability estimates of shape ``(n_samples, n_classes)``.
        """
        check_is_fitted(self)
        raw_probs = self.oos_classifier_.predict_proba(X, ids=ids)

        rows = predict_rows(self.oos_classifier_, X, ids, check=False)
        is_binary = len(self.classes_) == 2

        if self._calibration_mode_ == "cross":
            calibrated = self._predict_cross(raw_probs, rows, is_binary)
        elif self._calibration_mode_ == "cv_calibrate":
            calibrated = self._predict_cv_calibrate(raw_probs, rows, is_binary)
        elif self._calibration_mode_ == "hybrid":
            cross_probs = self._predict_cross(raw_probs, rows, is_binary)
            cv_probs = self._predict_cv_calibrate(raw_probs, rows, is_binary)
            calibrated = 0.5 * cross_probs + 0.5 * cv_probs
        else:
            raise ValueError(f"Unknown calibration mode: {self._calibration_mode_!r}")

        return calibrated

    def _predict_cross(self, raw_probs: np.ndarray, rows: Rows, is_binary: bool) -> np.ndarray:
        """Apply cross-calibration at predict time.

        Args:
            raw_probs: Raw probabilities from OOS fold dispatch.
            rows: The prediction rows.
            is_binary: Whether binary classification.

        Returns:
            Calibrated probabilities.
        """
        fold_indices = route_rows(self.oos_classifier_, rows)
        calibrated = np.empty_like(raw_probs)

        for fold in np.unique(fold_indices):
            mask = fold_indices == fold
            if fold == UNSCORED:
                calibrated[mask] = np.nan
                continue
            if fold == -1 or fold >= len(self.calibrators_):
                cal = self.general_calibrator_
            else:
                cal = self.calibrators_[fold]
            calibrated[mask] = self._apply_calibrator(cal, raw_probs[mask], is_binary)

        return calibrated

    def _predict_cv_calibrate(
        self, raw_probs: np.ndarray, rows: Rows, is_binary: bool
    ) -> np.ndarray:
        """Apply cv-calibrate at predict time.

        For known IDs: use the sub-fold calibrator that didn't see this sample.
        For unseen IDs: use the general calibrator.

        Args:
            raw_probs: Raw probabilities from OOS fold dispatch.
            rows: The prediction rows.
            is_binary: Whether binary classification.

        Returns:
            Calibrated probabilities.
        """
        calibrated = np.empty_like(raw_probs)

        # Build (fold, subfold) arrays for vectorized routing
        fold_arr, sub_arr = route_subfolds(self, rows)

        # Apply calibrators per (fold, subfold) group
        for fold_i, sub_fold_cals in enumerate(self._fold_cal_data_):
            for sub_j, (cal, _positions) in enumerate(sub_fold_cals):
                mask = (fold_arr == fold_i) & (sub_arr == sub_j)
                if mask.any():
                    calibrated[mask] = self._apply_calibrator(cal, raw_probs[mask], is_binary)

        # Unseen IDs → general calibrator
        unseen_mask = fold_arr == -1
        if unseen_mask.any():
            calibrated[unseen_mask] = self._apply_calibrator(
                self.general_calibrator_, raw_probs[unseen_mask], is_binary
            )

        return calibrated

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict class labels using calibrated probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Class labels of shape ``(n_samples,)``.
        """
        probs = self.predict_proba(X, ids=ids)
        return pick_labels(self.classes_, probs)

    def predict_proba_interval(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Venn-ABERS probability intervals [p0, p1] for the positive class.

        Each sample's raw fold-routed probability is calibrated twice —
        with the test point forced to label 0 (p0) and to label 1 (p1) —
        yielding an interval that brackets the calibrated probability
        without any symmetry assumption. The point estimate from
        ``predict_proba`` always lies within it.

        Requires ``calibration_method="venn-abers"`` and
        ``calibration_cv="cross"`` (the default).

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [p0, p1].

        Raises:
            ValueError: If the calibration method is not venn-abers or the
                calibration strategy is not cross-calibration.
        """
        check_is_fitted(self)
        if self.calibration_method != "venn-abers":
            raise ValueError(
                "predict_proba_interval requires calibration_method='venn-abers', "
                f"got {self.calibration_method!r}"
            )
        if self._calibration_mode_ != "cross":
            raise ValueError(
                "predict_proba_interval requires calibration_cv='cross', "
                f"got {self.calibration_cv!r}"
            )

        raw_probs = self.oos_classifier_.predict_proba(X, ids=ids)[:, 1]
        fold_indices = self.oos_classifier_._route(X, ids)
        lower = np.empty(len(raw_probs))
        upper = np.empty(len(raw_probs))
        for fold in np.unique(fold_indices):
            mask = fold_indices == fold
            if fold == UNSCORED:
                lower[mask] = upper[mask] = np.nan
                continue
            if fold == -1 or fold >= len(self.calibrators_):
                cal = self.general_calibrator_
            else:
                cal = self.calibrators_[fold]
            p0, p1 = venn_abers_interval(cal, raw_probs[mask])
            lower[mask] = p0
            upper[mask] = p1
        return np.column_stack([lower, upper])

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return mean accuracy using calibrated predictions.

        Args:
            X: Input data.
            y: True labels.
            ids: Explicit ID array.
            sample_weight: Sample weights.

        Returns:
            Accuracy score.
        """
        from sklearn.metrics import accuracy_score

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return accuracy_score(y_scored, preds, sample_weight=weight)

    # ------------------------------------------------------------------
    # Calibrator fitting and application
    # ------------------------------------------------------------------

    def _fit_calibrator(
        self,
        probs: np.ndarray,
        y: np.ndarray,
        w: np.ndarray | None,
        is_binary: bool,
        method: str | None = None,
    ) -> Any:
        """Fit a calibrator on probability estimates.

        Args:
            probs: Raw probability estimates of shape ``(n, n_classes)``.
            y: True labels.
            w: Sample weights, or None.
            is_binary: Whether this is binary classification.
            method: Calibration method; the one of this model by default.

        Returns:
            Fitted calibrator (tuple for binary, list of tuples for multiclass).
        """
        if method is None:
            method = self._method_

        if is_binary:
            p = probs[:, 1] if probs.ndim == 2 else probs
            # Calibrators regress on 0/1; column 1 is the probability of classes_[1]
            y_binary = (y == self.classes_[1]).astype(int)
            return fit_single_calibrator(p, y_binary, method, w)
        else:
            calibrators = []
            for cls_idx in range(probs.shape[1]):
                p = probs[:, cls_idx]
                y_binary = (y == self.classes_[cls_idx]).astype(int)
                calibrators.append(fit_single_calibrator(p, y_binary, method, w))
            return calibrators

    def _choose_method(
        self,
        probs: np.ndarray,
        y: np.ndarray,
        w: np.ndarray | None,
        folds: np.ndarray,
        units: np.ndarray,
        is_binary: bool,
    ) -> str:
        """The method with the best cross-validated Brier score, for ``"auto"``.

        It is chosen once, on the pooled out-of-sample scores, and used by every
        calibrator. Different methods in different folds would make the scores
        of rows from different folds hard to compare. With ``TimeFolds`` only
        the first scored block is used, which is earlier than every row that
        gets a calibrated score. Rows that share an ID or a group stay together.
        """
        rows = np.flatnonzero(folds == 0) if isinstance(self.cv, TimeFolds) else np.arange(len(y))
        splits = subfold_splits(units[rows], 5, np.random.RandomState(self.random_state))
        if splits is None:
            return "platt"
        truth = (y[:, None] == self.classes_).astype(float)
        errors = {}
        for method in _AUTO_METHODS:
            error = np.empty(len(rows))
            for train, test in splits:
                fit_rows, test_rows = rows[train], rows[test]
                calibrator = self._fit_calibrator(
                    probs[fit_rows], y[fit_rows], _take(w, fit_rows), is_binary, method
                )
                calibrated = self._apply_calibrator(calibrator, probs[test_rows], is_binary)
                error[test] = ((calibrated - truth[test_rows]) ** 2).sum(axis=1)
            errors[method] = float(np.average(error, weights=_take(w, rows)))
        return min(errors, key=lambda m: errors[m])

    def _apply_calibrator(self, calibrator: Any, probs: np.ndarray, is_binary: bool) -> np.ndarray:
        """Apply a fitted calibrator to raw probabilities.

        Args:
            calibrator: Fitted calibrator from ``_fit_calibrator``.
            probs: Raw probability estimates.
            is_binary: Whether this is binary classification.

        Returns:
            Calibrated probabilities of shape ``(n, n_classes)``.
        """
        if is_binary:
            p = probs[:, 1] if probs.ndim == 2 else probs
            cal_p = apply_single_calibrator(calibrator, p)
            return np.column_stack([1 - cal_p, cal_p])
        else:
            cal_probs = np.empty_like(probs)
            for cls_idx, cal in enumerate(calibrator):
                cal_probs[:, cls_idx] = apply_single_calibrator(cal, probs[:, cls_idx])
            row_sums = cal_probs.sum(axis=1, keepdims=True)
            row_sums = np.maximum(row_sums, 1e-10)
            return cal_probs / row_sums


# ----------------------------------------------------------------------
# Module-level calibrator primitives (shared with e.g. the PU module)
# ----------------------------------------------------------------------


def _beta_features(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.column_stack([np.log(p), np.log(1 - p)])


def _calibration_features(method: str, p: np.ndarray, eps: float) -> np.ndarray:
    """Log-odds (Platt) or ``[log(p), -log(1 - p)]`` (beta), one row per score."""
    features = _beta_features(np.asarray(p, dtype=float), eps) * [1.0, -1.0]
    return features if method == "beta" else features.sum(axis=1, keepdims=True)


def _fit_logistic(
    features: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Logistic regression without a penalty, fitted by Newton's method.

    A penalty would pull the calibrated probabilities towards the base rate,
    most of all for rare classes. Platt's smoothed targets
    ``(n1 + 1) / (n1 + 2)`` and ``1 / (n0 + 2)`` keep the solution finite when
    the scores separate the classes, or when only one class is present.

    Args:
        features: Matrix of shape ``(n, k)``.
        y: Binary labels.
        weight: Sample weights with mean 1, or None.

    Returns:
        ``(coef, intercept)``.
    """
    if weight is None:
        weight = np.ones(len(y))
    n_pos = float(weight @ y)
    n_neg = float(weight.sum()) - n_pos
    target = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    centre, scale = features.mean(axis=0), features.std(axis=0)
    varies = scale > 1e-12 * (1 + np.abs(centre))
    scale = np.where(varies, scale, 1.0)
    # Columns without variation get the coefficient 0
    Z = np.column_stack([(features - centre) / scale * varies, np.ones(len(features))])

    def loss(w: np.ndarray) -> float:
        z = Z @ w
        return float(np.mean(weight * (np.logaddexp(0, z) - target * z)))

    w = np.zeros(Z.shape[1])
    w[-1] = logit(np.average(target, weights=weight))
    current = loss(w)
    for _ in range(100):
        prob = expit(Z @ w)
        gradient = Z.T @ (weight * (prob - target)) / len(Z)
        if np.max(np.abs(gradient)) < 1e-10:
            break
        hessian = (Z * (weight * prob * (1 - prob))[:, None]).T @ Z / len(Z)
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        size = 1.0
        while (new := loss(w - size * step)) > current and size > 1e-8:
            size /= 2
        if new >= current:
            break
        w, current = w - size * step, new
    coef = w[:-1] / scale
    return coef, float(w[-1] - coef @ centre)


def _take(weight: np.ndarray | None, rows: np.ndarray) -> np.ndarray | None:
    return None if weight is None else weight[rows]


def fit_single_calibrator(
    p: np.ndarray, y: np.ndarray, method: str, sample_weight: np.ndarray | None = None
) -> tuple[str, Any]:
    """Fit a single calibrator on 1D probabilities vs binary labels.

    Args:
        p: 1D array of predicted probabilities.
        y: 1D array of binary labels.
        method: One of ``"beta"``, ``"sigmoid"``/``"platt"``, ``"isotonic"``,
            or ``"temperature"`` (``"auto"`` is handled at the estimator level).
        sample_weight: Sample weights, or None. Rows with weight 0 are ignored.

    Returns:
        Tuple of ``(method_name, fitted_model)``.
    """
    weight = None
    if sample_weight is not None:
        used = sample_weight > 0
        p, y, weight = p[used], y[used], sample_weight[used]
        weight = weight / weight.mean()

    if method == "beta" or method in _PLATT_ALIASES:
        # n rows say nothing about probabilities beyond about 1/n, and the
        # logit of an exact 0 or 1 (common for forests) is infinite
        eps = 1 / (len(p) + 2)
        kind = "beta" if method == "beta" else "platt"
        features = _calibration_features(kind, p, eps)
        coef, intercept = _fit_logistic(features, y, weight)
        if kind == "beta" and np.any(coef < 0):
            # Beta calibration needs both coefficients >= 0 to be monotonic
            keep = int(np.argmax(coef))
            kept, intercept = _fit_logistic(features[:, [keep]], y, weight)
            coef = np.zeros(2)
            coef[keep] = max(kept[0], 0.0)
        return (kind, (coef, intercept, eps))

    if method == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        cal.fit(p, y, sample_weight=weight)
        return ("isotonic", cal)

    if method == "temperature":
        p_clipped = np.clip(p, 1e-10, 1 - 1e-10)
        logits = np.log(p_clipped / (1 - p_clipped))

        def neg_log_likelihood(T):
            scaled = logits / T
            probs = 1 / (1 + np.exp(-scaled))
            probs = np.clip(probs, 1e-10, 1 - 1e-10)
            return -np.average(y * np.log(probs) + (1 - y) * np.log(1 - probs), weights=weight)

        result = minimize_scalar(neg_log_likelihood, bounds=(0.01, 10.0), method="bounded")
        return ("temperature", result.x)

    if method == "venn-abers":
        # Isotonic regression with the test point added as 0 and as 1, as a
        # table over all possible positions of the test point
        order = np.argsort(p, kind="stable")
        return (
            "venn-abers",
            venn_abers_table(
                np.asarray(p, dtype=float)[order],
                np.asarray(y, dtype=float)[order],
                None if weight is None else weight[order],
            ),
        )

    raise ValueError(
        f"Unknown calibration_method '{method}'. "
        "Supported: 'auto', 'beta', 'sigmoid', 'platt', 'isotonic', 'temperature', "
        "'venn-abers'."
    )


def apply_single_calibrator(calibrator: tuple[str, Any], p: np.ndarray) -> np.ndarray:
    """Apply a fitted single calibrator to 1D probabilities.

    Args:
        calibrator: Tuple of ``(method_name, fitted_model)``.
        p: 1D array of probabilities.

    Returns:
        1D array of calibrated probabilities.
    """
    method, cal = calibrator

    if method in ("beta", "platt"):
        if isinstance(cal, LogisticRegression):  # fitted by outofsample <= 1.1.0
            features = p.reshape(-1, 1) if method == "platt" else _beta_features(p, 1e-10)
            return cal.predict_proba(features)[:, 1]
        coef, intercept, eps = cal
        return expit(_calibration_features(method, p, eps) @ coef + intercept)

    if method == "isotonic":
        return cal.predict(p)

    if method == "temperature":
        T = cal  # cal is the temperature scalar
        p_clipped = np.clip(p, 1e-10, 1 - 1e-10)
        logits = np.log(p_clipped / (1 - p_clipped))
        scaled = logits / T
        return 1 / (1 + np.exp(-scaled))

    if method == "venn-abers":
        p0, p1 = venn_abers_interval(calibrator, p)
        # Log-loss-optimal point combination; always within [p0, p1]
        return p1 / np.clip(1 - p0 + p1, 1e-12, None)

    raise ValueError(f"Unknown calibrator method: {method}")
