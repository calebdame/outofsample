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

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from ._estimators import OOSClassifier
from ._routing import (
    migrate_fitted_state,
    subfold_splits,
    unit_codes,
)
from ._rows import Rows, predict_rows, route_rows, route_subfolds, subfold_maps
from ._sklearn import WrapperTagsMixin, merge_sample_weight
from ._validation import (
    reset_fitted_state,
    validate_target,
)

_PLATT_ALIASES = frozenset({"sigmoid", "platt"})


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
        scoring: Metrics to compute on OOS folds.
        calibration_method: Calibration algorithm. One of:
            - ``"beta"`` — Beta calibration: logistic regression without
              penalty on ``[log(s), -log(1-s)]``. 3 parameters.
            - ``"sigmoid"`` or ``"platt"`` (default) — Platt scaling:
              logistic regression without penalty on the log-odds of the
              score, with Platt's smoothed targets. 2 parameters.
            - ``"isotonic"`` — Isotonic regression. Non-parametric.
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
            calibration_method: ``"beta"``, ``"sigmoid"``/``"platt"``, or ``"isotonic"``.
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
        )
        self.oos_classifier_.fit(X, y_arr, ids=ids, **fit_params)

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

        # 3. Dispatch to calibration strategy
        if isinstance(self.calibration_cv, int):
            self._fit_cv_calibrate(
                oos_probs, oos_y, oos_w, oos_fold_indices, n_folds, is_binary, oos_ids, oos_groups
            )
        elif self.calibration_cv == "cross":
            self._fit_cross_calibrate(oos_probs, oos_y, oos_w, oos_fold_indices, n_folds, is_binary)
        elif self.calibration_cv == "hybrid":
            self._fit_cross_calibrate(oos_probs, oos_y, oos_w, oos_fold_indices, n_folds, is_binary)
            self._fit_cv_calibrate(
                oos_probs,
                oos_y,
                oos_w,
                oos_fold_indices,
                n_folds,
                is_binary,
                oos_ids,
                oos_groups,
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

        return self

    def _validate_params(self) -> None:
        """Validate constructor parameters (at fit time, per sklearn convention)."""
        cal_cv = self.calibration_cv
        is_int = isinstance(cal_cv, int) and not isinstance(cal_cv, bool)
        if not (is_int or cal_cv in ("cross", "hybrid")):
            raise ValueError(
                f"calibration_cv must be 'cross', 'hybrid', or an int >= 2, got {cal_cv!r}"
            )
        if is_int and int(cal_cv) < 2:
            raise ValueError(f"calibration_cv int must be >= 2, got {cal_cv}")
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
    ) -> None:
        """Cross-calibration: calibrator i trained on all folds except i.

        Args:
            oos_probs: OOS probability predictions in fold order.
            oos_y: True labels in fold order.
            oos_w: Sample weights in fold order, or None.
            oos_fold_indices: Fold index for each OOS prediction.
            n_folds: Number of folds.
            is_binary: Whether this is binary classification.
        """
        self.calibrators_ = []
        for fold_i in range(n_folds):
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
        oos_ids: np.ndarray,
        oos_groups: np.ndarray | None,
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
            oos_ids: ID of each OOS prediction.
            oos_groups: Group of each OOS prediction, or None.
            cv_cal: Number of sub-folds. If None, uses ``self.calibration_cv``.
        """
        if cv_cal is None:
            cv_cal = self.calibration_cv if isinstance(self.calibration_cv, int) else None
        if not isinstance(cv_cal, int) or cv_cal < 2:
            raise ValueError(f"calibration_cv must be >= 2, got {cv_cal}")

        # For each fold, build sub-fold calibrators
        # Store: per fold, a list of (calibrator, sub_fold_mask) pairs
        self._fold_cal_data_: list[list[tuple[Any, np.ndarray]]] = []
        # Map each OOS sample (by its position in the oos arrays) to its sub-fold calibrator
        self._oos_to_cal_: np.ndarray = np.empty(len(oos_probs), dtype=int)

        rng = np.random.RandomState(self.random_state)
        oos_units = unit_codes(oos_ids, oos_groups)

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
                self._oos_to_cal_[fold_indices] = 0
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
                self._oos_to_cal_[cal_test_pos] = sub_j

            self._fold_cal_data_.append(sub_fold_cals)

        self._calibration_mode_ = "cv_calibrate"

        # ID and group to (fold, sub_fold) maps for predict-time routing
        self._id_to_subfold_, self._group_to_subfold_ = subfold_maps(
            oos_ids,
            oos_groups,
            list(zip(oos_fold_indices.tolist(), self._oos_to_cal_.tolist(), strict=True)),
        )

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
        return self.classes_[np.argmax(probs, axis=1)]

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

        preds = self.predict(X, ids=ids)
        return accuracy_score(y, preds, sample_weight=sample_weight)

    # ------------------------------------------------------------------
    # Calibrator fitting and application
    # ------------------------------------------------------------------

    def _fit_calibrator(
        self, probs: np.ndarray, y: np.ndarray, w: np.ndarray | None, is_binary: bool
    ) -> Any:
        """Fit a calibrator on probability estimates.

        Args:
            probs: Raw probability estimates of shape ``(n, n_classes)``.
            y: True labels.
            w: Sample weights, or None.
            is_binary: Whether this is binary classification.

        Returns:
            Fitted calibrator (tuple for binary, list of tuples for multiclass).
        """
        method = self.calibration_method

        if is_binary:
            p = probs[:, 1] if probs.ndim == 2 else probs
            # Calibrators regress on 0/1; column 1 is the probability of classes_[1]
            y_binary = (y == self.classes_[1]).astype(int)
            return self._fit_single_calibrator(p, y_binary, method, w)
        else:
            if method == "venn-abers":
                raise ValueError(
                    "calibration_method='venn-abers' supports binary classification only"
                )
            calibrators = []
            for cls_idx in range(probs.shape[1]):
                p = probs[:, cls_idx]
                y_binary = (y == self.classes_[cls_idx]).astype(int)
                calibrators.append(self._fit_single_calibrator(p, y_binary, method, w))
            return calibrators

    def _fit_single_calibrator(
        self, p: np.ndarray, y: np.ndarray, method: str, w: np.ndarray | None = None
    ) -> tuple[str, Any]:
        """Fit a single calibrator on 1D probabilities vs binary labels.

        Args:
            p: 1D array of predicted probabilities.
            y: 1D array of binary labels.
            method: Calibration method name.
            w: Sample weights, or None.

        Returns:
            Tuple of ``(method_name, fitted_model)``.
        """
        if method == "auto":
            return self._fit_auto_calibrator(p, y, w)
        return fit_single_calibrator(p, y, method, w)

    def _fit_auto_calibrator(
        self, p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
    ) -> tuple[str, Any]:
        """Pick the calibration method with the best cross-validated Brier score.

        Selection uses a small stratified K-fold CV over the calibration data.
        In-sample selection would nearly always favor isotonic (the most
        flexible method) even when a 1-3 parameter method generalizes better.
        The winning method is refit on all data. Falls back to in-sample
        selection when the data is too small to split.

        Args:
            p: 1D array of predicted probabilities.
            y: 1D array of binary labels.

        Returns:
            Tuple of ``(method_name, fitted_model)`` for the best method.
        """
        from sklearn.model_selection import StratifiedKFold

        candidates = ["platt", "beta", "isotonic", "temperature"]

        n_pos = int(np.sum(y == 1))
        n_neg = len(y) - n_pos
        n_splits = min(3, n_pos, n_neg)

        best_brier = np.inf
        best_method = None

        if n_splits >= 2:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            )
            splits = list(splitter.split(p.reshape(-1, 1), y))
            for candidate in candidates:
                try:
                    briers = []
                    for train_idx, test_idx in splits:
                        cal = self._fit_single_calibrator(
                            p[train_idx], y[train_idx], candidate, _take(w, train_idx)
                        )
                        cal_probs = self._apply_single_calibrator(cal, p[test_idx])
                        briers.append(_brier(y[test_idx], cal_probs, _take(w, test_idx)))
                    brier = float(np.mean(briers))
                except Exception:
                    continue
                if brier < best_brier:
                    best_brier = brier
                    best_method = candidate
        else:
            # Too few samples per class to cross-validate — in-sample fallback
            for candidate in candidates:
                try:
                    cal = self._fit_single_calibrator(p, y, candidate, w)
                    brier = _brier(y, self._apply_single_calibrator(cal, p), w)
                except Exception:
                    continue
                if brier < best_brier:
                    best_brier = brier
                    best_method = candidate

        if best_method is None:
            best_method = "platt"

        if not hasattr(self, "best_calibration_method_"):
            self.best_calibration_method_ = best_method

        # Refit the winning method on all calibration data
        return self._fit_single_calibrator(p, y, best_method, w)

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
            cal_p = self._apply_single_calibrator(calibrator, p)
            return np.column_stack([1 - cal_p, cal_p])
        else:
            cal_probs = np.empty_like(probs)
            for cls_idx, cal in enumerate(calibrator):
                cal_probs[:, cls_idx] = self._apply_single_calibrator(cal, probs[:, cls_idx])
            row_sums = cal_probs.sum(axis=1, keepdims=True)
            row_sums = np.maximum(row_sums, 1e-10)
            return cal_probs / row_sums

    def _apply_single_calibrator(self, calibrator: tuple[str, Any], p: np.ndarray) -> np.ndarray:
        """Apply a single calibrator to 1D probabilities.

        Args:
            calibrator: Tuple of ``(method_name, fitted_model)``.
            p: 1D array of probabilities.

        Returns:
            1D array of calibrated probabilities.
        """
        return apply_single_calibrator(calibrator, p)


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


def _brier(y: np.ndarray, prob: np.ndarray, weight: np.ndarray | None) -> float:
    return float(np.average((prob - y) ** 2, weights=weight))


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
        # The calibrator is the calibration data itself, sorted by score;
        # prediction refits isotonic with the test point forced to 0 and 1
        order = np.argsort(p, kind="stable")
        data = (np.asarray(p, dtype=float)[order], np.asarray(y, dtype=float)[order])
        return ("venn-abers", data if weight is None else (*data, weight[order]))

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


def venn_abers_interval(
    calibrator: tuple[str, Any], p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Venn-ABERS probability interval [p0, p1] for each test score.

    For a test score t, ``p0`` (``p1``) is the value at t of the isotonic
    regression fitted on the calibration pairs plus (t, 0) (plus (t, 1)).
    The pair brackets the calibrated probability without a symmetry
    assumption.

    Instead of refitting an isotonic regression per test score, the values
    are read off the cumulative sum diagram (CSD) of the calibration data
    (Vovk, Petej & Fedorova, 2015): the isotonic value at the added point
    is the slope of the bridge between the lower convex hull of the CSD
    prefix left of t and the hull of the suffix right of t shifted by the
    added point, ``max_p min_q slope(p, q + (1, label))``. Both hull
    families are built once in O(n); each test score is then answered with
    nested binary-lifting searches over the hulls, vectorized across test
    scores — O(n log n + U log^2 n) overall versus O(U * n log n) for
    refitting. Calibration ties are pooled like ``IsotonicRegression``
    (a test score within its tie tolerance of a calibration score joins
    that score's block), so the result matches the refitting definition
    up to floating-point rounding.

    Args:
        calibrator: ``("venn-abers", (sorted_scores, sorted_labels))``, with
            the sample weights as third array if there were any.
        p: 1D array of raw probabilities to calibrate.

    Returns:
        Tuple ``(p0, p1)`` of arrays aligned with ``p``.
    """
    _method, (cal_scores, cal_labels, *cal_weights) = calibrator
    cal_scores = np.asarray(cal_scores, dtype=float)
    cal_labels = np.asarray(cal_labels, dtype=float)
    p = np.asarray(p, dtype=float)

    # Pool calibration ties into blocks exactly like IsotonicRegression's
    # _make_unique: a new block starts once a score is >= eps above the
    # current block's first score
    xs, weights, sums = _pool_ties(cal_scores, cal_labels, *cal_weights)
    # Cumulative sum diagram C_0..C_m: (cumulative weight, cumulative label sum)
    cum_w = np.concatenate([[0.0], np.cumsum(weights)])
    cum_y = np.concatenate([[0.0], np.cumsum(sums)])
    prv_jumps = _jump_table(_hull_links(cum_w, cum_y, reverse=False))
    nxt_jumps = _jump_table(_hull_links(cum_w, cum_y, reverse=True))

    # Position of each test score: CSD prefix C_0..C_left lies left of it,
    # the suffix C_right..C_m right of it (a tie merges with its block)
    pos = np.searchsorted(xs, p, side="left")
    tie_prev = np.zeros(len(p), dtype=bool)
    has_prev = pos > 0
    tie_prev[has_prev] = (p[has_prev] - xs[pos[has_prev] - 1]) < _VA_TIE_EPS
    tie_next = np.zeros(len(p), dtype=bool)
    has_next = pos < len(xs)
    tie_next[has_next] = (xs[pos[has_next]] - p[has_next]) < _VA_TIE_EPS
    left = np.where(tie_prev, pos - 1, pos)
    right = np.where(tie_prev | tie_next, left + 1, left)

    p0 = _va_bridge_slope(cum_w, cum_y, left, right, 0.0, prv_jumps, nxt_jumps)
    p1 = _va_bridge_slope(cum_w, cum_y, left, right, 1.0, prv_jumps, nxt_jumps)
    # Numerical safety: theory gives p0 <= p1
    return np.minimum(p0, p1), np.maximum(p0, p1)


# IsotonicRegression treats X values closer than this as ties
_VA_TIE_EPS = float(np.finfo(np.float64).resolution)


def _pool_ties(
    scores: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool sorted scores into tie blocks: (block score, weight, label sum)."""
    n = len(scores)
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    # Run starts depend on the first score of the current run, so this is a
    # sequential scan; with exact ties only it reduces to np.unique
    starts = [0]
    current = scores[0]
    for j, x in enumerate(scores.tolist()):
        if x - current >= _VA_TIE_EPS:
            starts.append(j)
            current = x
    start_idx = np.asarray(starts, dtype=np.intp)
    if sample_weight is not None:
        weights = np.add.reduceat(sample_weight, start_idx)
        return scores[start_idx], weights, np.add.reduceat(labels * sample_weight, start_idx)
    weights = np.diff(np.append(start_idx, n)).astype(float)
    return scores[start_idx], weights, np.add.reduceat(labels, start_idx)


def _hull_links(cum_w: np.ndarray, cum_y: np.ndarray, *, reverse: bool) -> np.ndarray:
    """Lower convex hull links of every CSD prefix (or suffix).

    Built with one monotone-chain pass. Forward (``reverse=False``), the
    hull of the prefix ending at ``i`` is ``i, link[i], link[link[i]], ...``
    down to 0; reversed, the hull of the suffix starting at ``i`` is
    ``i, link[i], ...`` up to the last point. End points link to themselves.
    """
    n_points = len(cum_w)
    link = np.empty(n_points, dtype=np.intp)
    w, y = cum_w.tolist(), cum_y.tolist()
    stack: list[int] = []
    for i in range(n_points - 1, -1, -1) if reverse else range(n_points):
        while len(stack) >= 2:
            b, c = stack[-1], stack[-2]
            # x order is (lo, b, hi); drop b unless strictly below lo -> hi
            lo, hi = (i, c) if reverse else (c, i)
            if (w[b] - w[lo]) * (y[hi] - y[lo]) - (y[b] - y[lo]) * (w[hi] - w[lo]) <= 0:
                stack.pop()
            else:
                break
        link[i] = stack[-1] if stack else i
        stack.append(i)
    return link


def _jump_table(link: np.ndarray) -> list[np.ndarray]:
    """Binary-lifting table: ``table[k][i]`` follows ``link`` 2**k times from i."""
    table = [link]
    while (1 << len(table)) < len(link):
        table.append(table[-1][table[-1]])
    return table


def _va_tangent(
    cum_w: np.ndarray,
    cum_y: np.ndarray,
    p: np.ndarray,
    right: np.ndarray,
    label: float,
    nxt_jumps: list[np.ndarray],
) -> np.ndarray:
    """Smallest slope from C_p to the suffix hull from ``right`` shifted by (1, label).

    Along a convex chain the slope from an outside point to the chain's
    vertices first decreases, then increases, so the minimizing vertex is
    found by binary lifting on "the next vertex still lowers the slope".
    """
    nxt = nxt_jumps[0]
    px, py = cum_w[p], cum_y[p]

    def slope(q: np.ndarray) -> np.ndarray:
        return (cum_y[q] + label - py) / (cum_w[q] + 1.0 - px)

    def improves(q: np.ndarray) -> np.ndarray:
        return slope(nxt[q]) < slope(q)

    q = right.copy()
    move = improves(q)
    for jump in reversed(nxt_jumps):
        candidate = jump[q]
        q = np.where(move & improves(candidate), candidate, q)
    q = np.where(move, nxt[q], q)
    return slope(q)


def _va_bridge_slope(
    cum_w: np.ndarray,
    cum_y: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    label: float,
    prv_jumps: list[np.ndarray],
    nxt_jumps: list[np.ndarray],
) -> np.ndarray:
    """Isotonic value at an added (t, label): ``max_p min_q slope(C_p, C_q + (1, label))``.

    ``p`` ranges over the prefix hull ending at ``left`` and ``q`` over the
    suffix hull starting at ``right``. The maximizing ``p`` is the left end
    of the bridge between the two hulls: walking the prefix hull leftwards
    from ``left``, it is the first vertex whose incoming hull edge is no
    steeper than its own tangent slope to the suffix hull (all vertices
    further left satisfy this too), found by binary lifting.
    """
    prv = prv_jumps[0]

    def bridge_reached(p: np.ndarray, rgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tangent = _va_tangent(cum_w, cum_y, p, rgt, label, nxt_jumps)
        prev = prv[p]
        first = prev == p
        run = np.where(first, 1.0, cum_w[p] - cum_w[prev])
        edge = np.where(first, -np.inf, (cum_y[p] - cum_y[prev]) / run)
        return edge <= tangent, tangent

    reached, value = bridge_reached(left, right)
    if not reached.all():
        idx = np.flatnonzero(~reached)
        p, rgt = left[idx], right[idx]
        for jump in reversed(prv_jumps):
            candidate = jump[p]
            p = np.where(~bridge_reached(candidate, rgt)[0], candidate, p)
        value[idx] = _va_tangent(cum_w, cum_y, prv[p], rgt, label, nxt_jumps)
    return value
