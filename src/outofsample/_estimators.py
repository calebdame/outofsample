"""Core out-of-sample estimator classes.

Provides ``OOSClassifier``, ``OOSRegressor``, and the ``OOSModel``
factory function for building K-fold OOS wrappers around any
scikit-learn-compatible estimator.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    RegressorMixin,
    clone,
    is_classifier,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from ._metrics import compute_fold_metrics, resolve_scoring
from ._prediction import align_proba, dispatch_predict
from ._refresh import record_refresh_state, refresh_impl, row_fingerprints
from ._routing import (
    has_duplicate_ids,
    id_keys,
    ids_as_groups,
    migrate_fitted_state,
    split_units,
)
from ._validation import (
    check_id_kind,
    extract_ids_and_features,
    id_kind,
    reset_fitted_state,
    slice_fit_params,
    string_feature_names,
    training_id_kind,
    validate_target,
)


def _group_kfold(n_splits: int, random_state: int | None) -> GroupKFold:
    """Build a GroupKFold, shuffling when supported (sklearn >= 1.6)."""
    if "shuffle" in inspect.signature(GroupKFold.__init__).parameters:
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return GroupKFold(n_splits=n_splits)


def split_groups_message(n_split: int) -> str:
    """Explain that the CV splitter ignores ``group_col``."""
    return (
        f"{n_split} groups of group_col have rows in both the training and the held-out "
        "part of a fold: the CV splitter ignores the groups, so rows are scored by models "
        "that saw their group. Use an integer cv (groups are then kept together) or a "
        "group-aware splitter such as GroupKFold."
    )


class _OOSBase(BaseEstimator):
    """Private base implementing the K-fold out-of-sample pattern.

    Trains ``cv`` clones of the base estimator, tracks which fold scored
    each record, and ensures every record is predicted by a model that
    never saw it during training. A general model trained on all data
    handles unseen IDs.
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
        group_col: str | None = None,
        strict: bool = True,
    ) -> None:
        """Initialize the OOS base estimator.

        Args:
            estimator: Any sklearn-compatible estimator with fit/predict.
            id_col: Column name, positional index, or None for row indices.
                Used for prediction routing (mapping each sample to its
                fold model at predict time).
            cv: Number of folds or an sklearn CV splitter instance.
            random_state: Seed for the internal fold splitter.
            stratified: Use StratifiedKFold for classification targets
                (or StratifiedGroupKFold when group_col is set).
            verbose: 0 = silent, 1 = progress bar (requires tqdm).
            scoring: Metrics to compute: a metric name, a list of names, a dict
                mapping display names to names or to metric functions
                ``f(y_true, y_pred) -> float``, or None for defaults. sklearn
                scorer objects (``(estimator, X, y)`` signature) are rejected.
            group_col: Column name for group-aware fold splitting. When set,
                all rows sharing a ``group_col`` value are placed in the same
                fold, preventing information leakage between correlated
                observations (e.g., multiple rows per customer, repeated
                measurements over time, or data from the same session/build).
                Uses GroupKFold or StratifiedGroupKFold depending on
                ``stratified``. If None, grouping is auto-detected from
                duplicate values in ``id_col``.
            strict: If True (default), conditions that would silently produce
                in-sample predictions or drop requested metrics raise a
                ``ValueError``: a CV splitter that never holds some rows out
                or splits duplicate IDs or groups across folds, prediction IDs whose
                type differs from the training IDs, unknown metric names,
                and supervised transformer steps in ``OOSPipeline``. If
                False, these conditions only emit a ``UserWarning``.
        """
        self.estimator = estimator
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.stratified = stratified
        self.verbose = verbose
        self.scoring = scoring
        self.group_col = group_col
        self.strict = strict

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "general_model_")

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        migrate_fitted_state(self)

    def _integrity_issue(self, message: str) -> None:
        """Raise (strict) or warn about a broken out-of-sample guarantee."""
        if self.strict:
            raise ValueError(message + " Pass strict=False to downgrade this to a warning.")
        warnings.warn(message, UserWarning, stacklevel=4)

    def _get_splitter(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        ids: np.ndarray,
        groups: np.ndarray | None,
    ) -> tuple[Any, np.ndarray | None]:
        """Determine the CV splitter strategy.

        Priority:
        1. Explicit ``group_col`` → GroupKFold or StratifiedGroupKFold
        2. Duplicate IDs auto-detected → GroupKFold (with warning)
        3. Classification + stratified → StratifiedKFold
        4. Default → KFold

        Args:
            X: Feature matrix.
            y: Target array.
            ids: 1-D array of sample identifiers.
            groups: 1-D array of group labels (from group_col), or None.

        Returns:
            A tuple of ``(splitter, groups_array)`` where groups_array is
            the array to pass to ``splitter.split(..., groups=)``, or None.
        """
        if not isinstance(self.cv, int):
            # Custom splitter — use as-is, pass groups if available
            return self.cv, groups

        use_groups = groups is not None
        n_splits = self.cv

        def _stratifiable() -> bool:
            # Stratify only for classifiers with a modest number of 1-D labels
            if not (self.stratified and is_classifier(self.estimator)) or y.ndim > 1:
                return False
            return 2 <= len(np.unique(y)) <= 100

        # Explicit group_col → use group-aware splitter
        if use_groups:
            if _stratifiable():
                return StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=self.random_state
                ), groups
            return _group_kfold(n_splits, self.random_state), groups

        # Auto-detect duplicate IDs → GroupKFold
        if has_duplicate_ids(ids):
            warnings.warn(
                "Duplicate IDs detected. Using GroupKFold to keep duplicates "
                "in the same fold. Set group_col explicitly to suppress this "
                "warning and enable StratifiedGroupKFold.",
                UserWarning,
                stacklevel=3,
            )
            return _group_kfold(n_splits, self.random_state), ids_as_groups(ids)

        # No groups — standard splitting
        if _stratifiable():
            return StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            ), None
        return KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state), None

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        _fold_features: list[tuple[Any, Any]] | None = None,
        **fit_params: Any,
    ):
        """Shared fit implementation for classifier and regressor.

        Args:
            X: Training data, optionally containing the ID column.
            y: Target values.
            ids: Explicit ID array when X does not contain an ID column.
            _fold_features: Private hook for nested cross-fitting
                (``OOSPipeline``): one ``(X_train, X_oos)`` pair of feature
                frames per fold, in the row order of the fold's
                ``train_idx`` / ``oos_idx``. Fold model ``k`` is trained on
                and scores these instead of slices of ``X``; the general
                model is still trained on ``X``.
            **fit_params: Passed through to the underlying estimator's fit.

        Returns:
            self
        """
        reset_fitted_state(self)
        # Validate and extract IDs
        X_features, id_array, _ = extract_ids_and_features(X, self.id_col, ids=ids)
        y_arr = validate_target(y)

        if len(X_features) != len(y_arr):
            raise ValueError(
                f"X and y must have the same length, got {len(X_features)} and {len(y_arr)}"
            )
        self._id_kind_ = training_id_kind(id_array, strict=self.strict)

        # Extract group column if specified
        groups = None
        if self.group_col is not None:
            if isinstance(X_features, pd.DataFrame) and self.group_col in X_features.columns:
                groups = X_features[self.group_col].to_numpy()
                X_features = X_features.drop(columns=[self.group_col])
            elif isinstance(X, pd.DataFrame) and self.group_col in X.columns:
                groups = X[self.group_col].to_numpy()
            else:
                raise ValueError(
                    f"group_col '{self.group_col}' not found in X. "
                    "group_col must be a column name in the input DataFrame."
                )

        # Store feature metadata
        self.n_features_in_ = X_features.shape[1]
        feature_names = string_feature_names(X_features)
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        # Determine splitter
        splitter, split_groups = self._get_splitter(X_features, y_arr, id_array, groups)
        self.cv_strategy_ = splitter

        # Determine task type
        is_clf = is_classifier(self.estimator)

        # Set classes_ for classifiers
        if is_clf:
            self.classes_ = np.unique(y_arr)

        # Resolve scoring once for all folds
        resolved_scoring = resolve_scoring(self.scoring, is_clf, strict=self.strict)
        # Full label set for fold metrics (single-output classification only)
        metric_classes = self.classes_ if is_clf and y_arr.ndim == 1 else None

        # X_features is always a DataFrame (extract_ids_and_features converts);
        # slicing it directly preserves feature names and avoids a full copy
        n_samples = len(X_features)

        # Prepare iteration
        if split_groups is not None:
            iterator = splitter.split(X_features, y_arr, groups=split_groups)
        else:
            iterator = splitter.split(X_features, y_arr)

        if self.verbose >= 1:
            try:
                from tqdm import tqdm

                total = splitter.get_n_splits(X_features, y_arr)
                iterator = tqdm(iterator, total=total, desc="Training folds")
            except ImportError:
                pass

        # Train fold models
        self.models_ = []
        self.id_to_fold_ = {}
        self.oos_ids_ = []
        self.oos_index_ = []
        self.train_ids_ = []

        per_fold_metrics: list[dict[str, Any]] = []
        all_true: list[np.ndarray] = []
        all_pred: list[np.ndarray] = []
        all_prob: list[np.ndarray] = []
        train_indices: list[np.ndarray] = []

        for fold, (train_idx, oos_idx) in enumerate(iterator):
            train_indices.append(np.asarray(train_idx))
            model = clone(self.estimator)
            if _fold_features is not None:
                # Nested cross-fitting: fold-specific features, labelled like X
                X_train, X_oos = (
                    pd.DataFrame(np.asarray(f), columns=X_features.columns)
                    for f in _fold_features[fold]
                )
            else:
                # Use DataFrame slicing to preserve feature names for estimators that care
                X_train = X_features.iloc[train_idx]
                X_oos = X_features.iloc[oos_idx]
            # Per-sample fit params (e.g. sample_weight) are sliced to the fold
            fold_fit_params = slice_fit_params(fit_params, n_samples, train_idx)
            model.fit(X_train, y_arr[train_idx], **fold_fit_params)
            self.models_.append(model)

            fold_train_ids = id_array[train_idx]
            fold_oos_ids = id_array[oos_idx]
            self.train_ids_.append(fold_train_ids)
            self.oos_ids_.append(fold_oos_ids)
            self.oos_index_.append(oos_idx)

            self.id_to_fold_.update(dict.fromkeys(id_keys(fold_oos_ids), fold))

            # OOS predictions for metrics (use same format model was trained on)
            oos_y = y_arr[oos_idx]
            preds = model.predict(X_oos)

            prob_preds = None
            if is_clf and hasattr(model, "predict_proba"):
                prob_preds = model.predict_proba(X_oos)
                # Fold models trained on splits missing a rare class output
                # fewer columns — align to the full class set
                if not isinstance(prob_preds, list) and hasattr(model, "classes_"):
                    prob_preds = align_proba(prob_preds, model.classes_, self.classes_)

            per_fold_metrics.append(
                compute_fold_metrics(
                    oos_y, preds, prob_preds, is_clf, resolved_scoring, classes=metric_classes
                )
            )
            all_true.append(oos_y)
            all_pred.append(preds)
            if prob_preds is not None:
                all_prob.append(prob_preds)

        oos_complete = self._check_oos_integrity(n_samples, groups, train_indices)
        record_refresh_state(
            self,
            row_fingerprints(X_features, id_array, groups, y_arr, fit_params),
            train_indices,
            n_samples,
            groups,
            oos_complete,
        )

        # Warn about small folds (affects calibration/interval reliability)
        _MIN_FOLD_SIZE = 20
        fold_sizes = [len(oos) for oos in self.oos_ids_]
        small_folds = [i for i, s in enumerate(fold_sizes) if s < _MIN_FOLD_SIZE]
        if small_folds:
            warnings.warn(
                f"Folds {small_folds} have fewer than {_MIN_FOLD_SIZE} OOS samples "
                f"(sizes: {[fold_sizes[i] for i in small_folds]}). "
                "Calibration and conformal intervals may be unreliable for these folds. "
                "Consider using fewer folds (lower cv) or cross-calibration mode.",
                UserWarning,
                stacklevel=2,
            )

        # Train general model on all data
        self.general_model_ = clone(self.estimator)
        self.general_model_.fit(X_features, y_arr, **fit_params)

        # Compute overall metrics
        overall_metrics: dict[str, float] = {}
        if all_true:
            y_true_all = np.concatenate(all_true)
            y_pred_all = np.concatenate(all_pred)
            y_prob_all = np.vstack(all_prob) if all_prob else None
            overall_metrics = compute_fold_metrics(
                y_true_all, y_pred_all, y_prob_all, is_clf, resolved_scoring, classes=metric_classes
            )

        self.cv_results_ = {
            "overall": overall_metrics,
            "folds": per_fold_metrics,
        }

        # Store raw fold results for lazy OOS prediction retrieval
        self._oos_raw_preds_ = all_pred
        self._oos_raw_probs_ = all_prob if all_prob else None

        return self

    def _check_oos_integrity(
        self,
        n_samples: int,
        groups: np.ndarray | None,
        train_indices: list[np.ndarray],
    ) -> bool:
        """Warn when the fold structure cannot guarantee out-of-sample routing.

        The built-in integer-``cv`` splitters always hold every row out
        exactly once and keep duplicate IDs and groups together, so the check
        only runs when a custom splitter is used or some IDs are duplicated
        or never held out. Three failure modes are detected:

        - Rows never held out (e.g. ``TimeSeriesSplit``): their IDs are
          unknown to ``id_to_fold_``, so ``predict`` routes them to the
          general model, which was trained on them.
        - IDs routed to a fold model that trained on a row with the same ID
          (duplicate IDs split across folds by a splitter that ignores
          them): their predictions are in-sample.
        - Groups (``group_col``) with rows on both sides of a fold: the fold
          model has seen rows of the group it scores.

        Args:
            n_samples: Number of training rows.
            groups: Group of every row, or None without ``group_col``.
            train_indices: Training row numbers of every fold.

        Returns:
            True if no issue was found (always the case under ``strict=True``,
            which raises instead).
        """
        if isinstance(self.cv, int) and len(self.id_to_fold_) == n_samples:
            return True
        clean = True

        n_held_out = len(np.unique(np.concatenate(self.oos_index_))) if self.oos_index_ else 0
        if n_held_out < n_samples:
            clean = False
            self._integrity_issue(
                f"{n_samples - n_held_out} of {n_samples} training rows are never held "
                "out by the CV splitter. predict() routes their IDs to the general "
                "model, which was trained on them, so those predictions are in-sample."
            )

        ids_by_fold: dict[int, list[Any]] = {}
        for id_, fold in self.id_to_fold_.items():
            ids_by_fold.setdefault(fold, []).append(id_)
        n_leaky = 0
        for fold, routed_ids in ids_by_fold.items():
            train_set = set(id_keys(self.train_ids_[fold]))
            n_leaky += sum(id_ in train_set for id_ in routed_ids)
        if n_leaky:
            clean = False
            self._integrity_issue(
                f"{n_leaky} IDs are routed to a fold model that was trained on a row "
                "with the same ID: the CV splitter placed duplicate IDs in different "
                "folds. Their predictions are not out-of-sample. Use group_col, an "
                "integer cv (duplicate IDs are then grouped automatically), or a "
                "group-aware splitter."
            )

        if groups is not None:
            n_split = len(split_units(groups, zip(train_indices, self.oos_index_, strict=True)))
            if n_split:
                clean = False
                self._integrity_issue(split_groups_message(n_split))
        return clean

    def _refresh_outputs(
        self, X_features: pd.DataFrame, y_arr: np.ndarray | None, fold_rows: list[np.ndarray]
    ) -> None:
        """Recompute ``cv_results_`` and the stored OOS predictions after ``refresh``.

        Every row is scored by its routed fold model (inference only).
        """
        assert y_arr is not None
        is_clf = is_classifier(self.estimator)
        resolved_scoring = resolve_scoring(self.scoring, is_clf, strict=self.strict)
        metric_classes = self.classes_ if is_clf and y_arr.ndim == 1 else None
        per_fold: list[dict[str, Any]] = []
        all_true, all_pred, all_prob = [], [], []
        for model, rows in zip(self.models_, fold_rows, strict=True):
            if len(rows) == 0:
                per_fold.append({})
                all_pred.append(np.empty((0, *y_arr.shape[1:]), dtype=y_arr.dtype))
                continue
            X_oos = X_features.iloc[rows]
            preds = model.predict(X_oos)
            prob = None
            if is_clf and hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_oos)
                if not isinstance(prob, list) and hasattr(model, "classes_"):
                    prob = align_proba(prob, model.classes_, self.classes_)
            per_fold.append(
                compute_fold_metrics(
                    y_arr[rows], preds, prob, is_clf, resolved_scoring, classes=metric_classes
                )
            )
            all_true.append(y_arr[rows])
            all_pred.append(preds)
            if prob is not None:
                all_prob.append(prob)
        overall: dict[str, float] = {}
        if all_true:
            overall = compute_fold_metrics(
                np.concatenate(all_true),
                np.concatenate([p for p in all_pred if len(p)]),
                np.vstack(all_prob) if all_prob else None,
                is_clf,
                resolved_scoring,
                classes=metric_classes,
            )
        self.cv_results_ = {"overall": overall, "folds": per_fold}
        self._oos_raw_preds_ = all_pred
        if all_prob and any(len(r) == 0 for r in fold_rows):
            # Keep one block per fold so blocks line up with the fold indices
            n_cls = all_prob[0].shape[1]
            it = iter(all_prob)
            all_prob = [np.empty((0, n_cls)) if len(rows) == 0 else next(it) for rows in fold_rows]
        self._oos_raw_probs_ = all_prob if all_prob else None

    def refresh(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        strategy: str = "append",
        **fit_params: Any,
    ):
        """Add new rows and IDs without retraining every fold model.

        ``X``/``y`` must be the **full updated training set** (previous rows
        plus new ones): the package does not cache training data, and the
        models that are retrained need all of their training rows. IDs (or
        groups, with ``group_col``) seen before keep their fold, so the
        out-of-sample guarantee is preserved: no row is ever routed to a
        model that trained on its ID or group.

        Strategies:

        - ``"append"`` (default, cheapest): new IDs form one new fold whose
          model is the previous general model, which never saw them; only the
          general model is retrained (once, on all rows). Existing fold
          models are not updated with the new data.
        - ``"assign"``: new IDs are placed in existing folds by a stable hash
          of the ID (or group), identical in every process and independent of
          ``random_state``. Every fold model whose training rows changed is
          retrained, plus the general model. Fold models whose training rows
          are unchanged (detected via row fingerprints stored at ``fit``)
          are kept.

        A refresh with unchanged data is a no-op. ``cv_results_`` and
        ``get_oos_predictions()`` are recomputed on the refreshed data by
        scoring every row with its routed fold model. Details of what
        happened are stored in ``refresh_info_``.

        Args:
            X: Full updated training data, with the same feature columns as
                ``fit``.
            y: Full updated target.
            ids: Explicit ID array when X does not contain an ID column.
            strategy: ``"append"`` or ``"assign"``.
            **fit_params: Passed to the underlying estimator's ``fit`` (per-
                sample arrays such as ``sample_weight`` are sliced per fold).

        Returns:
            self

        Raises:
            ValueError: If the model cannot be refreshed safely (loaded from a
                file written before refresh support, or fitted with a partial
                or leaky custom splitter), the feature columns differ from
                ``fit``, or a known ID/group would have to change fold.
        """
        return refresh_impl(self, X, y, ids=ids, strategy=strategy, fit_params=fit_params)

    def _training_id_kind(self) -> str:
        """``id_kind`` of the training IDs (derived from id_to_fold_ for old artifacts)."""
        if not hasattr(self, "_id_kind_"):
            self._id_kind_ = id_kind(list(self.id_to_fold_.keys()))
        return self._id_kind_

    def _check_predict_ids(self, id_array: np.ndarray) -> None:
        """Raise (strict) or warn when prediction IDs cannot match training IDs."""
        if self.id_to_fold_:
            check_id_kind(self._training_id_kind(), id_array, strict=getattr(self, "strict", True))

    def _extract_predict_features(self, X: Any, ids: Any | None = None):
        """Extract features and IDs for prediction, stripping group_col."""
        X_features, id_array, _ = extract_ids_and_features(X, self.id_col, ids=ids)
        self._check_predict_ids(id_array)
        if (
            self.group_col is not None
            and isinstance(X_features, pd.DataFrame)
            and self.group_col in X_features.columns
        ):
            X_features = X_features.drop(columns=[self.group_col])
        return X_features, id_array

    def _predict_impl(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Shared predict implementation."""
        check_is_fitted(self)
        X_features, id_array = self._extract_predict_features(X, ids)
        routing: dict[str, Any] = {}
        result = dispatch_predict(
            self.models_,
            self.general_model_,
            X_features,
            self.id_to_fold_,
            id_array,
            "predict",
            routing=routing,
        )
        self.last_routing_ = routing
        return result

    def _predict_proba_impl(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Shared predict_proba implementation."""
        check_is_fitted(self)
        if not hasattr(self.general_model_, "predict_proba"):
            raise AttributeError(
                f"The underlying estimator {type(self.estimator).__name__} "
                "does not implement predict_proba"
            )
        X_features, id_array = self._extract_predict_features(X, ids)
        routing: dict[str, Any] = {}
        result = dispatch_predict(
            self.models_,
            self.general_model_,
            X_features,
            self.id_to_fold_,
            id_array,
            "predict_proba",
            classes=getattr(self, "classes_", None),
            routing=routing,
        )
        self.last_routing_ = routing
        return result

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return feature names seen during ``fit``.

        Like scikit-learn, models fitted on data without string column
        names (e.g. a numpy array) get generated names ``x0, x1, ...``.

        Args:
            input_features: Ignored. Present for sklearn API compatibility.

        Returns:
            Object array of feature name strings.
        """
        check_is_fitted(self)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

    def get_fold_info(self, fold_idx: int) -> tuple[Any, np.ndarray, np.ndarray]:
        """Return model, OOS IDs, and OOS indices for a specific fold.

        Args:
            fold_idx: Zero-based fold index.

        Returns:
            A tuple of ``(fold_model, oos_ids, oos_indices)``.

        Raises:
            IndexError: If fold_idx is out of range.
        """
        check_is_fitted(self)
        if fold_idx < 0 or fold_idx >= len(self.models_):
            raise IndexError(f"fold_idx {fold_idx} out of range for {len(self.models_)} folds")
        return (
            self.models_[fold_idx],
            self.oos_ids_[fold_idx],
            self.oos_index_[fold_idx],
        )

    # ------------------------------------------------------------------
    # Passthrough properties for common estimator attributes
    # ------------------------------------------------------------------

    @property
    def feature_importances_(self) -> np.ndarray:
        """Feature importances from the general model (tree-based estimators)."""
        check_is_fitted(self)
        return self.general_model_.feature_importances_

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients from the general model (linear estimators)."""
        check_is_fitted(self)
        return self.general_model_.coef_

    @property
    def intercept_(self) -> np.ndarray:
        """Intercept from the general model (linear estimators)."""
        check_is_fitted(self)
        return self.general_model_.intercept_

    # ------------------------------------------------------------------
    # Additional sklearn-compatible methods
    # ------------------------------------------------------------------

    def _decision_function_impl(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Shared decision_function for SVMs and linear models."""
        check_is_fitted(self)
        if not hasattr(self.general_model_, "decision_function"):
            raise AttributeError(
                f"The underlying estimator {type(self.estimator).__name__} "
                "does not implement decision_function"
            )
        X_features, id_array = self._extract_predict_features(X, ids)
        routing: dict[str, Any] = {}
        result = dispatch_predict(
            self.models_,
            self.general_model_,
            X_features,
            self.id_to_fold_,
            id_array,
            "decision_function",
            routing=routing,
        )
        self.last_routing_ = routing
        return result

    def get_oos_predictions(self) -> dict[str, np.ndarray]:
        """Return the out-of-sample predictions generated during ``fit()``.

        These are the actual out-of-sample predictions — each sample was predicted
        by the fold model that never saw it. Only available immediately after
        ``fit()``; not persisted across ``save_model``/``load_model``.

        Returns:
            Dict with keys ``"ids"``, ``"predictions"``, ``"fold_indices"``,
            and optionally ``"probabilities"``.

        Raises:
            ValueError: If called on a loaded model (predictions not persisted).
        """
        check_is_fitted(self)
        if not hasattr(self, "_oos_raw_preds_"):
            raise ValueError(
                "OOS predictions are only available immediately after fit(). "
                "They are not persisted across save/load."
            )
        fold_lengths = [len(self.oos_ids_[i]) for i in range(len(self.models_))]
        result = {
            "ids": np.concatenate(self.oos_ids_),
            "predictions": np.concatenate(self._oos_raw_preds_),
            "fold_indices": np.repeat(np.arange(len(self.models_)), fold_lengths),
        }
        if self._oos_raw_probs_ is not None:
            result["probabilities"] = np.vstack(self._oos_raw_probs_)
        return result


class OOSClassifier(ClassifierMixin, MetaEstimatorMixin, _OOSBase):
    """K-fold out-of-sample wrapper for classifiers.

    Trains ``cv`` clones of the base estimator, ensures every record is
    predicted by a model that never saw it during training, and falls back
    to a general model for unseen IDs.

    Parameters
    ----------
    estimator : estimator
        A scikit-learn-compatible classifier implementing ``fit`` and
        ``predict`` (and optionally ``predict_proba``).
    id_col : str, int, or None, default="id"
        Column name or index for unique identifiers. ``None`` uses row
        indices as IDs.
    cv : int or CV splitter, default=5
        Number of folds or a scikit-learn splitter instance.
    random_state : int or None, default=None
        Seed for the internal fold splitter.
    stratified : bool, default=True
        Use :class:`~sklearn.model_selection.StratifiedKFold` for binary
        classification when ``cv`` is an integer.
    verbose : int, default=0
        Verbosity level. 0 = silent, 1 = progress bar (requires tqdm).
    scoring : str, list, dict, or None, default=None
        Metrics to compute on OOS folds: a metric name, a list of names, or
        a dict mapping display names to names or to metric functions
        ``f(y_true, y_pred) -> float``. ``None`` uses defaults.
    group_col : str or None, default=None
        Column for group-aware fold splitting.
    strict : bool, default=True
        Raise instead of warn when the out-of-sample guarantee would be
        silently broken (leaky or partial CV splitter, prediction IDs of a
        different type than the training IDs) or a metric name is unknown.

    Attributes
    ----------
    models_ : list
        Trained fold models.
    general_model_ : estimator
        Model trained on all data.
    id_to_fold_ : dict
        Mapping from ID to fold index. Dates and datetimes are stored as
        ``datetime.datetime`` keys (in UTC when time-zone-aware).
    classes_ : ndarray
        Unique class labels.
    cv_results_ : dict
        Overall and per-fold metrics.
    group_to_fold_ : dict or None
        Mapping from group to fold index (``group_col`` only); used by
        ``refresh``.
    refresh_info_ : dict
        Summary of the last ``refresh`` call (only after ``refresh``).
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray
        Feature names (only when ``X`` has string column names).
    last_routing_ : dict
        Routing statistics of the most recent ``predict`` /
        ``predict_proba`` / ``decision_function`` call: ``n_rows``,
        ``n_seen``, ``n_general`` (rows with unseen IDs, scored by the
        general model), ``share_general`` and per-fold ``fold_counts``.
        Set by prediction calls only; see also ``routing_report``.
    """

    def fit(self, X: Any, y: Any, *, ids: Any | None = None, **fit_params: Any) -> OOSClassifier:
        """Fit the OOS classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. May include the ID column.
        y : array-like of shape (n_samples,)
            Target values.
        ids : array-like, optional
            Explicit ID array when ``X`` does not contain an ID column.
        **fit_params
            Parameters passed to the underlying estimator's ``fit``.

        Returns
        -------
        self
        """
        return self._fit_impl(X, y, ids=ids, **fit_params)

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict class labels using the appropriate fold model.

        Parameters
        ----------
        X : array-like
            Input data.
        ids : array-like, optional
            Explicit ID array.

        Returns
        -------
        ndarray of shape (n_samples,)
        """
        return self._predict_impl(X, ids=ids)

    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict class probabilities using the appropriate fold model.

        Parameters
        ----------
        X : array-like
            Input data.
        ids : array-like, optional
            Explicit ID array.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
        """
        return self._predict_proba_impl(X, ids=ids)

    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Compute decision function using the appropriate fold model.

        Available for estimators like SVMs and linear classifiers.
        """
        return self._decision_function_impl(X, ids=ids)

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return mean accuracy on the given data using fold-aware predictions."""
        from sklearn.metrics import accuracy_score

        preds = self.predict(X, ids=ids)
        return accuracy_score(y, preds, sample_weight=sample_weight)


class OOSRegressor(RegressorMixin, MetaEstimatorMixin, _OOSBase):
    """K-fold out-of-sample wrapper for regressors.

    Trains ``cv`` clones of the base estimator, ensures every record is
    predicted by a model that never saw it during training, and falls back
    to a general model for unseen IDs.

    Parameters
    ----------
    estimator : estimator
        A scikit-learn-compatible regressor implementing ``fit`` and
        ``predict``.
    id_col : str, int, or None, default="id"
        Column name or index for unique identifiers. ``None`` uses row
        indices as IDs.
    cv : int or CV splitter, default=5
        Number of folds or a scikit-learn splitter instance.
    random_state : int or None, default=None
        Seed for the internal fold splitter.
    stratified : bool, default=True
        Ignored for regressors; accepted for API consistency.
    verbose : int, default=0
        Verbosity level. 0 = silent, 1 = progress bar (requires tqdm).
    scoring : str, list, dict, or None, default=None
        Metrics to compute on OOS folds. ``None`` uses defaults.
    group_col : str or None, default=None
        Column for group-aware fold splitting.
    strict : bool, default=True
        Raise instead of warn when the out-of-sample guarantee would be
        silently broken (leaky or partial CV splitter, prediction IDs of a
        different type than the training IDs) or a metric name is unknown.

    Attributes
    ----------
    models_ : list
        Trained fold models.
    general_model_ : estimator
        Model trained on all data.
    id_to_fold_ : dict
        Mapping from ID to fold index.
    cv_results_ : dict
        Overall and per-fold metrics.
    group_to_fold_ : dict or None
        Mapping from group to fold index (``group_col`` only); used by
        ``refresh``.
    refresh_info_ : dict
        Summary of the last ``refresh`` call (only after ``refresh``).
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray
        Feature names (only when ``X`` has string column names).
    last_routing_ : dict
        Routing statistics of the most recent ``predict`` /
        ``predict_proba`` / ``decision_function`` call: ``n_rows``,
        ``n_seen``, ``n_general`` (rows with unseen IDs, scored by the
        general model), ``share_general`` and per-fold ``fold_counts``.
        Set by prediction calls only; see also ``routing_report``.
    """

    def fit(self, X: Any, y: Any, *, ids: Any | None = None, **fit_params: Any) -> OOSRegressor:
        """Fit the OOS regressor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. May include the ID column.
        y : array-like of shape (n_samples,)
            Target values.
        ids : array-like, optional
            Explicit ID array when ``X`` does not contain an ID column.
        **fit_params
            Parameters passed to the underlying estimator's ``fit``.

        Returns
        -------
        self
        """
        return self._fit_impl(X, y, ids=ids, **fit_params)

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict target values using the appropriate fold model.

        Parameters
        ----------
        X : array-like
            Input data.
        ids : array-like, optional
            Explicit ID array.

        Returns
        -------
        ndarray of shape (n_samples,)
        """
        return self._predict_impl(X, ids=ids)

    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Compute decision function using the appropriate fold model.

        Available for estimators like SVMs and linear regressors with
        ``decision_function``.
        """
        return self._decision_function_impl(X, ids=ids)

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return R^2 score on the given data using fold-aware predictions."""
        from sklearn.metrics import r2_score

        preds = self.predict(X, ids=ids)
        return r2_score(y, preds, sample_weight=sample_weight)


def OOSModel(estimator: Any, **kwargs: Any) -> OOSClassifier | OOSRegressor:
    """Factory that returns an OOSClassifier or OOSRegressor.

    Inspects whether the estimator is a classifier (via ``sklearn.base.is_classifier``)
    and returns the appropriate wrapper class.

    Args:
        estimator: A scikit-learn-compatible estimator.
        **kwargs: Passed to the wrapper constructor (id_col, cv, etc.).

    Returns:
        An OOSClassifier if the estimator is a classifier, otherwise
        an OOSRegressor.
    """
    if is_classifier(estimator):
        return OOSClassifier(estimator, **kwargs)
    return OOSRegressor(estimator, **kwargs)
