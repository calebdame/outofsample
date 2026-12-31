"""Core out-of-sample estimator classes.

Provides ``OOSClassifier``, ``OOSRegressor``, and the ``OOSModel``
factory function for building K-fold OOS wrappers around any
scikit-learn-compatible estimator.
"""

from __future__ import annotations

import inspect
import numbers
import warnings
from functools import partial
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
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ._metrics import compute_fold_metrics, resolve_scoring
from ._new_rows import AverageModel, averages, check_new_rows
from ._parallel import run_tasks
from ._prediction import align_output, dispatch_predict, drop_unscored, routing_stats
from ._refresh import record_refresh_state, refresh_impl, row_fingerprints
from ._routing import (
    has_duplicate_ids,
    id_keys,
    ids_as_groups,
    migrate_fitted_state,
    split_units,
    unit_codes,
)
from ._rows import Rows, fit_rows, plan_time_folds, predict_rows, route_rows
from ._sklearn import WrapperTagsMixin, if_estimator_has, merge_sample_weight
from ._splits import check_cv, list_splits
from ._time import UNSCORED, TimeFolds
from ._validation import (
    reset_fitted_state,
    slice_fit_params,
    string_feature_names,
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


def _last_step(model: Any) -> Any:
    """The model itself, the one a search has chosen, or the last step of a pipeline."""
    model = getattr(model, "best_estimator_", model)  # OOSSearch, GridSearchCV
    return model[-1] if isinstance(model, Pipeline) else model


def unique_classes(y: np.ndarray) -> Any:
    """Sorted labels; one array per output for multi-output targets."""
    if y.ndim == 1:
        return np.unique(y)
    return [np.unique(column) for column in y.T]


def stack_probabilities(blocks: list[Any]) -> Any:
    """Join the probabilities of all folds, per output for multi-output models."""
    if not blocks:
        return None
    if isinstance(blocks[0], list):
        return [np.vstack(output) for output in zip(*blocks, strict=True)]
    return np.vstack(blocks)


def take_rows(blocks: Any, rows: np.ndarray) -> Any:
    """Rows of an array, or of every array in a list (one per output)."""
    if blocks is None:
        return None
    return [block[rows] for block in blocks] if isinstance(blocks, list) else blocks[rows]


def oos_frame(
    index: pd.Index,
    ids: np.ndarray,
    folds: np.ndarray | None,
    predictions: np.ndarray,
    probabilities: Any,
    classes: Any,
) -> pd.DataFrame:
    """Out-of-sample predictions as a DataFrame, one row per training row."""
    columns: dict[str, Any] = {"id": ids}
    if folds is not None:
        columns["fold"] = folds
    if predictions.ndim == 1:
        columns["prediction"] = predictions
    else:
        for k in range(predictions.shape[1]):
            columns[f"prediction_{k}"] = predictions[:, k]
    if isinstance(probabilities, list):
        for k, block in enumerate(probabilities):
            columns.update((f"probability_{k}_{c}", block[:, j]) for j, c in enumerate(classes[k]))
    elif probabilities is not None:
        columns.update((f"probability_{c}", probabilities[:, j]) for j, c in enumerate(classes))
    return pd.DataFrame(columns, index=index)


class _OOSBase(WrapperTagsMixin, BaseEstimator):
    """Private base implementing the K-fold out-of-sample pattern.

    Trains ``cv`` clones of the base estimator, tracks which fold scored
    each record, and ensures every record is predicted by a model that
    never saw it during training. A general model trained on all data
    handles unseen IDs.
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
        group_col: str | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str = "global",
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
            n_jobs: Number of folds fitted at the same time, in threads (-1: all
                cores). None fits them one after the other.
            new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
                is one general model trained on all rows. ``"average"`` is the mean
                of the fold models; no general model is trained.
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
        self.group_col = group_col
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "models_")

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
        cv = check_cv(self.cv)
        if not isinstance(cv, int):
            # Custom splitter — use as-is, pass groups if available
            return cv, groups

        use_groups = groups is not None
        n_splits = cv

        def _stratifiable() -> bool:
            # Stratify only for classifiers with a modest number of 1-D labels
            if not (self.stratified and is_classifier(self.estimator)) or y.ndim > 1:
                return False
            return 2 <= len(np.unique(y)) <= 100

        # Explicit group_col → use group-aware splitter
        if use_groups:
            if has_duplicate_ids(ids):
                # An ID in two groups links them: both go into one fold
                groups = unit_codes(ids, groups)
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
        **fit_params: Any,
    ):
        """Shared fit implementation for classifier and regressor.

        Args:
            X: Training data, optionally containing the ID column.
            y: Target values.
            ids: Explicit ID array when X does not contain an ID column.
            **fit_params: Passed through to the underlying estimator's fit.

        Returns:
            self
        """
        if self.estimator is None:
            raise TypeError(
                "estimator is missing. Pass a scikit-learn estimator as the first argument."
            )
        reset_fitted_state(self)
        # Separate features, IDs and groups
        check_new_rows(self)
        rows = fit_rows(self, X, ids)
        X_features, id_array, groups = rows
        y_arr = validate_target(y)

        if len(X_features) != len(y_arr):
            raise ValueError(
                f"X and y must have the same length, got {len(X_features)} and {len(y_arr)}"
            )

        # Store feature metadata
        self.n_features_in_ = X_features.shape[1]
        feature_names = string_feature_names(X_features)
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        # Determine task type
        is_clf = is_classifier(self.estimator)

        # Set classes_ for classifiers
        if is_clf:
            self.classes_ = unique_classes(y_arr)

        # Resolve scoring once for all folds
        resolved_scoring = resolve_scoring(self.scoring, is_clf, strict=self.strict)
        # Full label set for fold metrics
        metric_classes = self.classes_ if is_clf else None

        # X_features is always a DataFrame (extract_ids_and_features converts);
        # slicing it directly preserves feature names and avoids a full copy
        n_samples = len(X_features)

        splits = self._make_splits(rows, y_arr)
        train_indices = [train for train, _oos in splits]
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

        def fit_model(rows: np.ndarray | None) -> Any:
            """Fit on some rows, or on all of them (general model)."""
            rows = self._general_rows() if rows is None else rows
            model = clone(self.estimator)
            if rows is None:
                model.fit(X_features, y_arr, **fit_params)
            else:
                # Per-sample fit params (e.g. sample_weight) are sliced to the fold
                params = slice_fit_params(fit_params, n_samples, rows)
                model.fit(X_features.iloc[rows], y_arr[rows], **params)
            return model

        def fit_fold(train_idx: np.ndarray, oos_idx: np.ndarray) -> tuple[Any, Any, Any]:
            """Fit one fold model and score the rows it did not see."""
            model = fit_model(train_idx)
            X_oos = X_features.iloc[oos_idx]
            probs = None
            if is_clf and hasattr(model, "predict_proba"):
                probs = align_output(
                    model.predict_proba(X_oos), "predict_proba", model, self.classes_
                )
            return model, model.predict(X_oos), probs

        # The general model takes longest, so it goes first
        tasks: list[Any] = [partial(fit_fold, *split) for split in splits]
        if self.new_rows == "global":
            tasks.insert(0, partial(fit_model, None))
        fitted = run_tasks(
            tasks, self.n_jobs, progress="Training models" if self.verbose >= 1 else None
        )
        folds = fitted[-len(splits) :]
        self.general_model_: Any = fitted[0] if self.new_rows == "global" else None
        self.models_ = [model for model, _preds, _probs in folds]
        all_true = [y_arr[oos_idx] for _train, oos_idx in splits]
        all_pred = [preds for _model, preds, _probs in folds]
        all_prob = [probs for _model, _preds, probs in folds if probs is not None]
        per_fold_metrics = [
            compute_fold_metrics(
                oos_y, preds, probs, is_clf, resolved_scoring, classes=metric_classes
            )
            for oos_y, (_model, preds, probs) in zip(all_true, folds, strict=True)
        ]

        # Compute overall metrics
        overall_metrics: dict[str, float] = {}
        if all_true:
            y_true_all = np.concatenate(all_true)
            y_pred_all = np.concatenate(all_pred)
            y_prob_all = stack_probabilities(all_prob)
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

    def _make_splits(self, rows: Rows, y_arr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Create the folds and store which IDs each one trains on and holds out."""
        if isinstance(self.cv, TimeFolds):
            self.cv_strategy_ = self.cv
            splits = plan_time_folds(self, rows)
            # IDs that no fold holds out are known, but have no score
            self.id_to_fold_ = dict.fromkeys(id_keys(rows.ids), UNSCORED)
        else:
            distinct = self._splits_of_distinct_rows(rows, y_arr)
            if distinct is not None:
                splits = distinct
            else:
                splitter, groups = self._get_splitter(rows.features, y_arr, rows.ids, rows.groups)
                self.cv_strategy_ = splitter
                splits = list_splits(splitter, rows.features, y_arr, groups)
            self.id_to_fold_ = {}
        self._row_labels_ = rows.features.index.to_numpy()
        self.oos_index_ = [oos_idx for _train, oos_idx in splits]
        self.oos_ids_ = [rows.ids[oos_idx] for _train, oos_idx in splits]
        self.train_ids_ = [rows.ids[train_idx] for train_idx, _oos in splits]
        for fold, oos_ids in enumerate(self.oos_ids_):
            self.id_to_fold_.update(dict.fromkeys(id_keys(oos_ids), fold))
        return splits

    def _splits_of_distinct_rows(
        self, rows: Rows, y_arr: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]] | None:
        """Folds for rows without IDs, some of which are identical.

        Identical rows cannot be told apart later, so they share a fold. The
        folds are made for the distinct rows and extended to their copies,
        which keeps the class balance.

        Returns:
            The splits, or None if the usual rules apply: with IDs or groups,
            a custom splitter, or only distinct rows.
        """
        n_splits = check_cv(self.cv)
        if not rows.by_content or rows.groups is not None or not isinstance(n_splits, int):
            return None
        codes, distinct = pd.factorize(rows.ids)
        if len(distinct) == len(codes):
            return None
        warnings.warn(
            f"{len(codes) - len(distinct)} of {len(codes)} rows repeat the features of another "
            "row. Without IDs they cannot be told apart, so identical rows share a fold. If they "
            "belong to different people or events, use id_col or pass ids=.",
            UserWarning,
            stacklevel=4,
        )
        if len(distinct) < n_splits:
            raise ValueError(
                f"X has only {len(distinct)} different rows, too few for {n_splits} folds. Use "
                "id_col or pass ids= to treat identical rows as different ones."
            )
        first = np.unique(codes, return_index=True)[1]
        splitter, _groups = self._get_splitter(
            rows.features.iloc[first], y_arr[first], rows.ids[first], None
        )
        if isinstance(splitter, StratifiedKFold):
            _labels, counts = np.unique(y_arr[first], return_counts=True)
            if counts.max() < n_splits:  # not possible with so few distinct rows
                splitter = KFold(n_splits, shuffle=True, random_state=self.random_state)
        self.cv_strategy_ = splitter
        fold_of_code = np.empty(len(distinct), dtype=np.int64)
        for k, (_train, test) in enumerate(
            list_splits(splitter, rows.features.iloc[first], y_arr[first], None)
        ):
            fold_of_code[test] = k
        fold = fold_of_code[codes]
        return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_splits)]

    def _general_rows(self) -> np.ndarray | None:
        """Training rows of the general model; None for all of them."""
        return getattr(self, "_time_plan_", {}).get("general_rows")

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
        if isinstance(self.cv, TimeFolds):
            return True  # made to keep IDs and groups apart, and rows without a score
        if isinstance(self.cv, numbers.Integral) and len(self.id_to_fold_) == n_samples:
            return True
        clean = True

        n_held_out = len(np.unique(np.concatenate(self.oos_index_))) if self.oos_index_ else 0
        if n_held_out < n_samples:
            clean = False
            self._integrity_issue(
                f"{n_samples - n_held_out} of {n_samples} training rows are never held "
                "out by the CV splitter. predict() routes their IDs to the general "
                "model, which was trained on them, so those predictions are in-sample. "
                "For folds in time order use cv=TimeFolds(time_col)."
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
                f"{n_leaky} IDs (or, without IDs, identical rows) are routed to a fold model "
                "that was trained on a row with the same ID: the CV splitter placed "
                "duplicate IDs in different folds. Their predictions are not out-of-sample. "
                "Use group_col, an integer cv (duplicate IDs are then grouped automatically), or a "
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
        metric_classes = self.classes_ if is_clf else None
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
                prob = align_output(prob, "predict_proba", model, self.classes_)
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
                stack_probabilities(all_prob),
                is_clf,
                resolved_scoring,
                classes=metric_classes,
            )
        self.cv_results_ = {"overall": overall, "folds": per_fold}
        self._oos_raw_preds_ = all_pred
        if all_prob and any(len(r) == 0 for r in fold_rows):
            # Keep one block per fold so blocks line up with the fold indices
            first = all_prob[0]
            empty = [p[:0] for p in first] if isinstance(first, list) else first[:0]
            it = iter(all_prob)
            all_prob = [empty if len(rows) == 0 else next(it) for rows in fold_rows]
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

    def _route(self, X: Any, ids: Any | None = None) -> np.ndarray:
        """Fold of every row of X; X must have been checked by a prediction call."""
        return route_rows(self, predict_rows(self, X, ids, check=False))

    def _dispatch(
        self, X: Any, ids: Any | None, method: str, *, adjust: Any | None = None
    ) -> np.ndarray:
        """Call ``method`` of the model each row is routed to.

        ``adjust`` is applied to the output of every fold model before new
        rows are averaged (``new_rows="average"``).
        """
        check_is_fitted(self)
        if not hasattr(self.models_[0], method):
            raise AttributeError(
                f"The underlying estimator {type(self.estimator).__name__} "
                f"does not implement {method}"
            )
        rows = predict_rows(self, X, ids)
        folds = route_rows(self, rows)
        classes = getattr(self, "classes_", None)
        average = averages(self)
        result = dispatch_predict(
            self.models_,
            AverageModel(self.models_, classes, adjust) if average else self.general_model_,
            rows.features,
            folds,
            method,
            classes=classes,
        )
        self.last_routing_ = routing_stats(folds, len(self.models_), self.new_rows)
        return result

    def _any_model(self) -> Any:
        """A fitted model that shows what the estimator can do."""
        return self.models_[0] if self.general_model_ is None else self.general_model_

    def _attribute_of_general(self, name: str) -> Any:
        check_is_fitted(self)
        if self.general_model_ is None:
            raise AttributeError(
                f"{name} belongs to the general model, which new_rows='average' does not train. "
                "Read it from the fold models in models_."
            )
        return getattr(_last_step(self.general_model_), name)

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
        return self._attribute_of_general("feature_importances_")

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients from the general model (linear estimators)."""
        return self._attribute_of_general("coef_")

    @property
    def intercept_(self) -> np.ndarray:
        """Intercept from the general model (linear estimators)."""
        return self._attribute_of_general("intercept_")

    # ------------------------------------------------------------------
    # Additional sklearn-compatible methods
    # ------------------------------------------------------------------

    def get_oos_predictions(self) -> pd.DataFrame:
        """Return the out-of-sample predictions generated during ``fit()``.

        Each row was predicted by the fold model that never saw it. The rows
        are in the order of the training data and keep its index, so the
        result lines up with ``y`` and with the columns of ``X``. Rows that no
        fold held out (``TimeFolds``, custom splitters) are missing. Only
        available after ``fit()``; not persisted across
        ``save_model``/``load_model``.

        Returns:
            DataFrame with the columns ``id``, ``fold`` and ``prediction``, and
            for classifiers ``probability_<class>`` for every class. Models
            with several outputs have ``prediction_<output>`` and
            ``probability_<output>_<class>``.

        Raises:
            ValueError: If called on a loaded model (predictions not persisted).
        """
        oos = self._oos_by_fold()
        rows = np.concatenate(self.oos_index_)
        order = np.argsort(rows, kind="stable")
        return oos_frame(
            pd.Index(self._row_labels_)[rows[order]],
            oos["ids"][order],
            oos["fold_indices"][order],
            oos["predictions"][order],
            take_rows(oos.get("probabilities"), order),
            getattr(self, "classes_", None),
        )

    def _oos_by_fold(self) -> dict[str, Any]:
        """The same predictions as arrays in fold order, matching ``oos_index_``."""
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
            result["probabilities"] = stack_probabilities(self._oos_raw_probs_)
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
        Column name or index for unique identifiers. ``None``
        recognizes training rows by their content (see "Without an ID
        column" in the README).
    cv : int or CV splitter, default=5
        Number of folds, a scikit-learn splitter instance, a list of splits,
        or ``TimeFolds`` for folds in time order.
    random_state : int or None, default=None
        Seed for the internal fold splitter.
    stratified : bool, default=True
        Use :class:`~sklearn.model_selection.StratifiedKFold` for binary
        classification when ``cv`` is an integer.
    verbose : int, default=0
        Verbosity level. 0 = silent, 1 = progress bar (requires tqdm).
    n_jobs : int or None, default=None
        Number of models fitted at the same time, in threads (-1: all cores).
        None fits them one after the other.
    new_rows : {"global", "average"}, default="global"
        Which model scores rows with unseen IDs: ``"global"`` is one general
        model trained on all rows, ``"average"`` the mean of the fold models
        (no general model is trained). Can be changed to ``"average"`` after
        the fit with ``set_params``.
    scoring : str, list, dict, or None, default=None
        Metrics to compute on OOS folds: a metric name, a list of names, or
        a dict mapping display names to names or to metric functions
        ``f(y_true, y_pred) -> float``. ``None`` uses defaults.
    group_col : str or None, default=None
        Column for group-aware fold splitting. New rows of a known group are
        scored by the fold model that held the group out.
    strict : bool, default=True
        Raise instead of warn when the out-of-sample guarantee would be
        silently broken (leaky or partial CV splitter, prediction IDs of a
        different type than the training IDs) or a metric name is unknown.

    Attributes
    ----------
    models_ : list
        Trained fold models.
    general_model_ : estimator or None
        Global model trained on all data (None with ``new_rows="average"``).
    id_to_fold_ : dict
        Mapping from ID to fold index. Dates and datetimes are stored as
        ``datetime.datetime`` keys (in UTC when time-zone-aware).
    classes_ : ndarray
        Unique class labels.
    cv_results_ : dict
        Overall and per-fold metrics.
    group_to_fold_ : dict or None
        Mapping from group to fold index (``group_col`` only).
    refresh_info_ : dict
        Summary of the last ``refresh`` call (only after ``refresh``).
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray
        Feature names (only when ``X`` has string column names).
    last_routing_ : dict
        Routing statistics of the most recent ``predict`` /
        ``predict_proba`` / ``decision_function`` call: ``n_rows``,
        ``n_seen``, ``n_general`` (rows with an unseen ID and group, scored by the
        general model), ``share_general`` and per-fold ``fold_counts``.
        Set by prediction calls only; see also ``routing_report``.
    """

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSClassifier:
        """Fit the OOS classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. May include the ID column.
        y : array-like of shape (n_samples,)
            Target values.
        ids : array-like, optional
            Explicit ID array when ``X`` does not contain an ID column.
        sample_weight : array-like, optional
            Sample weights, passed to the underlying estimator's ``fit``.
        **fit_params
            Parameters passed to the underlying estimator's ``fit``.

        Returns
        -------
        self
        """
        return self._fit_impl(X, y, ids=ids, **merge_sample_weight(fit_params, sample_weight))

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
        return self._dispatch(X, ids, "predict")

    @if_estimator_has("predict_proba")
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
        return self._dispatch(X, ids, "predict_proba")

    @if_estimator_has("decision_function")
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Compute decision function using the appropriate fold model.

        Available for estimators like SVMs and linear classifiers.
        """
        return self._dispatch(X, ids, "decision_function")

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return mean accuracy on the given data using fold-aware predictions."""
        from sklearn.metrics import accuracy_score

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return accuracy_score(y_scored, preds, sample_weight=weight)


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
        Column name or index for unique identifiers. ``None``
        recognizes training rows by their content (see "Without an ID
        column" in the README).
    cv : int or CV splitter, default=5
        Number of folds, a scikit-learn splitter instance, a list of splits,
        or ``TimeFolds`` for folds in time order.
    random_state : int or None, default=None
        Seed for the internal fold splitter.
    stratified : bool, default=True
        Ignored for regressors; accepted for API consistency.
    verbose : int, default=0
        Verbosity level. 0 = silent, 1 = progress bar (requires tqdm).
    n_jobs : int or None, default=None
        Number of models fitted at the same time, in threads (-1: all cores).
        None fits them one after the other.
    new_rows : {"global", "average"}, default="global"
        See ``OOSClassifier``.
    scoring : str, list, dict, or None, default=None
        Metrics to compute on OOS folds. ``None`` uses defaults.
    group_col : str or None, default=None
        Column for group-aware fold splitting. New rows of a known group are
        scored by the fold model that held the group out.
    strict : bool, default=True
        Raise instead of warn when the out-of-sample guarantee would be
        silently broken (leaky or partial CV splitter, prediction IDs of a
        different type than the training IDs) or a metric name is unknown.

    Attributes
    ----------
    models_ : list
        Trained fold models.
    general_model_ : estimator or None
        Global model trained on all data (None with ``new_rows="average"``).
    id_to_fold_ : dict
        Mapping from ID to fold index.
    cv_results_ : dict
        Overall and per-fold metrics.
    group_to_fold_ : dict or None
        Mapping from group to fold index (``group_col`` only).
    refresh_info_ : dict
        Summary of the last ``refresh`` call (only after ``refresh``).
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray
        Feature names (only when ``X`` has string column names).
    last_routing_ : dict
        Routing statistics of the most recent ``predict`` /
        ``predict_proba`` / ``decision_function`` call: ``n_rows``,
        ``n_seen``, ``n_general`` (rows with an unseen ID and group, scored by the
        general model), ``share_general`` and per-fold ``fold_counts``.
        Set by prediction calls only; see also ``routing_report``.
    """

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSRegressor:
        """Fit the OOS regressor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. May include the ID column.
        y : array-like of shape (n_samples,)
            Target values.
        ids : array-like, optional
            Explicit ID array when ``X`` does not contain an ID column.
        sample_weight : array-like, optional
            Sample weights, passed to the underlying estimator's ``fit``.
        **fit_params
            Parameters passed to the underlying estimator's ``fit``.

        Returns
        -------
        self
        """
        return self._fit_impl(X, y, ids=ids, **merge_sample_weight(fit_params, sample_weight))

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
        return self._dispatch(X, ids, "predict")

    @if_estimator_has("decision_function")
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Compute decision function using the appropriate fold model.

        Available for estimators like SVMs and linear regressors with
        ``decision_function``.
        """
        return self._dispatch(X, ids, "decision_function")

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Return R^2 score on the given data using fold-aware predictions."""
        from sklearn.metrics import r2_score

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return r2_score(y_scored, preds, sample_weight=weight)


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
