"""Leak-free out-of-sample stacking.

Provides ``OOSStackingClassifier`` and ``OOSStackingRegressor``: several
base estimators produce out-of-sample predictions on shared folds, and a
meta-model (the final estimator) is trained on those predictions.

Every training row is scored by a prediction path in which no model ever
saw that row's fold — neither directly nor through meta-features computed
by models that did. The meta-model for outer fold ``k`` is therefore
trained on *nested* cross-fitted base predictions: for each other fold
``j``, the base estimators are refitted on the folds outside ``{k, j}`` and
predict fold ``j``. Training-row predictions route a fold-``k`` row through
the base models fitted without fold ``k`` and then the fold-``k``
meta-model; unseen IDs use the base general models and a general
meta-model trained on the outer out-of-sample meta-features.
"""

from __future__ import annotations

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
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.utils.validation import check_is_fitted

from ._metrics import compute_fold_metrics, resolve_scoring
from ._parallel import run_tasks
from ._prediction import align_proba, assemble, routing_stats
from ._refresh import group_fold_map
from ._routing import id_keys, migrate_fitted_state, split_units
from ._rows import fit_rows, predict_rows, route_rows
from ._sklearn import WrapperTagsMixin, if_final_estimator_has
from ._splits import _FixedSplitter, list_splits
from ._validation import (
    reset_fitted_state,
    validate_target,
)

_STACK_METHODS = ("auto", "predict_proba", "decision_function", "predict")


class _OOSStackingBase(WrapperTagsMixin, MetaEstimatorMixin, BaseEstimator):
    """Shared implementation of the OOS stacking estimators."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        final_estimator: Any = None,
        *,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        stratified: bool = True,
        group_col: str | None = None,
        stack_method: str = "auto",
        passthrough: bool = False,
        nested: bool = True,
        scoring: str | list[str] | dict[str, Any] | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.stratified = stratified
        self.group_col = group_col
        self.stack_method = stack_method
        self.passthrough = passthrough
        self.nested = nested
        self.scoring = scoring
        self.strict = strict
        self.n_jobs = n_jobs

    _is_clf = False

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "final_estimator_")

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        migrate_fitted_state(self)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def _default_final_estimator(self) -> Any:
        raise NotImplementedError

    def _check_params(self) -> None:
        if not self.estimators:
            raise ValueError("estimators must be a non-empty list of (name, estimator) tuples")
        names = [name for name, _ in self.estimators]
        if len(set(names)) != len(names):
            raise ValueError(f"Estimator names must be unique, got {names}")
        if self.stack_method not in _STACK_METHODS:
            raise ValueError(
                f"stack_method must be one of {_STACK_METHODS}, got {self.stack_method!r}"
            )

    def _resolve_method(self, estimator: Any) -> str:
        """Pick the method whose output becomes the meta-features."""
        if self.stack_method != "auto":
            if not hasattr(estimator, self.stack_method):
                raise ValueError(
                    f"{type(estimator).__name__} does not implement {self.stack_method}"
                )
            return self.stack_method
        if self._is_clf:
            for method in ("predict_proba", "decision_function"):
                if hasattr(estimator, method):
                    return method
        return "predict"

    def _wrapped_estimators(self) -> list[Any]:
        return [est for _name, est in self.estimators or []]

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import TransformerTags

        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags()  # ``transform`` gives the meta-features
        return tags

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)

    def fit(self, X: Any, y: Any, *, ids: Any | None = None) -> Any:
        """Fit the base estimators and the meta-model on shared folds.

        Args:
            X: Training data, optionally containing the ID (and group) column.
            y: Target values.
            ids: Explicit ID array when X does not contain an ID column.

        Returns:
            self
        """
        from ._estimators import _OOSBase

        reset_fitted_state(self)
        self._check_params()
        X_features, id_array, groups = fit_rows(self, X, ids)
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        if len(X_features) != len(y_arr):
            raise ValueError(
                f"X and y must have the same length, got {len(X_features)} and {len(y_arr)}"
            )

        self.n_features_in_ = X_features.shape[1]
        columns = X_features.columns.tolist()
        if all(isinstance(c, str) for c in columns):
            self.feature_names_in_ = np.array(columns, dtype=object)

        final = (
            self.final_estimator
            if self.final_estimator is not None
            else self._default_final_estimator()
        )
        if self._is_clf:
            self.classes_ = np.unique(y_arr)
            if len(self.classes_) < 2:
                raise ValueError("y must contain at least two classes, got one class")

        # One fold assignment shared by every base estimator and the meta-model
        temp = _OOSBase(
            estimator=final,
            cv=self.cv,
            random_state=self.random_state,
            stratified=self.stratified,
            group_col=self.group_col,
            strict=self.strict,
        )
        splitter, split_groups = temp._get_splitter(X_features, y_arr, id_array, groups)
        splits = list_splits(splitter, X_features, y_arr, split_groups)
        self.cv_strategy_ = _FixedSplitter(splits)
        n_samples = len(X_features)
        fold_of_row = self._fold_assignment(splits, n_samples, id_array, groups)
        n_folds = len(splits)
        if self.nested and n_folds < 3:
            raise ValueError(
                "Nested stacking needs at least 3 folds (the inner fits for outer fold k "
                f"exclude two folds); got {n_folds}."
            )
        if not self.nested:
            message = (
                "nested=False trains each fold's meta-model on base predictions made by "
                "models that saw that fold's targets (second-order leakage), so the "
                "out-of-sample stacked predictions of training rows are optimistic."
            )
            if self.strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=2)

        fold_rows = [np.flatnonzero(fold_of_row == k) for k in range(n_folds)]
        self.id_to_fold_ = dict(zip(id_keys(id_array), fold_of_row.tolist(), strict=True))
        self.group_to_fold_ = None if groups is None else group_fold_map(groups, fold_rows)
        self.named_estimators_ = {}
        self.stack_methods_ = []
        self.base_models_ = []
        self.base_general_models_ = []

        def fit_base(est: Any, excluded: set[int] | None) -> Any:
            """Base model fitted on the rows outside the ``excluded`` folds."""
            model = clone(est)
            if excluded is None:
                model.fit(X_features, y_arr)
            else:
                train = np.flatnonzero(~np.isin(fold_of_row, list(excluded)))
                model.fit(X_features.iloc[train], y_arr[train])
            return model

        def fit_and_score(est: Any, method: str, k: int) -> tuple[Any, np.ndarray]:
            """Base model without fold ``k``, and its output for fold ``k``."""
            model = fit_base(est, {k})
            return model, self._base_output(model, method, X_features.iloc[fold_rows[k]])

        # Outer level: base fold models (fit without fold k) and general models
        Z_outer_parts = []
        for name, est in self.estimators or []:
            method = self._resolve_method(est)
            self.stack_methods_.append(method)
            general, *folds = run_tasks(
                [
                    partial(fit_base, est, None),
                    *(partial(fit_and_score, est, method, k) for k in range(n_folds)),
                ],
                self.n_jobs,
            )
            fold_models = [model for model, _out in folds]
            z = np.empty((n_samples, folds[0][1].shape[1]), dtype=float)
            for rows, (_model, out) in zip(fold_rows, folds, strict=True):
                z[rows] = out
            self.base_models_.append(fold_models)
            self.base_general_models_.append(general)
            self.named_estimators_[name] = general
            Z_outer_parts.append(z)
        Z_outer = np.hstack(Z_outer_parts)

        # Meta level: fold-k meta-model trained on rows outside fold k
        Z_inner = self._inner_meta_features(X_features, y_arr, fold_rows) if self.nested else None

        def fit_meta(k: int | None) -> Any:
            """Meta-model without fold ``k``, or the general one."""
            model = clone(final)
            if k is None:
                model.fit(self._meta_input(Z_outer, X_features), y_arr)
            else:
                train = np.flatnonzero(fold_of_row != k)
                Z_train = Z_outer[train] if Z_inner is None else Z_inner[k]
                model.fit(self._meta_input(Z_train, X_features.iloc[train]), y_arr[train])
            return model

        self.final_estimator_, *self.meta_models_ = run_tasks(
            [partial(fit_meta, k) for k in (None, *range(n_folds))], self.n_jobs
        )

        # Out-of-sample stacked predictions (fold-k rows through fold-k path)
        self._store_oos_predictions(Z_outer, X_features, y_arr, id_array, fold_rows)
        return self

    def _integrity_issue(self, message: str) -> None:
        """Raise (strict) or warn about a broken out-of-sample guarantee."""
        if self.strict:
            raise ValueError(message + " Pass strict=False to only warn.")
        warnings.warn(message, UserWarning, stacklevel=4)

    def _fold_assignment(
        self,
        splits: list[tuple[np.ndarray, np.ndarray]],
        n_samples: int,
        id_array: np.ndarray,
        groups: np.ndarray | None,
    ) -> np.ndarray:
        """Map each row to the fold holding it out; the splits must partition the rows."""
        fold_of_row = np.full(n_samples, -1)
        counts = np.zeros(n_samples, dtype=int)
        for k, (_train, test) in enumerate(splits):
            fold_of_row[test] = k
            counts[test] += 1
        if (counts != 1).any():
            raise ValueError(
                f"{int((counts == 0).sum())} rows are never held out and "
                f"{int((counts > 1).sum())} are held out more than once by the CV "
                "splitter. Stacking needs every row held out exactly once (a partition, "
                "e.g. an integer cv or KFold/GroupKFold)."
            )
        # Every fold model is trained on all rows outside its fold
        folds = [
            (np.flatnonzero(fold_of_row != k), np.flatnonzero(fold_of_row == k))
            for k in range(len(splits))
        ]
        n_split = len(split_units(id_array, folds))
        if n_split:
            self._integrity_issue(
                f"{n_split} IDs have rows in several folds: their predictions are not "
                "out-of-sample. Use group_col, an integer cv (duplicate IDs are then "
                "grouped automatically), or a group-aware splitter."
            )
        if groups is not None:
            from ._estimators import split_groups_message

            n_split = len(split_units(groups, folds))
            if n_split:
                self._integrity_issue(split_groups_message(n_split))
        return fold_of_row

    def _inner_meta_features(
        self, X_features: pd.DataFrame, y_arr: np.ndarray, fold_rows: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Cross-fitted base predictions for the training rows of every meta-model.

        In the features for meta-model ``k``, fold ``j`` (``j != k``) is
        predicted by base models fitted on the folds outside ``{k, j}``, so
        none of them has seen fold ``k``. The same model serves meta-model
        ``j`` for fold ``k``: K(K-1)/2 fits per base estimator.

        Returns:
            For every fold ``k``, the features of the rows outside it.
        """
        n_folds = len(fold_rows)
        n_samples = len(X_features)
        fold_of_row = np.empty(n_samples, dtype=np.int64)
        for k, rows in enumerate(fold_rows):
            fold_of_row[rows] = k
        pairs = [(k, j) for k in range(n_folds) for j in range(k + 1, n_folds)]

        def fit_pair(est: Any, method: str, k: int, j: int) -> tuple[np.ndarray, np.ndarray]:
            """Output for folds ``j`` and ``k`` of a model that saw neither."""
            train = np.flatnonzero((fold_of_row != k) & (fold_of_row != j))
            model = clone(est)
            model.fit(X_features.iloc[train], y_arr[train])
            return (
                self._base_output(model, method, X_features.iloc[fold_rows[j]]),
                self._base_output(model, method, X_features.iloc[fold_rows[k]]),
            )

        per_estimator = []
        for (_name, est), method in zip(self.estimators or [], self.stack_methods_, strict=True):
            outputs = run_tasks([partial(fit_pair, est, method, *p) for p in pairs], self.n_jobs)
            width = outputs[0][0].shape[1]
            features = [np.empty((n_samples, width), dtype=float) for _ in range(n_folds)]
            for (k, j), (out_j, out_k) in zip(pairs, outputs, strict=True):
                features[k][fold_rows[j]] = out_j
                features[j][fold_rows[k]] = out_k
            per_estimator.append(features)
        return [
            np.hstack([features[k] for features in per_estimator])[fold_of_row != k]
            for k in range(n_folds)
        ]

    def _base_output(self, model: Any, method: str, X: pd.DataFrame) -> np.ndarray:
        """Meta-feature columns produced by one base model."""
        out = getattr(model, method)(X)
        if method == "predict_proba":
            out = np.asarray(out, dtype=float)
            if hasattr(model, "classes_"):
                out = align_proba(out, model.classes_, self.classes_)
            if out.shape[1] == 2:
                # Binary: the two columns are redundant
                out = out[:, 1:]
            return out
        if method == "predict" and self._is_clf:
            out = np.searchsorted(self.classes_, np.asarray(out)).astype(float)
        out = np.asarray(out, dtype=float)
        return out.reshape(len(out), -1)

    def _meta_input(self, Z: np.ndarray, X_features: pd.DataFrame) -> np.ndarray:
        if not self.passthrough:
            return Z
        return np.hstack([Z, X_features.to_numpy(dtype=float)])

    def _store_oos_predictions(
        self,
        Z_outer: np.ndarray,
        X_features: pd.DataFrame,
        y_arr: np.ndarray,
        id_array: np.ndarray,
        fold_rows: list[np.ndarray],
    ) -> None:
        n_samples = len(y_arr)
        pred_parts = []
        probs: np.ndarray | None = None
        fold_indices = np.empty(n_samples, dtype=int)
        resolved = resolve_scoring(self.scoring, self._is_clf, strict=self.strict)
        classes = getattr(self, "classes_", None)
        per_fold = []
        for k, rows in enumerate(fold_rows):
            meta = self.meta_models_[k]
            meta_X = self._meta_input(Z_outer[rows], X_features.iloc[rows])
            p = np.asarray(meta.predict(meta_X))
            pred_parts.append((rows, p))
            fold_prob = None
            if self._is_clf and hasattr(meta, "predict_proba"):
                fold_prob = align_proba(meta.predict_proba(meta_X), meta.classes_, self.classes_)
                if probs is None:
                    probs = np.empty((n_samples, len(self.classes_)))
                probs[rows] = fold_prob
            fold_indices[rows] = k
            per_fold.append(
                compute_fold_metrics(
                    y_arr[rows], p, fold_prob, self._is_clf, resolved, classes=classes
                )
            )
        preds = assemble(n_samples, pred_parts)
        overall = compute_fold_metrics(y_arr, preds, probs, self._is_clf, resolved, classes=classes)
        self.cv_results_ = {"overall": overall, "folds": per_fold}
        self._oos_ids_ = id_array
        self._oos_preds_ = preds
        self._oos_probs_ = probs
        self._oos_folds_ = fold_indices

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _prepare(self, X: Any, ids: Any | None) -> tuple[pd.DataFrame, np.ndarray]:
        check_is_fitted(self)
        rows = predict_rows(self, X, ids)
        fold_indices = route_rows(self, rows)
        self.last_routing_ = routing_stats(fold_indices, len(self.meta_models_))
        return rows.features, fold_indices

    def _routed_meta_inputs(self, X: Any, ids: Any | None):
        """Yield ``(rows, meta_model, meta_X)`` per fold path (``-1`` = general path)."""
        X_features, fold_indices = self._prepare(X, ids)
        for fold in np.unique(fold_indices):
            rows = np.flatnonzero(fold_indices == fold)
            X_slice = X_features.iloc[rows]
            parts = []
            for b, method_b in enumerate(self.stack_methods_):
                base = self.base_general_models_[b] if fold == -1 else self.base_models_[b][fold]
                parts.append(self._base_output(base, method_b, X_slice))
            meta = self.final_estimator_ if fold == -1 else self.meta_models_[fold]
            yield rows, len(fold_indices), meta, self._meta_input(np.hstack(parts), X_slice)

    def _route(self, X: Any, ids: Any | None, method: str) -> np.ndarray:
        """Route each row through its fold path (or the general path) and call ``method``."""
        parts = []
        for rows, _n_rows, meta, meta_X in self._routed_meta_inputs(X, ids):
            out = np.asarray(getattr(meta, method)(meta_X))
            if method == "predict_proba":
                out = align_proba(out, meta.classes_, self.classes_)
            parts.append((rows, out))
        return assemble(sum(len(rows) for rows, _out in parts), parts)

    def transform(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Return the meta-features each row is scored with (routed like ``predict``).

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Meta-feature matrix (base predictions, plus the original
            features when ``passthrough=True``).
        """
        result: np.ndarray | None = None
        for rows, n_rows, _meta, meta_X in self._routed_meta_inputs(X, ids):
            if result is None:
                result = np.empty((n_rows, meta_X.shape[1]))
            result[rows] = meta_X
        assert result is not None
        return result

    def fit_transform(self, X: Any, y: Any, *, ids: Any | None = None) -> np.ndarray:
        """Fit and return the out-of-sample meta-features of the training rows.

        Args:
            X: Training data.
            y: Target values.
            ids: Explicit ID array.

        Returns:
            Meta-feature matrix (see ``transform``).
        """
        return self.fit(X, y, ids=ids).transform(X, ids=ids)

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict with the out-of-sample stacked path of each row.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Predictions of shape ``(n_samples,)``.
        """
        return self._route(X, ids, "predict")

    def get_oos_predictions(self) -> dict[str, np.ndarray]:
        """Return the out-of-sample stacked predictions computed during ``fit``.

        Unlike the base wrappers, results are in the original training row
        order. They equal ``predict`` (and ``predict_proba``) on the
        training data.

        Returns:
            Dict with keys ``"ids"``, ``"predictions"``, ``"fold_indices"``
            and, for classifiers whose final estimator has
            ``predict_proba``, ``"probabilities"``.
        """
        check_is_fitted(self)
        result = {
            "ids": self._oos_ids_,
            "predictions": self._oos_preds_,
            "fold_indices": self._oos_folds_,
        }
        if self._oos_probs_ is not None:
            result["probabilities"] = self._oos_probs_
        return result


class OOSStackingClassifier(ClassifierMixin, _OOSStackingBase):
    """Out-of-sample stacking classifier with nested cross-fitting.

    Base estimators are fitted on shared folds (respecting ``id_col``
    duplicates and ``group_col``); their predictions become the features of
    a meta-model (``final_estimator``). Every training row is scored by a
    path in which no model saw that row's fold: the fold-``k`` meta-model
    is trained on base predictions cross-fitted without fold ``k``
    (``nested=True``, ``K * (K - 1) / 2`` extra base fits per estimator). Rows
    with unseen IDs use the base general models and a general meta-model.

    Args:
        estimators: List of ``(name, estimator)`` base classifiers.
        final_estimator: Meta classifier; defaults to ``LogisticRegression()``.
        id_col: Column name or index for unique identifiers, or None.
        cv: Number of folds (>= 3 when nested) or a CV splitter whose
            test sets partition the rows.
        random_state: Seed for the fold splitter.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        stratified: Stratify folds by class.
        group_col: Column for group-aware fold splitting.
        stack_method: ``"auto"`` (``predict_proba``, else
            ``decision_function``, else ``predict``) or one of those names
            for every base estimator. Binary probabilities contribute one
            column per estimator.
        passthrough: Also feed the original features to the meta-model.
        nested: Cross-fit the meta-model's training features (leak-free).
            ``False`` is faster but leaks the held-out fold's targets into
            its meta-model (second-order leakage); it raises under
            ``strict=True``.
        scoring: Metrics on the out-of-sample stacked predictions (same
            format as ``OOSClassifier``).
        strict: Raise instead of warn when the out-of-sample guarantee
            would be broken (IDs split across folds, prediction ID type
            mismatch, ``nested=False``) or a metric name is unknown.

    Attributes:
        classes_: Sorted class labels.
        base_models_: Per base estimator, the list of fold models.
        base_general_models_: Per base estimator, the model fitted on all rows.
        named_estimators_: Name to general base model.
        meta_models_: Fold meta-models.
        final_estimator_: General meta-model (unseen IDs).
        id_to_fold_: Mapping from training ID to fold index.
        group_to_fold_: Mapping from group to fold index (``group_col`` only).
        stack_methods_: Method used for each base estimator.
        cv_results_: Overall and per-fold metrics of the OOS stacked predictions.

    Examples:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> from sklearn.linear_model import LogisticRegression
        >>> stack = OOSStackingClassifier(
        ...     estimators=[("rf", RandomForestClassifier()), ("lr", LogisticRegression())],
        ...     id_col="id", cv=5,
        ... )
        >>> stack.fit(X, y).predict_proba(X)
    """

    _is_clf = True

    def _default_final_estimator(self) -> Any:
        return LogisticRegression()

    @if_final_estimator_has("predict_proba")
    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict class probabilities with each row's out-of-sample path.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, n_classes)``.
        """
        check_is_fitted(self)
        return self._route(X, ids, "predict_proba")

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Mean accuracy of the routed predictions."""
        from sklearn.metrics import accuracy_score

        return accuracy_score(y, self.predict(X, ids=ids), sample_weight=sample_weight)


class OOSStackingRegressor(RegressorMixin, _OOSStackingBase):
    """Out-of-sample stacking regressor with nested cross-fitting.

    See ``OOSStackingClassifier`` for the fold scheme and the leakage
    guarantee; the meta-model defaults to ``RidgeCV()`` and base
    estimators contribute their ``predict`` output.

    Args:
        estimators: List of ``(name, estimator)`` base regressors.
        final_estimator: Meta regressor; defaults to ``RidgeCV()``.
        id_col: Column name or index for unique identifiers, or None.
        cv: Number of folds (>= 3 when nested) or a partitioning splitter.
        random_state: Seed for the fold splitter.
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other.
        stratified: Ignored for regressors; accepted for API consistency.
        group_col: Column for group-aware fold splitting.
        stack_method: ``"auto"`` (``predict``) or a method name.
        passthrough: Also feed the original features to the meta-model.
        nested: Cross-fit the meta-model's training features (leak-free).
        scoring: Metrics on the out-of-sample stacked predictions.
        strict: Raise instead of warn when the out-of-sample guarantee
            would be broken or a metric name is unknown.

    Attributes:
        base_models_: Per base estimator, the list of fold models.
        base_general_models_: Per base estimator, the model fitted on all rows.
        named_estimators_: Name to general base model.
        meta_models_: Fold meta-models.
        final_estimator_: General meta-model (unseen IDs).
        id_to_fold_: Mapping from training ID to fold index.
        cv_results_: Overall and per-fold metrics of the OOS stacked predictions.
    """

    def _default_final_estimator(self) -> Any:
        return RidgeCV()

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """R^2 of the routed predictions."""
        from sklearn.metrics import r2_score

        return r2_score(y, self.predict(X, ids=ids), sample_weight=sample_weight)
