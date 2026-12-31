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

from ._metrics import check_computable, compute_fold_metrics, resolve_scoring
from ._new_rows import AverageModel, averages, check_new_rows
from ._parallel import run_tasks
from ._prediction import (
    align_proba,
    assemble,
    dispatch_predict,
    drop_unscored,
    metric_scores,
    routing_stats,
)
from ._refresh import group_fold_map
from ._routing import id_keys, migrate_fitted_state, split_units, unit_codes
from ._rows import fit_rows, plan_time_folds, predict_rows, route_rows
from ._sklearn import WrapperTagsMixin, if_final_estimator_has
from ._splits import _FixedSplitter
from ._time import UNSCORED, TimeFolds
from ._validation import (
    reset_fitted_state,
    validate_target,
)

_STACK_METHODS = ("auto", "predict_proba", "decision_function", "predict")


class _OOSStackingBase(WrapperTagsMixin, MetaEstimatorMixin, BaseEstimator):
    """Shared implementation of the OOS stacking estimators."""

    _supports_time_folds = True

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
        new_rows: str = "global",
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
        self.new_rows = new_rows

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
        check_new_rows(self)
        rows = fit_rows(self, X, ids)
        X_features, id_array, groups = rows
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
        n_samples = len(X_features)
        timed = isinstance(self.cv, TimeFolds)
        if timed:
            splits = plan_time_folds(self, rows)
            self.cv_strategy_ = self.cv
            fold_of_row = np.full(n_samples, UNSCORED)
            for k, (_train, test) in enumerate(splits):
                fold_of_row[test] = k
        else:
            temp = _OOSBase(
                estimator=final,
                cv=self.cv,
                random_state=self.random_state,
                stratified=self.stratified,
                group_col=self.group_col,
                strict=self.strict,
            )
            splits = temp._make_splits(rows, y_arr)
            self.cv_strategy_ = _FixedSplitter(splits)
            fold_of_row = self._fold_assignment(splits, n_samples, id_array, groups)
        n_folds = len(splits)
        if timed and n_folds < 2:
            raise ValueError("Stacking needs at least 2 time folds")
        if self.nested and n_folds < 3 and not timed:
            raise ValueError(
                "Nested stacking needs at least 3 folds (the inner fits for outer fold k "
                f"exclude two folds); got {n_folds}."
            )
        if not self.nested and not timed:
            message = (
                "nested=False trains each fold's meta-model on base predictions made by "
                "models that saw that fold's targets (second-order leakage), so the "
                "out-of-sample stacked predictions of training rows are optimistic."
            )
            if self.strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=2)

        fold_rows = [np.flatnonzero(fold_of_row == k) for k in range(n_folds)]
        if timed:
            train_rows = [train for train, _test in splits]
            general_rows = self._time_plan_.get("general_rows")
            # Rows for the meta-models: base predictions of earlier folds, which
            # were made without the fold itself. The first fold has none
            self._time_plan_["first_scored"] = 1
            units = unit_codes(id_array, groups)
            meta_rows: list[Any] = [None]
            for k in range(1, n_folds):
                earlier = (fold_of_row >= 0) & (fold_of_row < k)
                meta_rows.append(np.flatnonzero(earlier & ~np.isin(units, units[fold_rows[k]])))
                if len(meta_rows[k]) == 0:
                    raise ValueError(
                        f"The meta-model of time fold {k} has no training rows: every earlier "
                        "row belongs to an ID or group that is in the fold as well."
                    )
            general_meta_rows = np.flatnonzero(fold_of_row >= 0)
        else:
            train_rows = [np.flatnonzero(fold_of_row != k) for k in range(n_folds)]
            general_rows = None
            meta_rows = train_rows
            general_meta_rows = np.arange(n_samples)
        self.id_to_fold_ = dict(zip(id_keys(id_array), fold_of_row.tolist(), strict=True))
        self.group_to_fold_ = None if groups is None else group_fold_map(groups, fold_rows)
        self.named_estimators_ = {}
        self.stack_methods_ = []
        self.base_models_ = []
        self.base_general_models_ = []

        def fit_base(est: Any, train: np.ndarray | None) -> Any:
            """Base model fitted on the ``train`` rows, or on all of them."""
            model = clone(est)
            if train is None:
                model.fit(X_features, y_arr)
            else:
                model.fit(X_features.iloc[train], y_arr[train])
            return model

        def fit_and_score(est: Any, method: str, k: int) -> tuple[Any, np.ndarray]:
            """Base model without fold ``k``, and its output for fold ``k``."""
            model = fit_base(est, train_rows[k])
            return model, self._base_output(model, method, X_features.iloc[fold_rows[k]])

        # Outer level: base fold models (fit without fold k) and general models
        Z_outer_parts = []
        for name, est in self.estimators or []:
            method = self._resolve_method(est)
            self.stack_methods_.append(method)
            tasks: list[Any] = [partial(fit_and_score, est, method, k) for k in range(n_folds)]
            if self.new_rows == "global":
                tasks.insert(0, partial(fit_base, est, general_rows))
            fitted = run_tasks(tasks, self.n_jobs)
            folds = fitted[-n_folds:]
            general = fitted[0] if self.new_rows == "global" else None
            fold_models = [model for model, _out in folds]
            z = np.full((n_samples, folds[0][1].shape[1]), np.nan)
            for held_out, (_model, out) in zip(fold_rows, folds, strict=True):
                z[held_out] = out
            self.base_models_.append(fold_models)
            self.base_general_models_.append(general)
            self.named_estimators_[name] = general
            Z_outer_parts.append(z)
        Z_outer = np.hstack(Z_outer_parts)

        # Meta level: fold-k meta-model trained on rows outside fold k
        Z_inner = None
        if self.nested and not timed:
            Z_inner = self._inner_meta_features(X_features, y_arr, fold_rows)

        def fit_meta(k: int | None) -> Any:
            """Meta-model without fold ``k``, or the general one."""
            rows = general_meta_rows if k is None else meta_rows[k]
            if rows is None:
                return None
            Z_train = Z_outer[rows] if k is None or Z_inner is None else Z_inner[k]
            model = clone(final)
            model.fit(self._meta_input(Z_train, X_features.iloc[rows]), y_arr[rows])
            return model

        which = [None, *range(n_folds)] if self.new_rows == "global" else [*range(n_folds)]
        fitted_meta = run_tasks([partial(fit_meta, k) for k in which], self.n_jobs)
        self.meta_models_ = fitted_meta[-n_folds:]
        self.final_estimator_: Any = fitted_meta[0] if self.new_rows == "global" else None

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
        scores: np.ndarray | None = None
        fold_indices = np.full(n_samples, UNSCORED)
        resolved = resolve_scoring(self.scoring, self._is_clf, strict=self.strict)
        classes = getattr(self, "classes_", None)
        if self._is_clf:
            meta = self.meta_models_[-1]  # with time folds, the first one is None
            check_computable(self.scoring, resolved, meta, classes, strict=self.strict)
        per_fold: list[dict[str, float]] = []
        for k, rows in enumerate(fold_rows):
            meta = self.meta_models_[k]
            if meta is None:  # first time fold
                per_fold.append({})
                continue
            meta_X = self._meta_input(Z_outer[rows], X_features.iloc[rows])
            p = np.asarray(meta.predict(meta_X))
            pred_parts.append((rows, p))
            fold_scores = metric_scores(meta, meta_X, self.classes_) if self._is_clf else None
            if fold_scores is not None:
                if scores is None:
                    scores = np.full((n_samples, *fold_scores.shape[1:]), np.nan)
                scores[rows] = fold_scores
            fold_indices[rows] = k
            per_fold.append(
                compute_fold_metrics(
                    y_arr[rows], p, fold_scores, self._is_clf, resolved, classes=classes
                )
            )
        preds = assemble(n_samples, pred_parts)
        scored = np.flatnonzero(fold_indices >= 0)
        y_scored, preds_scored, _w = drop_unscored(preds, y_arr, None)
        overall = compute_fold_metrics(
            y_scored,
            preds_scored,
            None if scores is None else scores[scored],
            self._is_clf,
            resolved,
            classes=classes,
        )
        self.cv_results_ = {"overall": overall, "folds": per_fold}
        self._row_labels_ = X_features.index.to_numpy()
        self._oos_ids_ = id_array
        self._oos_preds_ = preds
        self._oos_probs_ = None if scores is None or scores.ndim == 1 else scores
        self._oos_folds_ = fold_indices

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _route(self, X: Any, ids: Any | None, method: str | None) -> np.ndarray:
        """Send each row through its fold path (or the general path).

        Returns the output of the meta-model's ``method``, or the
        meta-features if ``method`` is None.
        """
        check_is_fitted(self)
        rows = predict_rows(self, X, ids)
        folds = route_rows(self, rows)
        self.last_routing_ = routing_stats(folds, len(self.meta_models_), self.new_rows)
        paths = [_Path(self, k, method) for k in range(len(self.meta_models_))]
        if not averages(self):
            return dispatch_predict(paths, _Path(self, -1, method), rows.features, folds, "run")
        if method != "predict" or not self._is_clf:
            return dispatch_predict(paths, AverageModel(paths), rows.features, folds, "run")
        # Labels cannot be averaged: new rows follow from the mean probabilities
        voters = [_MetaPredictor(self, k) for k in range(len(paths))]
        return dispatch_predict(
            voters, AverageModel(voters, self.classes_), rows.features, folds, "predict"
        )

    @property
    def general_model_(self) -> Any:
        """The general meta-model; None with ``new_rows="average"``."""
        return self.final_estimator_

    def transform(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Return the meta-features each row is scored with (routed like ``predict``).

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Meta-feature matrix (base predictions, plus the original
            features when ``passthrough=True``).
        """
        return self._route(X, ids, None)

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

    def get_oos_predictions(self) -> pd.DataFrame:
        """Return the out-of-sample stacked predictions computed during ``fit``.

        They equal ``predict`` (and ``predict_proba``) on the training data.
        The rows are in the order of the training data and keep its index.
        With ``TimeFolds``, rows without a prediction are missing.

        Returns:
            DataFrame with the columns ``id``, ``fold`` and ``prediction``
            and, for classifiers whose final estimator has ``predict_proba``,
            ``probability_<class>`` for every class.
        """
        from ._estimators import oos_frame, take_rows

        check_is_fitted(self)
        if not hasattr(self, "_oos_preds_"):
            raise ValueError(
                "The OOS predictions were not saved, because format='skops' cannot store the "
                "index of the training data. Use format='joblib' or a plain index."
            )
        rows = np.flatnonzero(self._oos_folds_ >= 0)
        # Stacks saved by 1.1.0 have no labels
        labels = getattr(self, "_row_labels_", np.arange(len(self._oos_ids_)))
        return oos_frame(
            pd.Index(labels)[rows],
            self._oos_ids_[rows],
            self._oos_folds_[rows],
            self._oos_preds_[rows],
            take_rows(self._oos_probs_, rows),
            getattr(self, "classes_", None),
        )


class _Path:
    """Base models and meta-model of one fold (-1: the general ones)."""

    def __init__(self, stack: _OOSStackingBase, fold: int, method: str | None) -> None:
        self.stack, self.fold, self.method = stack, fold, method

    def run(self, X: pd.DataFrame) -> np.ndarray:
        """Meta-features of the rows, or the meta-model's output for them."""
        stack, fold = self.stack, self.fold
        general = fold == -1
        parts = [
            stack._base_output(
                stack.base_general_models_[b] if general else stack.base_models_[b][fold], method, X
            )
            for b, method in enumerate(stack.stack_methods_)
        ]
        meta_X = stack._meta_input(np.hstack(parts), X)
        if self.method is None:
            return meta_X
        meta = stack.final_estimator_ if general else stack.meta_models_[fold]
        out = np.asarray(getattr(meta, self.method)(meta_X))
        if self.method == "predict_proba":
            return align_proba(out, meta.classes_, stack.classes_)
        return out


class _MetaPredictor:
    """One fold path as a classifier."""

    def __init__(self, stack: _OOSStackingBase, fold: int) -> None:
        self._stack, self._fold = stack, fold
        self.classes_ = stack.classes_
        if hasattr(stack.meta_models_[fold], "predict_proba"):
            self.predict_proba = _Path(stack, fold, "predict_proba").run

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _Path(self._stack, self._fold, "predict").run(X)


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
        new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
            is one general model trained on all rows. ``"average"`` is the mean
            of the fold models; no general model is trained.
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

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return accuracy_score(y_scored, preds, sample_weight=weight)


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
        new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
            is one general model trained on all rows. ``"average"`` is the mean
            of the fold models; no general model is trained.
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

        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return r2_score(y_scored, preds, sample_weight=weight)
