"""Convenience functions for out-of-sample workflows.

Provides ``predict_oos`` for one-shot OOS predictions and ``oos_pipeline``
for chaining OOS transformers with an OOS estimator while sharing fold
configuration.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ._routing import migrate_pipeline_state, route_ids


def predict_oos(
    estimator: Any,
    X: Any,
    y: Any,
    *,
    id_col: str | int | None = "id",
    ids: Any | None = None,
    cv: int | Any = 5,
    random_state: int | None = None,
    stratified: bool = True,
    scoring: str | list[str] | dict[str, Any] | None = None,
    verbose: int = 0,
    group_col: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Fit and return out-of-sample predictions in one call.

    Constructs a temporary OOS wrapper, fits it, extracts results in
    original row order, and discards the model. Use this when you only
    need the OOS predictions and don't need the fitted model.

    Args:
        estimator: Any scikit-learn-compatible estimator.
        X: Training data, optionally containing the ID column.
        y: Target values.
        id_col: Column name or index for unique identifiers, or None.
        ids: Explicit ID array when X does not contain an ID column.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for fold splitting.
        stratified: Use StratifiedKFold for binary classification.
        scoring: Metrics to compute. Same format as ``OOSClassifier.scoring``.
        verbose: Verbosity level. 0 = silent, 1 = progress bar.
        group_col: Column name for group-aware fold splitting.
        strict: Raise instead of warn when the CV splitter breaks the
            out-of-sample guarantee or a metric name is unknown.

    Returns:
        Dict with the following keys, all in **original row order**
        (``result[i]`` corresponds to ``X[i]``) as long as the splitter holds
        every row out exactly once (always true for integer ``cv``; a custom
        splitter such as ``TimeSeriesSplit`` that never holds some rows out
        yields only the held-out rows, sorted by row position — use
        ``"ids"`` to align them):

        - ``"predictions"`` — OOS predictions (ndarray)
        - ``"probabilities"`` — OOS probabilities, classifiers only (ndarray or None)
        - ``"ids"`` — sample IDs (ndarray)
        - ``"fold_indices"`` — which fold model made each prediction (ndarray)
        - ``"cv_results"`` — overall and per-fold metrics (dict)

    Examples:
        >>> from outofsample import predict_oos
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> result = predict_oos(RandomForestClassifier(), X, y, id_col="id", cv=5)
        >>> result["predictions"]  # OOS predictions in original row order
    """
    from ._estimators import OOSModel

    wrapper = OOSModel(
        estimator,
        id_col=id_col,
        cv=cv,
        random_state=random_state,
        stratified=stratified,
        scoring=scoring,
        verbose=verbose,
        group_col=group_col,
        strict=strict,
    )
    wrapper.fit(X, y, ids=ids)

    oos = wrapper.get_oos_predictions()

    # Reorder from fold order to original row order
    # oos_index_ contains the original row indices for each fold
    all_orig_indices = np.concatenate(wrapper.oos_index_)
    sort_order = np.argsort(all_orig_indices)

    result: dict[str, Any] = {
        "predictions": oos["predictions"][sort_order],
        "ids": oos["ids"][sort_order],
        "fold_indices": oos["fold_indices"][sort_order],
        "cv_results": wrapper.cv_results_,
        "probabilities": None,
    }

    if "probabilities" in oos:
        result["probabilities"] = oos["probabilities"][sort_order]

    return result


class OOSPipeline:
    """Chain OOS transformers with a final OOS estimator.

    Shares ``id_col``, ``group_col``, ``cv``, and ``random_state`` across
    all steps so fold assignments are consistent. Transformer steps use
    ``OOSTransformer``; the final step uses ``OOSClassifier``,
    ``OOSRegressor``, or any OOS wrapper.

    Each transformer step calls ``fit_transform`` during ``fit()``,
    passing the OOS-transformed features to the next step. The final
    step calls ``fit``. At predict time, each transformer calls
    ``transform`` and the final step calls ``predict``.

    **Target-dependent steps (nested cross-fitting).** A fold transformer
    is fitted on the other folds, so with plain chaining the features the
    final fold model ``k`` trains on were produced by transformers that saw
    fold ``k``'s targets. For a target-dependent step (e.g. ``TargetEncoder``)
    that is second-order leakage. With ``nested="auto"`` (default) such
    steps are cross-fitted in a nested way: for every outer fold ``k`` the
    chain from the first target-dependent step onwards is refitted on the
    rows outside fold ``k``, with inner cross-fitting over the remaining
    outer folds producing the training features of downstream steps and of
    final fold model ``k``. A training row of fold ``k`` is then predicted
    through that per-fold chain and final fold model ``k``, so no model on
    its prediction path has seen fold ``k``'s targets, directly or through
    features. Unseen IDs keep the regular path (fold-OOS chaining over all
    rows, then the general models). Steps before the first target-dependent
    step are not nested (they never see the target).

    Cost: each nested step is fitted ``K * K`` extra times (``K - 1`` inner
    fits plus one refit on the outer training rows, per outer fold) on
    about ``(K - 1) / K`` of the rows, in addition to the regular ``K + 1``
    fits. Pipelines without target-dependent steps are unaffected.

    Target dependence is detected from the scikit-learn ``target_tags``
    tag or a required ``y`` in ``fit``. Transformers that accept ``y=None``
    but use ``y`` when given (e.g. ``SelectKBest``) are not detected; pass
    ``nested=True`` to nest every step. Nesting requires the final step to
    be a plain estimator, ``OOSClassifier`` or ``OOSRegressor`` and a CV
    splitter that holds every row out exactly once (any integer ``cv``);
    otherwise, and with ``nested=False``, target-dependent steps raise
    under ``strict=True`` (warn with ``strict=False``). The step objects
    passed in ``steps`` are never modified; fitted copies live in
    ``transformers_``, ``fold_chains_`` and ``final_estimator_``.

    Args:
        steps: List of ``(name, estimator)`` tuples. All steps except
            the last must be sklearn transformers (wrapped in
            ``OOSTransformer`` automatically). The last step must be
            an sklearn estimator (wrapped in ``OOSClassifier`` or
            ``OOSRegressor`` automatically).
        id_col: Shared ID column for all steps.
        cv: Shared number of folds for all steps.
        random_state: Shared seed for all steps.
        group_col: Shared group column for all steps.
        stratified: Use stratified folds for classifiers.
        scoring: Metrics for the final estimator.
        strict: Shared ``strict`` flag for all steps (see ``OOSClassifier``).
        nested: ``"auto"`` (default) nests from the first target-dependent
            step, ``True`` nests every transformer step, ``False`` never
            nests (target-dependent steps then raise under ``strict``).

    Attributes:
        transformers_: ``(name, OOSTransformer)`` pairs of the regular chain.
        final_estimator_: The fitted final OOS wrapper.
        nested_from_: Index of the first nested step, or None.
        fold_chains_: Per outer fold, the transformers of the nested steps
            refitted on the rows outside that fold (empty when not nested).

    Examples:
        >>> from outofsample import OOSPipeline
        >>> from sklearn.preprocessing import StandardScaler, TargetEncoder
        >>> from sklearn.ensemble import GradientBoostingClassifier
        >>>
        >>> pipe = OOSPipeline(
        ...     steps=[
        ...         ("encoder", TargetEncoder()),  # nested cross-fitting
        ...         ("clf", GradientBoostingClassifier()),
        ...     ],
        ...     id_col="id", cv=5,
        ... )
        >>> pipe.fit(X, y)
        >>> predictions = pipe.predict(X)
    """

    def __init__(
        self,
        steps: list[tuple[str, Any]],
        *,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        group_col: str | None = None,
        stratified: bool = True,
        scoring: str | list[str] | dict[str, Any] | None = None,
        strict: bool = True,
        nested: bool | str = "auto",
    ) -> None:
        """Initialize the OOS pipeline.

        Args:
            steps: List of ``(name, estimator)`` tuples.
            id_col: Shared ID column.
            cv: Shared fold count.
            random_state: Shared seed.
            group_col: Shared group column.
            stratified: Stratify folds for classifiers.
            scoring: Metrics for the final step.
            strict: Shared ``strict`` flag for all steps.
            nested: Nested cross-fitting mode: ``"auto"``, ``True`` or ``False``.
        """
        if len(steps) < 1:
            raise ValueError("Pipeline must have at least one step")
        self.steps = steps
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.group_col = group_col
        self.stratified = stratified
        self.scoring = scoring
        self.strict = strict
        self.nested = nested

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        migrate_pipeline_state(self)

    def fit(self, X: Any, y: Any, *, ids: Any | None = None, **fit_params: Any):
        """Fit all steps sequentially.

        Transformer steps use ``fit_transform`` to produce OOS features.
        The final step uses ``fit``. Target-dependent steps are nested
        (see the class docstring).

        Args:
            X: Training data with ID (and optionally group) columns.
            y: Target values.
            ids: Explicit ID array.
            **fit_params: Passed to the final estimator's fit.

        Returns:
            self
        """
        from ._calibration import OOSCalibratedClassifier
        from ._estimators import OOSModel, _OOSBase
        from ._intervals import OOSConformalRegressor
        from ._transformer import OOSTransformer
        from ._validation import extract_ids_and_features, validate_target

        if self.nested not in ("auto", True, False):
            raise ValueError(f"nested must be 'auto', True or False, got {self.nested!r}")

        # Pre-compute fold assignments once so all steps use identical splits
        X_features, id_array, _ = extract_ids_and_features(X, self.id_col, ids=ids)
        y_arr = validate_target(y)

        groups = None
        if (
            self.group_col is not None
            and isinstance(X_features, pd.DataFrame)
            and self.group_col in X_features.columns
        ):
            groups = X_features[self.group_col].to_numpy()

        # Use a temporary _OOSBase to resolve the splitter
        _final_name, final_est = self.steps[-1]
        temp = _OOSBase(
            estimator=final_est,
            cv=self.cv,
            random_state=self.random_state,
            stratified=self.stratified,
            group_col=self.group_col,
            strict=self.strict,
        )
        splitter, split_groups = temp._get_splitter(X_features, y_arr, id_array, groups)
        if split_groups is not None:
            splits = list(splitter.split(X_features, y_arr, groups=split_groups))
        else:
            splits = list(splitter.split(X_features, y_arr))

        # Create a fixed splitter that yields these exact splits
        fixed_cv = _FixedSplitter(splits)

        nested_from = self._resolve_nesting(final_est, splits, len(X_features))

        self.transformers_ = []
        self.nested_from_ = nested_from
        self.fold_chains_: list[list[Any]] = []
        X_current = X
        # Pure (ID/group-free) OOS output of every transformer step
        step_outputs: list[np.ndarray] = []

        # Fit transformer steps (all except last)
        for name, est in self.steps[:-1]:
            oos_t = OOSTransformer(
                estimator=est,
                id_col=self.id_col,
                cv=fixed_cv,
                random_state=self.random_state,
                group_col=self.group_col,
                strict=self.strict,
            )
            X_transformed = oos_t.fit_transform(X_current, y_arr, ids=ids)
            step_outputs.append(X_transformed)

            # Rebuild DataFrame with ID/group columns for next step
            if isinstance(X_current, pd.DataFrame):
                X_next = pd.DataFrame(
                    X_transformed,
                    columns=[f"{name}_{i}" for i in range(X_transformed.shape[1])],
                )
                if self.id_col is not None and self.id_col in X_current.columns:
                    X_next[self.id_col] = X_current[self.id_col].array
                if self.group_col is not None and self.group_col in X_current.columns:
                    X_next[self.group_col] = X_current[self.group_col].array
                X_current = X_next
            else:
                X_current = X_transformed

            self.transformers_.append((name, oos_t))

        fold_features = None
        if nested_from is not None:
            if nested_from == 0:
                start = self._drop_group(X_features)
            else:
                start = self._stage_frame(step_outputs[nested_from - 1], nested_from)
            fold_features = self._fit_fold_chains(start, y_arr, id_array, splits, nested_from)

        # Fit final estimator — detect already-OOS wrappers to avoid double-folding
        from ._conformal_classifier import OOSConformalClassifier
        from ._cqr import OOSConformalQuantileRegressor

        oos_wrappers = (
            OOSCalibratedClassifier,
            OOSConformalRegressor,
            OOSConformalQuantileRegressor,
            OOSConformalClassifier,
            _OOSBase,
        )
        if isinstance(final_est, oos_wrappers):
            # Configure a clone with the shared fold setup; the step object
            # passed by the caller is left untouched
            self.final_estimator_ = clone(final_est).set_params(
                cv=fixed_cv,
                id_col=self.id_col,
                group_col=self.group_col,
                random_state=self.random_state,
                strict=self.strict,
            )
        else:
            # Raw sklearn estimator — wrap in OOSModel
            self.final_estimator_ = OOSModel(
                final_est,
                stratified=self.stratified,
                scoring=self.scoring,
                id_col=self.id_col,
                cv=fixed_cv,
                random_state=self.random_state,
                group_col=self.group_col,
                strict=self.strict,
            )
        if fold_features is not None:
            self.final_estimator_._fit_impl(
                X_current, y_arr, ids=ids, _fold_features=fold_features, **fit_params
            )
        else:
            self.final_estimator_.fit(X_current, y_arr, ids=ids, **fit_params)

        return self

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)

    # ------------------------------------------------------------------
    # Nested cross-fitting
    # ------------------------------------------------------------------

    def _resolve_nesting(self, final_est: Any, splits: list, n_samples: int) -> int | None:
        """Index of the first step to nest, or None (raising/warning if unsafe)."""
        from ._estimators import OOSClassifier, OOSRegressor, _OOSBase

        transformer_steps = self.steps[:-1]
        target_steps = [i for i, (_n, est) in enumerate(transformer_steps) if _requires_target(est)]
        if self.nested is True:
            nested_from: int | None = 0 if transformer_steps else None
        elif self.nested == "auto":
            nested_from = target_steps[0] if target_steps else None
        else:
            nested_from = None
        if nested_from is None:
            self._check_supervised_steps(target_steps, "nested=False")
            return None

        reason = None
        nestable_final = isinstance(final_est, (OOSClassifier, OOSRegressor)) or not (
            isinstance(final_est, _OOSBase) or _is_oos_composite(final_est)
        )
        if not nestable_final:
            reason = f"a {type(final_est).__name__} final step"
        else:
            held_out = np.concatenate([oos for _train, oos in splits]) if splits else np.array([])
            if len(held_out) != n_samples or len(np.unique(held_out)) != n_samples:
                reason = "a CV splitter that does not hold every row out exactly once"
        if reason is None:
            return nested_from
        if self.nested is True:
            raise ValueError(f"nested=True is not supported with {reason}.")
        self._check_supervised_steps(target_steps, f"nesting is not supported with {reason}")
        return None

    def _fit_fold_chains(
        self,
        start: pd.DataFrame,
        y_arr: np.ndarray,
        id_array: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        nested_from: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Refit the nested steps per outer fold; return final-model features.

        For outer fold ``k`` the nested steps are fitted on the rows outside
        fold ``k`` with inner cross-fitting over the remaining outer folds,
        so the inner OOS features (the training features of downstream steps
        and of final fold model ``k``) never depend on fold ``k``'s targets.
        The refitted step transformers form ``fold_chains_[k]`` and produce
        fold ``k``'s own features.

        Args:
            start: Pure feature frame entering the first nested step (all rows).
            y_arr: Target array.
            id_array: Training IDs.
            splits: Outer ``(train_idx, oos_idx)`` splits.
            nested_from: Index of the first nested step.

        Returns:
            One ``(X_train, X_oos)`` feature pair per outer fold.
        """
        from ._transformer import OOSTransformer

        n_samples = len(start)
        fold_features = []
        for k, (train_idx, oos_idx) in enumerate(splits):
            # Inner folds: the other outer folds, re-indexed into train_idx
            position = np.full(n_samples, -1)
            position[train_idx] = np.arange(len(train_idx))
            inner_splits = []
            for j, (_train_j, oos_j) in enumerate(splits):
                if j == k:
                    continue
                inner_oos = position[oos_j]
                in_oos = np.zeros(len(train_idx), dtype=bool)
                in_oos[inner_oos] = True
                inner_splits.append((np.flatnonzero(~in_oos), inner_oos))
            inner_cv = _FixedSplitter(inner_splits)

            X_train = start.iloc[train_idx].reset_index(drop=True)
            X_oos = start.iloc[oos_idx].reset_index(drop=True)
            chain = []
            for step in range(nested_from, len(self.steps) - 1):
                inner = OOSTransformer(
                    estimator=self.steps[step][1], id_col=None, cv=inner_cv, strict=self.strict
                )
                train_out = inner.fit_transform(X_train, y_arr[train_idx], ids=id_array[train_idx])
                fitted = inner.general_model_
                chain.append(fitted)
                X_train = self._stage_frame(train_out, step + 1)
                X_oos = self._stage_frame(_dense(fitted.transform(X_oos)), step + 1)
            self.fold_chains_.append(chain)
            fold_features.append((X_train.to_numpy(), X_oos.to_numpy()))
        return fold_features

    def _stage_frame(self, arr: np.ndarray, stage: int) -> pd.DataFrame:
        """Frame entering step ``stage`` (columns named after the previous step)."""
        name = self.steps[stage - 1][0]
        arr = np.asarray(arr)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr, columns=[f"{name}_{i}" for i in range(arr.shape[1])])

    def _drop_group(self, X_features: pd.DataFrame) -> pd.DataFrame:
        if self.group_col is not None and self.group_col in X_features.columns:
            return X_features.drop(columns=[self.group_col])
        return X_features

    def _final_input(self, X: Any, ids: Any | None) -> tuple[Any, Any]:
        """Features and IDs to pass to the final estimator for prediction."""
        if not getattr(self, "fold_chains_", None):
            return self._transform_steps(X, ids=ids), ids
        from ._prediction import dispatch_predict
        from ._validation import extract_ids_and_features

        nested_from = self.nested_from_
        assert nested_from is not None  # set whenever fold_chains_ is non-empty
        X_features, id_array, _ = extract_ids_and_features(X, self.id_col, ids=ids)
        current: pd.DataFrame = self._drop_group(X_features)
        # Regular (non-nested) prefix steps, routed by ID as usual
        for stage in range(nested_from):
            _name, oos_t = self.transformers_[stage]
            out = dispatch_predict(
                oos_t.models_,
                oos_t.general_model_,
                _as_fitted_frame(current, oos_t),
                oos_t.id_to_fold_,
                id_array,
                "transform",
            )
            current = self._stage_frame(out, stage + 1)

        fold_of = route_ids(self.final_estimator_.id_to_fold_, id_array)
        pieces: dict[int, np.ndarray] = {}
        for fold in np.unique(fold_of):
            rows = np.flatnonzero(fold_of == fold)
            part = current.iloc[rows].reset_index(drop=True)
            for offset, stage in enumerate(range(nested_from, len(self.steps) - 1)):
                if fold == -1:
                    oos_t = self.transformers_[stage][1]
                    out = _dense(oos_t.general_model_.transform(_as_fitted_frame(part, oos_t)))
                else:
                    out = _dense(self.fold_chains_[fold][offset].transform(part))
                part = self._stage_frame(out, stage + 1)
            pieces[int(fold)] = part.to_numpy()
        width = next(iter(pieces.values())).shape[1]
        final_features = np.empty((len(id_array), width))
        for fold, values in pieces.items():
            final_features[fold_of == fold] = values
        final = self.final_estimator_
        names = getattr(final, "feature_names_in_", None)
        if names is not None and all(isinstance(c, str) for c in names):
            return pd.DataFrame(final_features, columns=[str(c) for c in names]), id_array
        return pd.DataFrame(final_features), id_array

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X through all steps and predict.

        Args:
            X: Input data with ID/group columns.
            ids: Explicit ID array.

        Returns:
            Predictions from the final estimator.
        """
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.predict(X_current, ids=ids_current)

    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X through all steps and predict probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Probability estimates from the final estimator.
        """
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.predict_proba(X_current, ids=ids_current)

    def score(self, X: Any, y: Any, *, ids: Any | None = None) -> float:
        """Transform and score.

        Args:
            X: Input data.
            y: True targets/labels.
            ids: Explicit ID array.

        Returns:
            Score from the final estimator.
        """
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.score(X_current, y, ids=ids_current)

    def predict_interval(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Transform X and predict intervals (OOSConformalRegressor final step).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_interval.

        Returns:
            Array of shape ``(n_samples, 2)`` with [lower, upper].
        """
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.predict_interval(X_current, ids=ids_current, **kwargs)

    def coverage(self, X: Any, y: Any, *, ids: Any | None = None, **kwargs: Any) -> float:
        """Transform X and compute coverage (conformal final step)."""
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.coverage(X_current, y, ids=ids_current, **kwargs)

    def interval_width(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X and compute interval widths (OOSConformalRegressor final step)."""
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.interval_width(X_current, ids=ids_current)

    def predict_set(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> Any:
        """Transform X and predict conformal sets (OOSConformalClassifier final step).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_set.

        Returns:
            Prediction-set membership matrix (or label lists).
        """
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.predict_set(X_current, ids=ids_current, **kwargs)

    def set_size(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Transform X and return prediction-set sizes (OOSConformalClassifier final step)."""
        X_current, ids_current = self._final_input(X, ids)
        return self.final_estimator_.set_size(X_current, ids=ids_current, **kwargs)

    def _transform_steps(self, X: Any, *, ids: Any | None = None) -> Any:
        """Run X through all transformer steps of the regular chain.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Transformed features with ID/group columns preserved.
        """
        X_current = X
        for name, oos_t in self.transformers_:
            X_transformed = oos_t.transform(X_current, ids=ids)
            if isinstance(X_current, pd.DataFrame):
                X_next = pd.DataFrame(
                    X_transformed,
                    columns=[f"{name}_{i}" for i in range(X_transformed.shape[1])],
                )
                if self.id_col is not None and self.id_col in X_current.columns:
                    X_next[self.id_col] = X_current[self.id_col].array
                if self.group_col is not None and self.group_col in X_current.columns:
                    X_next[self.group_col] = X_current[self.group_col].array
                X_current = X_next
            else:
                X_current = X_transformed
        return X_current

    def _check_supervised_steps(self, target_steps: list[int], why: str) -> None:
        """Refuse target-dependent transformer steps that are not nested.

        Without nesting, a transformer step produces each row's features with
        the fold transformer that held the row out, but that transformer was
        fitted on the other folds — including the rows the final estimator
        later holds out. For target-dependent transformers (e.g.
        ``TargetEncoder``) the features of fold k's training rows therefore
        encode fold k's targets, and fold k's OOS scores are optimistic
        (second-order leakage). Unsupervised transformers are unaffected.

        Args:
            target_steps: Indices of the target-dependent transformer steps.
            why: Why the steps are not nested (for the message).
        """
        for index in target_steps:
            name, est = self.steps[index]
            message = (
                f"Transformer step {name!r} ({type(est).__name__}) is fitted on the "
                f"target but is not cross-fitted in a nested way ({why}). Its OOS "
                "features for one fold's training rows come from transformers that saw "
                "the held-out fold's targets, so the final model's OOS predictions leak "
                "(second-order leakage). Use nested='auto' with a plain, OOSClassifier "
                "or OOSRegressor final step, or put target-dependent preprocessing "
                "inside the final estimator (e.g. an sklearn Pipeline as the last step)."
            )
            if self.strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=4)

    @property
    def cv_results_(self) -> dict:
        """Metrics from the final estimator."""
        return self.final_estimator_.cv_results_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the final estimator's most recent prediction call.

        Each fitted transformer step in ``transformers_`` records its own
        ``last_routing_`` as well (see ``OOSClassifier.last_routing_``).
        """
        return self.final_estimator_.last_routing_


def _is_oos_composite(estimator: Any) -> bool:
    """True for OOS wrappers that cannot take nested per-fold features."""
    from ._calibration import OOSCalibratedClassifier
    from ._conformal_classifier import OOSConformalClassifier
    from ._cqr import OOSConformalQuantileRegressor
    from ._intervals import OOSConformalRegressor

    composites = (
        OOSCalibratedClassifier,
        OOSConformalRegressor,
        OOSConformalQuantileRegressor,
        OOSConformalClassifier,
    )
    return isinstance(estimator, composites)


def _dense(out: Any) -> np.ndarray:
    """Dense 2-D array from a transformer output."""
    from scipy import sparse

    if sparse.issparse(out):
        out = out.toarray()
    out = np.asarray(out)
    return out.reshape(-1, 1) if out.ndim == 1 else out


def _as_fitted_frame(frame: pd.DataFrame, oos_t: Any) -> pd.DataFrame:
    """Label a pure feature frame the way an OOSTransformer's models were fitted."""
    names = getattr(oos_t, "feature_names_in_", None)
    if names is not None and len(names) == frame.shape[1]:
        return frame.set_axis([c if not isinstance(c, str) else str(c) for c in names], axis=1)
    return frame.set_axis(range(frame.shape[1]), axis=1)


def _requires_target(estimator: Any) -> bool:
    """True if a transformer needs ``y`` to fit (target-dependent).

    Uses the scikit-learn ``target_tags.required`` tag, falling back to a
    ``fit`` signature whose ``y`` parameter has no default. Transformers
    that accept ``y=None`` but use it when given (e.g. ``SelectKBest``)
    cannot be detected this way.
    """
    try:
        if estimator.__sklearn_tags__().target_tags.required:
            return True
    except (AttributeError, TypeError):
        pass
    try:
        params = inspect.signature(estimator.fit).parameters
    except (TypeError, ValueError):
        return False
    y_param = params.get("y")
    return y_param is not None and y_param.default is inspect.Parameter.empty


class _FixedSplitter:
    """CV splitter that yields pre-computed (train, test) index arrays.

    Used by OOSPipeline to ensure all steps use identical fold assignments.
    """

    def __init__(self, splits: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.splits = splits
        # Store expected row count for validation
        if splits:
            all_indices = np.concatenate([np.concatenate(s) for s in splits])
            self._n_samples = int(all_indices.max()) + 1
        else:
            self._n_samples = 0

    def split(self, X: Any = None, y: Any = None, groups: Any = None):
        """Yield pre-computed splits, validating row count if X is provided."""
        if X is not None and hasattr(X, "__len__") and len(X) != self._n_samples:
            raise ValueError(
                f"FixedSplitter expected {self._n_samples} samples but got {len(X)}. "
                "A pipeline step may have changed the number of rows."
            )
        yield from self.splits

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return len(self.splits)
