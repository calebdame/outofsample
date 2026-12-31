"""Out-of-sample transformer wrapper.

Provides ``OOSTransformer`` for wrapping any sklearn TransformerMixin
so that ``transform()`` output for each row comes from a transformer
that didn't see it during fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import MetaEstimatorMixin, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from ._estimators import _OOSBase
from ._prediction import dispatch_predict
from ._refresh import record_refresh_state, refresh_impl, row_fingerprints
from ._routing import id_keys
from ._validation import (
    extract_ids_and_features,
    reset_fitted_state,
    slice_fit_params,
    string_feature_names,
    training_id_kind,
    validate_target,
)


class OOSTransformer(TransformerMixin, MetaEstimatorMixin, _OOSBase):
    """K-fold out-of-sample transformer wrapper.

    Trains ``cv`` clones of the base transformer and ensures every row
    is transformed by a model that didn't see it during fit. A general
    transformer trained on all data handles unseen IDs.

    Primary use case: OOS feature engineering for stacking/blending,
    preventing information leakage in feature preprocessing pipelines.

    Sparse transformer outputs (e.g. ``OneHotEncoder`` with
    ``sparse_output=True``) are densified during fold assembly; for very
    high-cardinality encodings prefer ``sparse_output=False`` equivalents
    or reduce dimensionality first.

    Args:
        estimator: A scikit-learn-compatible transformer implementing
            ``fit`` and ``transform``.
        id_col: Column name or index for unique identifiers. None uses
            row indices.
        cv: Number of folds or a scikit-learn CV splitter.
        random_state: Seed for the internal fold splitter.
        verbose: Verbosity level. 0 = silent, 1 = progress bar.

    Attributes:
        models_: List of trained fold transformers.
        general_model_: Transformer trained on all data.
        id_to_fold_: Dict mapping ID to fold index.
        n_features_in_: Number of input features.
        feature_names_in_: Input feature names (only for string column names).
        last_routing_: Routing statistics of the most recent ``transform``
            call (see ``OOSClassifier.last_routing_``).

    Examples:
        >>> from outofsample import OOSTransformer
        >>> from sklearn.preprocessing import StandardScaler
        >>> oos_scaler = OOSTransformer(StandardScaler(), id_col="id", cv=5)
        >>> oos_scaler.fit(X, y)
        >>> X_oos = oos_scaler.transform(X)  # each row from its OOS fold
    """

    def __init__(
        self,
        estimator: Any = None,
        *,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        verbose: int = 0,
        group_col: str | None = None,
        strict: bool = True,
    ) -> None:
        """Initialize the OOS transformer wrapper.

        Args:
            estimator: Any sklearn-compatible transformer with fit/transform.
            id_col: Column name, positional index, or None for row indices.
            cv: Number of folds or an sklearn CV splitter instance.
            random_state: Seed for the internal fold splitter.
            verbose: 0 = silent, 1 = progress bar (requires tqdm).
            group_col: Column name for group-aware fold splitting.
            strict: If True (default), conditions that would silently produce
                in-sample predictions or drop requested metrics raise a
                ``ValueError``: a CV splitter that never holds some rows out
                or splits duplicate IDs or groups across folds, prediction IDs whose
                type differs from the training IDs, unknown metric names,
                and supervised transformer steps in ``OOSPipeline``. If
                False, these conditions only emit a ``UserWarning``.
        """
        super().__init__(
            estimator=estimator,
            id_col=id_col,
            cv=cv,
            random_state=random_state,
            stratified=False,
            verbose=verbose,
            scoring=None,
            group_col=group_col,
            strict=strict,
        )

    def fit(
        self, X: Any, y: Any = None, *, ids: Any | None = None, **fit_params: Any
    ) -> OOSTransformer:
        """Fit K fold transformers.

        Args:
            X: Input data, optionally containing the ID column.
            y: Target values. Optional for unsupervised transformers.
            ids: Explicit ID array when X does not contain an ID column.
            **fit_params: Passed to the underlying transformer's ``fit``.

        Returns:
            self
        """
        reset_fitted_state(self)
        X_features, id_array, _ = extract_ids_and_features(X, self.id_col, ids=ids)

        # y is optional for unsupervised transformers
        y_arr = validate_target(y) if y is not None else np.zeros(len(X_features))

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
                raise ValueError(f"group_col '{self.group_col}' not found in X.")

        # Store metadata
        self.n_features_in_ = X_features.shape[1]
        feature_names = string_feature_names(X_features)
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        # Determine splitter
        splitter, split_groups = self._get_splitter(X_features, y_arr, id_array, groups)
        self.cv_strategy_ = splitter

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

        # Train fold transformers
        self.models_ = []
        self.id_to_fold_ = {}
        self.oos_ids_ = []
        self.oos_index_ = []
        self.train_ids_ = []

        oos_transforms_result: np.ndarray | None = None
        train_indices: list[np.ndarray] = []

        for fold, (train_idx, oos_idx) in enumerate(iterator):
            train_indices.append(np.asarray(train_idx))
            model = clone(self.estimator)
            X_train = X_features.iloc[train_idx]
            X_oos = X_features.iloc[oos_idx]
            # Per-sample fit params (e.g. sample_weight) are sliced to the fold
            fold_fit_params = slice_fit_params(fit_params, n_samples, train_idx)
            if y is not None:
                model.fit(X_train, y_arr[train_idx], **fold_fit_params)
            else:
                model.fit(X_train, **fold_fit_params)
            self.models_.append(model)

            fold_oos_ids = id_array[oos_idx]
            self.train_ids_.append(id_array[train_idx])
            self.oos_ids_.append(fold_oos_ids)
            self.oos_index_.append(oos_idx)
            self.id_to_fold_.update(dict.fromkeys(id_keys(fold_oos_ids), fold))

            # OOS transform — write directly to pre-allocated array
            oos_transformed = model.transform(X_oos)
            # Sparse outputs (e.g. OneHotEncoder) are densified for assembly
            if sparse.issparse(oos_transformed):
                oos_transformed = oos_transformed.toarray()
            oos_transformed = np.asarray(oos_transformed)
            if oos_transformed.ndim == 1:
                oos_transformed = oos_transformed.reshape(-1, 1)
            if oos_transforms_result is None:
                # NaN marks rows a partial splitter never held out (instead of
                # uninitialized memory)
                oos_transforms_result = np.full((n_samples, oos_transformed.shape[1]), np.nan)
            oos_transforms_result[oos_idx] = oos_transformed

        oos_complete = self._check_oos_integrity(n_samples, groups, train_indices)
        record_refresh_state(
            self,
            row_fingerprints(
                X_features, id_array, groups, y_arr if y is not None else None, fit_params
            ),
            train_indices,
            n_samples,
            groups,
            oos_complete,
        )

        # Train general transformer on all data
        self.general_model_ = clone(self.estimator)
        if y is not None:
            self.general_model_.fit(X_features, y_arr, **fit_params)
        else:
            self.general_model_.fit(X_features, **fit_params)

        self._oos_transforms_ = oos_transforms_result

        # Empty cv_results_ for compatibility
        self.cv_results_ = {"overall": {}, "folds": []}

        return self

    def transform(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X using the appropriate fold transformer.

        Each row is routed to the fold transformer that didn't see it
        during training. Unseen IDs use the general transformer.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Transformed feature matrix.
        """
        check_is_fitted(self)
        # Drops group_col too, mirroring fit()
        X_features, id_array = self._extract_predict_features(X, ids)
        routing: dict[str, Any] = {}
        result = dispatch_predict(
            self.models_,
            self.general_model_,
            X_features,
            self.id_to_fold_,
            id_array,
            "transform",
            routing=routing,
        )
        self.last_routing_ = routing
        return result

    def refresh(
        self,
        X: Any,
        y: Any = None,
        *,
        ids: Any | None = None,
        strategy: str = "append",
        **fit_params: Any,
    ) -> OOSTransformer:
        """Add new rows and IDs without refitting every fold transformer.

        Same semantics as ``OOSClassifier.refresh``: ``X`` (and ``y`` for
        supervised transformers) must be the full updated training set, known
        IDs keep their fold, and ``strategy`` is ``"append"`` or ``"assign"``.
        Pass ``y`` exactly when it was passed to ``fit``.

        Args:
            X: Full updated training data.
            y: Full updated target, or None for unsupervised transformers.
            ids: Explicit ID array.
            strategy: ``"append"`` or ``"assign"``.
            **fit_params: Passed to the underlying transformer's ``fit``.

        Returns:
            self
        """
        return refresh_impl(self, X, y, ids=ids, strategy=strategy, fit_params=fit_params)

    def _refresh_outputs(
        self, X_features: pd.DataFrame, y_arr: np.ndarray | None, fold_rows: list[np.ndarray]
    ) -> None:
        """Recompute the cached OOS transforms after ``refresh``."""
        result: np.ndarray | None = None
        n = len(X_features)
        for model, rows in zip(self.models_, fold_rows, strict=True):
            if len(rows) == 0:
                continue
            out = model.transform(X_features.iloc[rows])
            if sparse.issparse(out):
                out = out.toarray()
            out = np.asarray(out)
            if out.ndim == 1:
                out = out.reshape(-1, 1)
            if result is None:
                result = np.full((n, out.shape[1]), np.nan)
            result[rows] = out
        self._oos_transforms_ = result
        self.cv_results_ = {"overall": {}, "folds": [{} for _ in fold_rows]}

    def fit_transform(
        self, X: Any, y: Any = None, *, ids: Any | None = None, **fit_params: Any
    ) -> np.ndarray:
        """Fit and return the OOS-transformed output.

        Returns the cached OOS transforms from fit rather than
        re-computing, guaranteeing bit-exact consistency.

        Args:
            X: Input data.
            y: Target values (optional).
            ids: Explicit ID array.
            **fit_params: Passed to the underlying transformer.

        Returns:
            OOS-transformed feature matrix in original row order.
        """
        self.fit(X, y, ids=ids, **fit_params)
        assert self._oos_transforms_ is not None  # populated by fit()
        return self._oos_transforms_

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return feature names from the general transformer.

        Delegates to the underlying transformer's ``get_feature_names_out``
        if available.

        Args:
            input_features: Ignored; present for sklearn API compatibility.

        Returns:
            Array of output feature name strings.
        """
        check_is_fitted(self)
        if hasattr(self.general_model_, "get_feature_names_out"):
            return self.general_model_.get_feature_names_out(input_features)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
