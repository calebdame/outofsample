"""Compatibility adapters for third-party libraries.

Provides ``SHAPWrapper`` for exposing OOS models to SHAP explainers
without adding SHAP as a dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._routing import as_id_array, route_ids
from ._rows import check_ids


class SHAPWrapper:
    """Adapter exposing OOS models for SHAP explainability.

    For IDs that were in the training data, SHAP values are computed using
    the fold model that held that sample out (true out-of-sample explanation).
    For unseen IDs, the general model is used.

    This wrapper can also be used to explain a single model directly via
    the ``model`` property or ``fold_model()`` method.

    Args:
        oos_model: A fitted OOSClassifier or OOSRegressor.

    Examples:
        >>> import shap
        >>> sw = SHAPWrapper(fitted_oos_model)

        Explain the general model:

        >>> explainer = shap.TreeExplainer(sw.model)
        >>> shap_values = explainer.shap_values(X)

        Explain a specific fold:

        >>> explainer = shap.TreeExplainer(sw.fold_model(0))

        Fold-aware SHAP values (each row explained by its OOS fold model):

        >>> shap_values = sw.shap_values(X, ids)
    """

    def __init__(self, oos_model: Any) -> None:
        check_is_fitted(oos_model)
        self._oos = oos_model

    @property
    def model(self) -> Any:
        """The general model (trained on all data)."""
        return self._oos.general_model_

    def fold_model(self, fold_idx: int) -> Any:
        """Return the trained model for a specific fold.

        Args:
            fold_idx: Zero-based fold index.

        Returns:
            The estimator trained on all data except fold ``fold_idx``.
        """
        return self._oos.models_[fold_idx]

    @property
    def n_folds(self) -> int:
        """Number of fold models."""
        return len(self._oos.models_)

    @property
    def feature_names(self) -> list[str] | None:
        """Feature names tracked during fit, or None."""
        if hasattr(self._oos, "feature_names_in_"):
            return list(self._oos.feature_names_in_)
        return None

    def predict(self, X: Any) -> np.ndarray:
        """Predict using the general model (for KernelExplainer).

        Args:
            X: Feature matrix (no ID column).

        Returns:
            Predictions from the general model.
        """
        return self._oos.general_model_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict probabilities using the general model.

        Args:
            X: Feature matrix (no ID column).

        Returns:
            Probability estimates from the general model.
        """
        return self._oos.general_model_.predict_proba(X)

    def shap_values(
        self,
        X: Any,
        ids: Any,
        *,
        explainer_type: str = "auto",
        **explainer_kwargs: Any,
    ) -> np.ndarray:
        """Compute fold-aware SHAP values.

        For each sample, selects the fold model that held it out during
        training and computes SHAP values using that model. Unseen IDs
        use the general model.

        Requires the ``shap`` package to be installed.

        Args:
            X: Feature matrix (no ID column). Must be array-like with
                shape ``(n_samples, n_features)``.
            ids: 1-D array of identifiers, one per row of X. Used to
                determine which fold model to use.
            explainer_type: SHAP explainer to use. ``"auto"`` detects
                tree-based models and uses ``TreeExplainer``; falls back
                to ``KernelExplainer``. Also accepts ``"tree"`` or
                ``"kernel"`` explicitly.
            **explainer_kwargs: Additional keyword arguments passed to
                the SHAP explainer constructor.

        Returns:
            SHAP values array with the same shape as X (for regression or
            binary classification) or a list of arrays (for multiclass).

        Raises:
            ImportError: If the ``shap`` package is not installed.
        """
        try:
            import shap
        except ImportError as err:
            raise ImportError(
                "The shap package is required for shap_values(). Install it with: pip install shap"
            ) from err

        X_arr = np.asarray(X)
        ids_arr = as_id_array(ids)
        check_ids(self._oos, ids_arr)
        # Map each ID to its fold (-1 for unseen)
        if self._oos.general_model_ is None:
            raise ValueError("SHAPWrapper needs a model fitted with new_rows='global'")
        if hasattr(self._oos, "_time_plan_"):
            raise ValueError("shap_values does not support models with cv=TimeFolds(...)")
        fold_indices = route_ids(self._oos.id_to_fold_, ids_arr)
        unique_folds = np.unique(fold_indices)

        # Cache explainers to avoid expensive re-creation
        explainer_cache: dict[int, Any] = {}

        def _get_explainer(model: Any, fold: int) -> Any:
            if fold not in explainer_cache:
                if explainer_type == "tree" or (explainer_type == "auto" and _is_tree_model(model)):
                    explainer_cache[fold] = shap.TreeExplainer(model, **explainer_kwargs)
                else:
                    bg = X_arr[: min(50, len(X_arr))]
                    explainer_cache[fold] = shap.KernelExplainer(
                        model.predict, bg, **explainer_kwargs
                    )
            return explainer_cache[fold]

        # Compute SHAP values per fold
        # Result is an ndarray, or a list of ndarrays for multiclass
        result: Any = None
        for fold in unique_folds:
            mask = fold_indices == fold
            model = self._oos.general_model_ if fold == -1 else self._oos.models_[fold]
            explainer = _get_explainer(model, fold)
            sv = explainer.shap_values(X_arr[mask])

            if isinstance(sv, list):
                # Multiclass: list of arrays, each (n_masked, n_features)
                if result is None:
                    result = [np.empty_like(X_arr, dtype=float) for _ in sv]
                for cls_idx, cls_sv in enumerate(sv):
                    result[cls_idx][mask] = cls_sv
            else:
                sv = np.asarray(sv)
                if result is None:
                    result = np.empty((len(X_arr), *sv.shape[1:]), dtype=float)
                result[mask] = sv

        return result


def _is_tree_model(model: Any) -> bool:
    """Check if a model is tree-based (supports TreeExplainer).

    Uses feature detection rather than class name matching for robustness
    across library versions.

    Args:
        model: An sklearn-compatible estimator.

    Returns:
        True if the model appears to be tree-based.
    """
    # Feature detection: attributes that tree-based models expose
    tree_attrs = ("tree_", "estimators_", "get_booster", "get_dump")
    if any(hasattr(model, attr) for attr in tree_attrs):
        return True
    # Fallback: class name matching for models that don't expose tree attributes
    tree_names = ("CatBoost", "LGBM", "LightGBM")
    return any(t in type(model).__name__ for t in tree_names)
