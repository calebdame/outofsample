"""What ``OOSPipeline`` and ``OOSSearch`` share: they configure and drive an inner wrapper."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ._rows import predict_rows, with_group_column


def _wrapped_has(method: str) -> Any:
    """Check for ``available_if``: does the inner wrapper have ``method``?"""

    def check(outer: DelegatingWrapper) -> bool:
        fitted = getattr(outer, "final_estimator_", None)
        return hasattr(outer._wrapped() if fitted is None else fitted, method)

    return check


class DelegatingWrapper(BaseEstimator):
    """Base of wrappers whose fitted state is one inner wrapper, ``final_estimator_``."""

    final_estimator_: Any
    new_rows: str | None

    def _wrapped(self) -> Any:
        """The estimator or wrapper that decides which methods exist."""
        raise NotImplementedError

    def _input_estimator(self) -> Any:
        """The estimator that gets the features first."""
        return self._wrapped()

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "final_estimator_")

    @property
    def _estimator_type(self) -> str | None:  # scikit-learn < 1.6
        return getattr(self._wrapped(), "_estimator_type", None)

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import get_tags

        tags = super().__sklearn_tags__()
        inner = get_tags(self._wrapped())
        tags.estimator_type = inner.estimator_type
        tags.classifier_tags = inner.classifier_tags
        tags.regressor_tags = inner.regressor_tags
        tags.target_tags = inner.target_tags
        tags.input_tags.allow_nan = get_tags(self._input_estimator()).input_tags.allow_nan
        return tags

    @property
    def classes_(self) -> np.ndarray:
        """Class labels (classification only)."""
        check_is_fitted(self)
        return self.final_estimator_.classes_

    @property
    def n_features_in_(self) -> int:
        """Number of features seen during ``fit``, without ID and group columns."""
        check_is_fitted(self)
        return self.final_estimator_.n_features_in_

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Names of the features seen during ``fit``, if they were strings."""
        check_is_fitted(self)
        return self.final_estimator_.feature_names_in_

    def _inner_input(self, X: Any, ids: Any | None) -> tuple[Any, np.ndarray]:
        """Input frame and IDs for the inner wrapper."""
        rows = predict_rows(self, X, ids)
        return with_group_column(self, rows.features, rows), rows.ids

    def _call(self, method: str, X: Any, *args: Any, ids: Any | None, **kwargs: Any) -> Any:
        """Call a method of the inner wrapper, which routes the rows."""
        check_is_fitted(self)
        frame, id_array = self._inner_input(X, ids)
        if self.new_rows is not None:
            self.final_estimator_.new_rows = self.new_rows
        return getattr(self.final_estimator_, method)(frame, *args, ids=id_array, **kwargs)

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict labels or values.

        Args:
            X: Input data with ID/group columns.
            ids: Explicit ID array.

        Returns:
            Predictions from the inner wrapper.
        """
        return self._call("predict", X, ids=ids)

    @available_if(_wrapped_has("predict_proba"))
    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Probability estimates from the inner wrapper.
        """
        return self._call("predict_proba", X, ids=ids)

    @available_if(_wrapped_has("decision_function"))
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Decision function of the wrapped estimator.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Decision values from the inner wrapper.
        """
        return self._call("decision_function", X, ids=ids)

    def score(
        self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any | None = None
    ) -> float:
        """Accuracy or R^2 of the predictions.

        Args:
            X: Input data.
            y: True targets/labels.
            ids: Explicit ID array.
            sample_weight: Sample weights.

        Returns:
            Score from the inner wrapper.
        """
        return self._call("score", X, y, ids=ids, sample_weight=sample_weight)

    @available_if(_wrapped_has("predict_interval"))
    def predict_interval(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Predict intervals (conformal wrappers).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_interval.

        Returns:
            Array of shape ``(n_samples, 2)`` with [lower, upper].
        """
        return self._call("predict_interval", X, ids=ids, **kwargs)

    @available_if(_wrapped_has("coverage"))
    def coverage(self, X: Any, y: Any, *, ids: Any | None = None, **kwargs: Any) -> float:
        """Empirical coverage (conformal wrappers)."""
        return self._call("coverage", X, y, ids=ids, **kwargs)

    @available_if(_wrapped_has("interval_width"))
    def interval_width(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Interval widths (conformal wrappers)."""
        return self._call("interval_width", X, ids=ids)

    @available_if(_wrapped_has("predict_set"))
    def predict_set(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> Any:
        """Predict label sets (``OOSConformalClassifier``).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_set.

        Returns:
            Prediction-set membership matrix (or label lists).
        """
        return self._call("predict_set", X, ids=ids, **kwargs)

    @available_if(_wrapped_has("set_size"))
    def set_size(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Sizes of the prediction sets (``OOSConformalClassifier``)."""
        return self._call("set_size", X, ids=ids, **kwargs)

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Metrics of the inner wrapper."""
        return self.final_estimator_.cv_results_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        See ``OOSClassifier.last_routing_``.
        """
        return self.final_estimator_.last_routing_


def shared_parameters(outer: Any) -> dict[str, Any]:
    """Parameters of the outer wrapper that replace those of the inner one."""
    shared = {
        "id_col": outer.id_col,
        "cv": outer.cv,
        "random_state": outer.random_state,
        "group_col": outer.group_col,
        "strict": outer.strict,
    }
    if outer.n_jobs is not None:
        shared["n_jobs"] = outer.n_jobs
    if outer.new_rows is not None:
        shared["new_rows"] = outer.new_rows
    return shared


def build_wrapper(
    last: Any,
    chain: Callable[[Any], Any],
    shared: dict[str, Any],
    *,
    n_samples: int,
    stratified: bool,
    scoring: Any,
    front: Callable[[Any], Any] | None = None,
) -> Any:
    """Unfitted OOS wrapper whose estimators are replaced by ``chain(estimator)``.

    Args:
        last: Estimator (wrapped in ``OOSClassifier`` or ``OOSRegressor``) or
            OOS wrapper. It is not modified.
        chain: Puts something around or in front of an estimator.
        shared: Parameters to set on the wrapper.
        n_samples: Number of training rows.
        stratified: For a plain estimator, see ``OOSClassifier``.
        scoring: For a plain estimator, see ``OOSClassifier``.
        front: Puts transformers in front of an estimator, if there are any.
            Also applied to the difficulty model of conformal regressors.

    Returns:
        The configured wrapper.
    """
    from ._cqr import OOSConformalQuantileRegressor
    from ._estimators import OOSModel, _OOSBase
    from ._intervals import OOSConformalRegressor, default_normalize_estimator
    from ._stacking import _OOSStackingBase

    if not (isinstance(last, _OOSBase) or is_composite(last)):
        return OOSModel(chain(last), stratified=stratified, scoring=scoring, **shared)

    final = clone(last).set_params(**shared)
    if isinstance(final, _OOSStackingBase):
        if final.passthrough and front is not None:
            raise ValueError(
                "passthrough=True is not supported for a stacking step of OOSPipeline: "
                "the meta-model would get the features before the other steps."
            )
        return final.set_params(
            estimators=[(key, chain(est)) for key, est in final.estimators or []]
        )
    if isinstance(final, OOSConformalQuantileRegressor):
        lower, upper = final._quantile_estimators()
        return final.set_params(
            estimator=None, lower_estimator=chain(lower), upper_estimator=chain(upper)
        )
    if isinstance(final, OOSConformalRegressor):
        final._mondrian_col_is_feature = front is not None
        if front is not None and (final.normalize or final.mondrian == "difficulty"):
            difficulty = final.normalize_estimator
            if difficulty is None:
                difficulty = default_normalize_estimator(n_samples, final.random_state)
            final.normalize_estimator = front(difficulty)
    return final.set_params(estimator=chain(final.estimator))


def is_composite(estimator: Any) -> bool:
    """True for the wrappers built on top of the base wrappers."""
    from ._calibration import OOSCalibratedClassifier
    from ._conformal_classifier import OOSConformalClassifier
    from ._cqr import OOSConformalQuantileRegressor
    from ._intervals import OOSConformalRegressor
    from ._pu import OOSPUClassifier
    from ._stacking import _OOSStackingBase
    from ._threshold import OOSThresholdClassifier

    composites = (
        OOSCalibratedClassifier,
        OOSConformalRegressor,
        OOSConformalQuantileRegressor,
        OOSConformalClassifier,
        OOSPUClassifier,
        OOSThresholdClassifier,
        _OOSStackingBase,
    )
    return isinstance(estimator, composites)
