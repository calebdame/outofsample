"""``OOSPipeline``: preprocessing steps that are fitted inside every fold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import _BaseComposition, available_if
from sklearn.utils.validation import check_is_fitted

from ._routing import migrate_pipeline_state
from ._rows import fit_rows, predict_rows, with_group_column
from ._sklearn import add_new_parameters, merge_sample_weight


class _StepPipeline(Pipeline):
    """scikit-learn ``Pipeline`` whose fit parameters go to the last step.

    The OOS wrappers pass ``sample_weight`` and other fit parameters to the
    estimator they wrap without a step prefix.
    """

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> _StepPipeline:
        steps: list[Any] = list(self.steps)  # type: ignore[has-type]
        for i, (name, step) in enumerate(steps[:-1]):
            if step is None or step == "passthrough":
                continue
            fitted = clone(step)
            # Not fit().transform(): steps such as TargetEncoder cross-fit the
            # training features in fit_transform
            if hasattr(fitted, "fit_transform"):
                X = fitted.fit_transform(X, y)
            else:
                X = fitted.fit(X, y).transform(X)
            steps[i] = (name, fitted)
        steps[-1][1].fit(X, y, **fit_params)
        self.steps = steps
        return self


def _final_step_has(method: str) -> Any:
    """Check for ``available_if``: does the final step have ``method``?"""

    def check(pipeline: OOSPipeline) -> bool:
        fitted = getattr(pipeline, "final_estimator_", None)
        return hasattr(pipeline.steps[-1][1] if fitted is None else fitted, method)

    return check


class OOSPipeline(_BaseComposition):
    """Chain transformers with a final estimator, all fitted inside each fold.

    The steps form one unit: for every fold, all of them are fitted on the
    rows outside that fold, one after the other, and score the rows of the
    fold. A general chain is fitted on all rows for unseen IDs. This is what
    ``OOSClassifier(sklearn.pipeline.Pipeline(steps))`` does, with the same
    results, but the final step can also be a calibrated, conformal, PU or
    stacking wrapper.

    Every row is transformed and predicted by the same chain, so the
    features always match the model that uses them, also for steps whose
    output columns depend on the training rows (PCA, clustering, one-hot
    encoding). And no step of a chain ever saw the fold it scores, so steps
    that use the target (``TargetEncoder``, ``SelectKBest``) do not leak, at
    any depth, for example inside a ``ColumnTransformer``.

    A target encoder should cross-fit the features it returns from
    ``fit_transform``, as scikit-learn's ``TargetEncoder`` does. One that does
    not makes the final model trust the encoded column too much. Its
    out-of-sample scores are still honest, but lower than they could be.

    Args:
        steps: List of ``(name, estimator)`` tuples. All steps except the
            last are scikit-learn transformers. The last one is a
            scikit-learn estimator (wrapped in ``OOSClassifier`` or
            ``OOSRegressor`` automatically) or an OOS wrapper, whose
            ``id_col``, ``cv``, ``random_state``, ``group_col`` and
            ``strict`` are replaced by those of the pipeline.
        id_col: ID column.
        cv: Number of folds, a CV splitter or a list of splits.
        random_state: Seed for the folds.
        group_col: Group column. Like the ID column, it is not passed to the
            steps.
        stratified: Use stratified folds for classifiers.
        scoring: Metrics for the final estimator.
        strict: See ``OOSClassifier``.
        n_jobs: Number of folds fitted at the same time, in threads. None keeps
            the setting of the final step.

    Attributes:
        final_estimator_: The fitted OOS wrapper. Its fold models are
            scikit-learn pipelines of all steps, e.g.
            ``pipe.final_estimator_.models_[0]`` for an estimator as last step.

    Examples:
        >>> from outofsample import OOSPipeline
        >>> from sklearn.preprocessing import StandardScaler, TargetEncoder
        >>> from sklearn.ensemble import GradientBoostingClassifier
        >>>
        >>> pipe = OOSPipeline(
        ...     steps=[
        ...         ("encoder", TargetEncoder()),
        ...         ("clf", GradientBoostingClassifier()),
        ...     ],
        ...     id_col="id", cv=5,
        ... )
        >>> pipe.fit(X, y)
        >>> predictions = pipe.predict(X)
    """

    _supports_time_folds = True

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
        n_jobs: int | None = None,
    ) -> None:
        self.steps = steps
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.group_col = group_col
        self.stratified = stratified
        self.scoring = scoring
        self.strict = strict
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------
    # scikit-learn API
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Parameters of the pipeline and, as ``<step>__<name>``, of its steps.

        Args:
            deep: Include the steps and their parameters.

        Returns:
            Parameter names mapped to their values.
        """
        return self._get_params("steps", deep=deep)

    def set_params(self, **params: Any) -> OOSPipeline:
        """Set parameters; ``<step>`` replaces a step, ``<step>__<name>`` sets one of its own.

        Args:
            **params: Names as returned by ``get_params``.

        Returns:
            self
        """
        self._set_params("steps", **params)
        return self

    def _check_steps(self) -> None:
        if len(self.steps) < 1:
            raise ValueError("Pipeline must have at least one step")
        self._validate_names([name for name, _est in self.steps])

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        add_new_parameters(self)
        migrate_pipeline_state(self)

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "final_estimator_")

    @property
    def _estimator_type(self) -> str | None:  # scikit-learn < 1.6
        return getattr(self.steps[-1][1], "_estimator_type", None)

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import get_tags

        tags = super().__sklearn_tags__()
        final = get_tags(self.steps[-1][1])
        tags.estimator_type = final.estimator_type
        tags.classifier_tags = final.classifier_tags
        tags.regressor_tags = final.regressor_tags
        tags.target_tags = final.target_tags
        first = next(est for _name, est in self.steps if est not in (None, "passthrough"))
        tags.input_tags.allow_nan = get_tags(first).input_tags.allow_nan
        return tags

    @property
    def classes_(self) -> np.ndarray:
        """Class labels of the final estimator (classification only)."""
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

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSPipeline:
        """Fit all steps in every fold and on all rows.

        Args:
            X: Training data with ID (and optionally group) columns.
            y: Target values.
            ids: Explicit ID array.
            sample_weight: Sample weights, passed to the final step's ``fit``.
            **fit_params: Passed to the final step's ``fit``.

        Returns:
            self
        """
        fit_params = merge_sample_weight(fit_params, sample_weight)
        self._check_steps()
        for name in _LEGACY_ATTRIBUTES:
            self.__dict__.pop(name, None)
        # The steps see features only, whatever the position of the ID column
        rows = fit_rows(self, X, ids)
        final = self._build_final_estimator(len(rows.ids))
        final.fit(with_group_column(self, rows.features, rows), y, ids=rows.ids, **fit_params)
        self.final_estimator_ = final
        return self

    def _build_final_estimator(self, n_samples: int) -> Any:
        """The final OOS wrapper, with the other steps in front of its estimators."""
        from ._cqr import OOSConformalQuantileRegressor
        from ._estimators import OOSModel, _OOSBase
        from ._intervals import OOSConformalRegressor, default_normalize_estimator
        from ._stacking import _OOSStackingBase

        name, last = self.steps[-1]

        def chain(estimator: Any) -> Any:
            if len(self.steps) == 1:
                return estimator
            return _StepPipeline([*self.steps[:-1], (name, estimator)])

        shared: dict[str, Any] = {
            "id_col": self.id_col,
            "cv": self.cv,
            "random_state": self.random_state,
            "group_col": self.group_col,
            "strict": self.strict,
        }
        if self.n_jobs is not None:
            shared["n_jobs"] = self.n_jobs
        if not (isinstance(last, _OOSBase) or _is_oos_composite(last)):
            return OOSModel(chain(last), stratified=self.stratified, scoring=self.scoring, **shared)

        # A clone: the step object passed by the caller is left untouched
        final = clone(last).set_params(**shared)
        if isinstance(final, _OOSStackingBase):
            if final.passthrough and len(self.steps) > 1:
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
            final._mondrian_col_is_feature = len(self.steps) > 1
            if final.normalize or final.mondrian == "difficulty":
                difficulty = final.normalize_estimator
                if difficulty is None:
                    difficulty = default_normalize_estimator(n_samples, self.random_state)
                final.normalize_estimator = chain(difficulty)
        return final.set_params(estimator=chain(final.estimator))

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _call(self, method: str, X: Any, *args: Any, ids: Any | None, **kwargs: Any) -> Any:
        """Call a method of the final wrapper, which routes the rows."""
        check_is_fitted(self)
        if "transformers_" in vars(self):  # saved by outofsample <= 1.1.0
            from ._legacy_pipeline import final_step_input

            frame, id_array = final_step_input(self, X, ids)
        else:
            rows = predict_rows(self, X, ids)
            frame, id_array = with_group_column(self, rows.features, rows), rows.ids
        return getattr(self.final_estimator_, method)(frame, *args, ids=id_array, **kwargs)

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X through all steps and predict.

        Args:
            X: Input data with ID/group columns.
            ids: Explicit ID array.

        Returns:
            Predictions from the final estimator.
        """
        return self._call("predict", X, ids=ids)

    @available_if(_final_step_has("predict_proba"))
    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X through all steps and predict probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Probability estimates from the final estimator.
        """
        return self._call("predict_proba", X, ids=ids)

    @available_if(_final_step_has("decision_function"))
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X through all steps and call the final ``decision_function``.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Decision values from the final estimator.
        """
        return self._call("decision_function", X, ids=ids)

    def score(
        self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any | None = None
    ) -> float:
        """Transform and score.

        Args:
            X: Input data.
            y: True targets/labels.
            ids: Explicit ID array.
            sample_weight: Sample weights.

        Returns:
            Score from the final estimator.
        """
        return self._call("score", X, y, ids=ids, sample_weight=sample_weight)

    @available_if(_final_step_has("predict_interval"))
    def predict_interval(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Transform X and predict intervals (OOSConformalRegressor final step).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_interval.

        Returns:
            Array of shape ``(n_samples, 2)`` with [lower, upper].
        """
        return self._call("predict_interval", X, ids=ids, **kwargs)

    @available_if(_final_step_has("coverage"))
    def coverage(self, X: Any, y: Any, *, ids: Any | None = None, **kwargs: Any) -> float:
        """Transform X and compute coverage (conformal final step)."""
        return self._call("coverage", X, y, ids=ids, **kwargs)

    @available_if(_final_step_has("interval_width"))
    def interval_width(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Transform X and compute interval widths (OOSConformalRegressor final step)."""
        return self._call("interval_width", X, ids=ids)

    @available_if(_final_step_has("predict_set"))
    def predict_set(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> Any:
        """Transform X and predict conformal sets (OOSConformalClassifier final step).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to predict_set.

        Returns:
            Prediction-set membership matrix (or label lists).
        """
        return self._call("predict_set", X, ids=ids, **kwargs)

    @available_if(_final_step_has("set_size"))
    def set_size(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Transform X and return prediction-set sizes (OOSConformalClassifier final step)."""
        return self._call("set_size", X, ids=ids, **kwargs)

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Metrics from the final estimator."""
        return self.final_estimator_.cv_results_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        See ``OOSClassifier.last_routing_``.
        """
        return self.final_estimator_.last_routing_


#: Fitted attributes of pipelines saved by outofsample <= 1.1.0
_LEGACY_ATTRIBUTES = ("transformers_", "fold_chains_", "nested_from_")


def _is_oos_composite(estimator: Any) -> bool:
    """True for the wrappers built on top of the base wrappers."""
    from ._calibration import OOSCalibratedClassifier
    from ._conformal_classifier import OOSConformalClassifier
    from ._cqr import OOSConformalQuantileRegressor
    from ._intervals import OOSConformalRegressor
    from ._pu import OOSPUClassifier
    from ._stacking import _OOSStackingBase

    composites = (
        OOSCalibratedClassifier,
        OOSConformalRegressor,
        OOSConformalQuantileRegressor,
        OOSConformalClassifier,
        OOSPUClassifier,
        _OOSStackingBase,
    )
    return isinstance(estimator, composites)
