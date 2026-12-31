"""``OOSPipeline``: preprocessing steps that are fitted inside every fold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import _BaseComposition

from ._facade import DelegatingWrapper, build_wrapper, shared_parameters
from ._removed import ExplainsRemovedParameters, refuse_parameters
from ._routing import migrate_pipeline_state
from ._rows import content_as_ids, fit_rows, with_group_column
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


class OOSPipeline(ExplainsRemovedParameters, DelegatingWrapper, _BaseComposition):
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
        new_rows: ``"global"`` (one general model, the default of every wrapper)
            or ``"average"`` (mean of the fold models) for unseen IDs. None keeps
            the setting of the inner wrapper.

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
        new_rows: str | None = None,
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
        self.new_rows = new_rows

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
        refuse_parameters(type(self), params)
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

    def _wrapped(self) -> Any:
        return self.steps[-1][1]

    def _input_estimator(self) -> Any:
        return next(est for _name, est in self.steps if est not in (None, "passthrough"))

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
        with content_as_ids(rows):
            final.fit(with_group_column(self, rows.features, rows), y, ids=rows.ids, **fit_params)
        self.final_estimator_ = final
        return self

    def _build_final_estimator(self, n_samples: int) -> Any:
        """The final OOS wrapper, with the other steps in front of its estimators."""
        from ._search import OOSSearch

        *before, (name, last) = self.steps
        shared = shared_parameters(self)
        if isinstance(last, OOSSearch):
            # Search over the whole chain, so that the inner folds refit all steps
            return clone(last)._with_steps(before, name).set_params(**shared)

        def chain(estimator: Any) -> Any:
            return _StepPipeline([*before, (name, estimator)]) if before else estimator

        return build_wrapper(
            last,
            chain,
            shared,
            n_samples=n_samples,
            stratified=self.stratified,
            scoring=self.scoring,
            front=chain if before else None,
        )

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

    def _inner_input(self, X: Any, ids: Any | None) -> tuple[Any, np.ndarray]:
        if "transformers_" in vars(self):  # saved by outofsample <= 1.1.0
            from ._legacy_pipeline import final_step_input

            return final_step_input(self, X, ids)
        return super()._inner_input(X, ids)


#: Fitted attributes of pipelines saved by outofsample <= 1.1.0
_LEGACY_ATTRIBUTES = ("transformers_", "fold_chains_", "nested_from_")
