"""Hyperparameter search inside every fold."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ._facade import DelegatingWrapper, build_wrapper, is_composite, shared_parameters
from ._pipeline import OOSPipeline, _StepPipeline
from ._routing import unit_codes
from ._rows import content_as_ids, fit_rows, with_group_column
from ._sklearn import add_new_parameters, merge_sample_weight
from ._splits import list_splits
from ._time import TimeFolds, plan_folds, read_times
from ._validation import validate_target

#: Fit parameters that carry the rows' units and times to the inner folds
_UNITS, _TIMES = "outofsample_units", "outofsample_times"


def _best_has(method: str) -> Any:
    def check(tuned: _TunedEstimator) -> bool:
        return hasattr(getattr(tuned, "best_estimator_", tuned.estimator), method)

    return available_if(check)


class _TunedEstimator(BaseEstimator):
    """Estimator that chooses its parameters by cross-validation in ``fit``.

    Like ``GridSearchCV``/``RandomizedSearchCV``, with inner folds that keep
    repeated IDs, groups and the time order of the outer wrapper.
    """

    def __init__(
        self,
        estimator: Any = None,
        param_space: Any = None,
        *,
        n_iter: int | None = None,
        scoring: Any = None,
        inner_cv: Any = 5,
        time_folds: TimeFolds | None = None,
        random_state: Any = None,
    ) -> None:
        self.estimator = estimator
        self.param_space = param_space
        self.n_iter = n_iter
        self.scoring = scoring
        self.inner_cv = inner_cv
        self.time_folds = time_folds
        self.random_state = random_state

    @property
    def _estimator_type(self) -> str | None:  # scikit-learn < 1.6
        return getattr(self.estimator, "_estimator_type", None)

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import get_tags

        return get_tags(self.estimator)

    def _inner_splits(
        self, X: pd.DataFrame, y: np.ndarray, units: np.ndarray, times: np.ndarray | None
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Folds within the training rows of one outer fold."""
        repeated = len(np.unique(units)) < len(units)
        if times is not None:
            assert self.time_folds is not None
            splits, _plan = plan_folds(self.time_folds, times, units, None)
            return splits
        if not isinstance(self.inner_cv, (int, np.integer)):
            return list_splits(self.inner_cv, X, y, units if repeated else None)
        n_splits = min(int(self.inner_cv), len(np.unique(units)))
        if n_splits < 2:
            raise ValueError("Tuning needs at least 2 different IDs or groups in every fold")
        stratify = is_classifier(self.estimator) and y.ndim == 1
        options = {"n_splits": n_splits, "shuffle": True, "random_state": self.random_state}
        if stratify:
            splitter = StratifiedGroupKFold(**options) if repeated else StratifiedKFold(**options)
            with warnings.catch_warnings():
                # Rare classes: some inner folds miss them, as in GridSearchCV
                warnings.filterwarnings("ignore", message="The least populated class")
                return list_splits(splitter, X, y, units if repeated else None)
        if not repeated:
            return list_splits(KFold(**options), X, y, None)
        numbers = np.unique(units)
        return [
            (np.flatnonzero(np.isin(units, numbers[a])), np.flatnonzero(np.isin(units, numbers[b])))
            for a, b in KFold(**options).split(numbers)
        ]

    def fit(self, X: Any, y: Any, **fit_params: Any) -> _TunedEstimator:
        units = fit_params.pop(_UNITS, np.arange(len(y)))
        times = fit_params.pop(_TIMES, None)
        common = {
            "scoring": self.scoring,
            "cv": self._inner_splits(X, np.asarray(y), units, times),
            "error_score": "raise",
        }
        if self.n_iter is None:
            search: Any = GridSearchCV(self.estimator, self.param_space, **common)
        else:
            search = RandomizedSearchCV(
                self.estimator,
                self.param_space,
                n_iter=self.n_iter,
                random_state=self.random_state,
                **common,
            )
        search.fit(X, y, **fit_params)
        self.best_estimator_ = search.best_estimator_
        self.best_params_ = search.best_params_
        self.best_score_ = float(search.best_score_)
        results = search.cv_results_
        self.candidates_ = {
            "params": list(results["params"]),
            "mean_score": np.asarray(results["mean_test_score"], dtype=float),
            "std_score": np.asarray(results["std_test_score"], dtype=float),
        }
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.best_estimator_.classes_

    @_best_has("predict")
    def predict(self, X: Any) -> np.ndarray:
        return self.best_estimator_.predict(X)

    @_best_has("predict_proba")
    def predict_proba(self, X: Any) -> np.ndarray:
        return self.best_estimator_.predict_proba(X)

    @_best_has("decision_function")
    def decision_function(self, X: Any) -> np.ndarray:
        return self.best_estimator_.decision_function(X)

    def score(self, X: Any, y: Any) -> float:
        return self.best_estimator_.score(X, y)


class OOSSearch(DelegatingWrapper):
    """Tune inside every fold, so that out-of-sample scores include the search.

    The score of the best parameters in ``GridSearchCV`` is optimistic: the
    parameters were chosen because they did well on those folds. Here every
    fold model runs its own search, with an inner cross-validation on its own
    training rows, and scores rows that no part of the search has seen. The
    general model, for new rows, is tuned on all rows.

    ``honest_score_`` is what to expect on new data. It is the score of the
    tuned models: around a calibrated, conformal or cutoff wrapper that is the
    score before calibration, or at the usual cutoff. ``optimistic_score_`` is
    the usual cross-validated score of the best parameters, for comparison.
    The folds may choose different parameters; ``summary()`` shows them. The
    honest score belongs to the procedure "search, then fit", not to one set
    of parameters.

    Cost: ``(cv + 1) * candidates * inner_cv`` fits.

    Args:
        estimator: Estimator to tune, an ``OOSClassifier``, ``OOSRegressor``,
            ``OOSCalibratedClassifier``, ``OOSConformalRegressor`` or
            ``OOSConformalClassifier`` or
            ``OOSThresholdClassifier`` around it, or an ``OOSPipeline`` that
            ends in one of these.
        param_space: Parameters to try. Without ``n_iter`` a grid: a dict of
            lists, or a list of such dicts. With ``n_iter`` lists or
            distributions with an ``rvs`` method, such as ``scipy.stats``.
            Names are those of the innermost estimator (``max_depth``), or
            ``<step>__<name>`` for an ``OOSPipeline``.
        n_iter: Number of random combinations; None tries the whole grid.
        scoring: Score to maximize: a scikit-learn scorer name or scorer.
            None uses the estimator's own (accuracy or R^2).
        inner_cv: Folds of the search within each fold, or a CV splitter. IDs
            and groups stay together. With ``cv=TimeFolds(...)`` it must be
            an int, and the inner folds are in time order as well.
        id_col: ID column.
        cv: Outer folds: number, CV splitter, list of splits or ``TimeFolds``.
        random_state: Seed for the outer and inner folds and random search.
        group_col: Group column.
        stratified: Stratified outer folds for classifiers.
        strict: See ``OOSClassifier``.
        n_jobs: Number of folds searched at the same time, in threads.
        new_rows: ``"global"`` (one general model, the default of every wrapper)
            or ``"average"`` (mean of the fold models) for unseen IDs. None keeps
            the setting of the inner wrapper.

    Attributes:
        final_estimator_: The fitted inner wrapper.
        best_params_: Parameters of the general model.
        fold_params_: Parameters chosen by each fold.
        honest_score_: Mean score of the fold models on their held-out rows.
        honest_scores_: Score of each fold.
        optimistic_score_: Cross-validated score of ``best_params_`` in the
            search over all rows.
        candidates_: All combinations with their inner scores, from the
            search over all rows.

    Examples:
        >>> from outofsample import OOSSearch
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> search = OOSSearch(
        ...     RandomForestClassifier(), {"max_depth": [3, 6, None]}, scoring="roc_auc"
        ... )
        >>> search.fit(X, y)
        >>> search.honest_score_, search.optimistic_score_
        >>> search.predict_proba(X)  # every row by a model tuned without it
    """

    _supports_time_folds = True

    def __init__(
        self,
        estimator: Any = None,
        param_space: Any = None,
        *,
        n_iter: int | None = None,
        scoring: Any = None,
        inner_cv: Any = 5,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        group_col: str | None = None,
        stratified: bool = True,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str | None = None,
    ) -> None:
        self.estimator = estimator
        self.param_space = param_space
        self.n_iter = n_iter
        self.scoring = scoring
        self.inner_cv = inner_cv
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.group_col = group_col
        self.stratified = stratified
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        add_new_parameters(self)

    def _wrapped(self) -> Any:
        return self.estimator

    def _with_steps(self, before: list[tuple[str, Any]], name: str) -> OOSSearch:
        """The same search over a pipeline that ends in the current estimator."""
        spaces = self.param_space if isinstance(self.param_space, list) else [self.param_space]
        renamed = [{f"{name}__{key}": v for key, v in space.items()} for space in spaces]
        return self.set_params(
            estimator=OOSPipeline([*before, (name, self.estimator)]) if before else self.estimator,
            param_space=(renamed if isinstance(self.param_space, list) else renamed[0])
            if before
            else self.param_space,
        )

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSSearch:
        """Search and fit in every fold and on all rows.

        Args:
            X: Training data with ID (and optionally group and time) columns.
            y: Target values.
            ids: Explicit ID array.
            sample_weight: Sample weights, passed to the estimator's ``fit``.
                The scores are not weighted.
            **fit_params: Passed to the estimator's ``fit``.

        Returns:
            self
        """
        if not self.param_space:
            raise ValueError("param_space is empty: name at least one parameter to tune")
        fit_params = merge_sample_weight(fit_params, sample_weight)
        rows = fit_rows(self, X, ids)
        y_arr = validate_target(y)
        fit_params[_UNITS] = unit_codes(rows.ids, rows.groups)
        if isinstance(self.cv, TimeFolds):
            fit_params[_TIMES] = read_times(rows.times)[0]
        final = self._build_wrapper(len(y_arr), rows)
        with content_as_ids(rows):
            final.fit(
                with_group_column(self, rows.features, rows), y_arr, ids=rows.ids, **fit_params
            )
        self.final_estimator_ = final

        base = _base_wrapper(final)
        if base.general_model_ is None:
            raise ValueError(
                "OOSSearch needs new_rows='global' in fit: the parameters of the general model "
                "come from a search over all rows. new_rows can be changed after the fit."
            )
        self.best_params_ = base.general_model_.best_params_
        self.optimistic_score_ = base.general_model_.best_score_
        self.fold_params_ = [model.best_params_ for model in base.models_]
        self.honest_scores_ = np.array(
            [
                check_scoring(model.best_estimator_, scoring=self.scoring)(
                    model.best_estimator_, rows.features.iloc[held_out], y_arr[held_out]
                )
                for model, held_out in zip(base.models_, base.oos_index_, strict=True)
            ]
        )
        self.honest_score_ = float(self.honest_scores_.mean())
        return self

    def _build_wrapper(self, n_samples: int, rows: Any) -> Any:
        """The inner OOS wrapper around the tuned estimator."""
        last, steps = self.estimator, []
        if isinstance(last, OOSPipeline):
            last._check_steps()
            *steps, (name, last) = last.steps
        if isinstance(last, OOSSearch):
            raise ValueError("An OOSSearch cannot tune another OOSSearch")
        if is_composite(last) and not _is_tunable(last):
            raise ValueError(
                f"OOSSearch does not support {type(last).__name__}. Pass GridSearchCV objects as "
                "its estimators instead; they are then fitted inside the folds as well."
            )

        def front(estimator: Any) -> Any:
            return _StepPipeline([*steps, (name, estimator)]) if steps else estimator

        time_folds = None
        if isinstance(self.cv, TimeFolds):
            if not isinstance(self.inner_cv, (int, np.integer)):
                raise ValueError("inner_cv must be an int with cv=TimeFolds(...)")
            time_folds = self.cv.with_numeric_durations(rows.times, int(self.inner_cv))

        def tuned(estimator: Any) -> Any:
            return _TunedEstimator(
                front(estimator),
                self.param_space,
                n_iter=self.n_iter,
                scoring=self.scoring,
                inner_cv=self.inner_cv,
                time_folds=time_folds,
                random_state=self.random_state,
            )

        return build_wrapper(
            last,
            tuned,
            shared_parameters(self),
            n_samples=n_samples,
            stratified=self.stratified,
            scoring=None,
            front=front if steps else None,
        )

    @property
    def candidates_(self) -> pd.DataFrame:
        """All combinations with their inner scores, from the search over all rows."""
        check_is_fitted(self)
        tried = _base_wrapper(self.final_estimator_).general_model_.candidates_
        return pd.DataFrame(tried["params"]).assign(
            mean_score=tried["mean_score"], std_score=tried["std_score"]
        )

    def summary(self) -> pd.DataFrame:
        """Chosen parameters and scores per fold, and of the general model.

        Returns:
            DataFrame with one row per fold and the row ``"general"``. The
            column ``inner_score`` is the score that the choice was based on,
            ``held_out_score`` the score on rows the search has not seen.
        """
        check_is_fitted(self)
        base = _base_wrapper(self.final_estimator_)
        models = [*base.models_, base.general_model_]
        chosen = [*self.fold_params_, self.best_params_]
        names = dict.fromkeys(name for params in chosen for name in params)
        # A column of numbers would show the choice None as NaN
        table = pd.DataFrame(
            {
                name: pd.Series(
                    [params.get(name) for params in chosen],
                    dtype=object if any(params.get(name) is None for params in chosen) else None,
                )
                for name in names
            }
        )
        table["inner_score"] = [model.best_score_ for model in models]
        table["held_out_score"] = [*self.honest_scores_, np.nan]
        table.index = pd.Index([*range(len(self.fold_params_)), "general"], name="fold")
        return table


def _is_tunable(wrapper: Any) -> bool:
    from ._calibration import OOSCalibratedClassifier
    from ._conformal_classifier import OOSConformalClassifier
    from ._intervals import OOSConformalRegressor
    from ._threshold import OOSThresholdClassifier

    return isinstance(
        wrapper,
        (
            OOSCalibratedClassifier,
            OOSConformalClassifier,
            OOSConformalRegressor,
            OOSThresholdClassifier,
        ),
    )


def _base_wrapper(wrapper: Any) -> Any:
    """The ``OOSClassifier`` or ``OOSRegressor`` inside a fitted wrapper."""
    for name in ("oos_classifier_", "oos_regressor_"):
        if hasattr(wrapper, name):
            return getattr(wrapper, name)
    return wrapper
