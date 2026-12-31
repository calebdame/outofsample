"""Average the out-of-sample predictions of several different fold splits."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ._diagnostics import _router
from ._facade import DelegatingWrapper, _wrapped_has, is_composite, shared_parameters
from ._intervals import interval_coverage
from ._metrics import check_computable, compute_fold_metrics, resolve_scoring
from ._prediction import drop_unscored, pick_labels
from ._rows import content_as_ids, fit_rows, predict_rows, route_rows, with_group_column
from ._sklearn import add_new_parameters, merge_sample_weight
from ._splits import check_cv
from ._validation import validate_target


class OOSRepeated(DelegatingWrapper):
    """Repeat a wrapper with different folds and average the results.

    The out-of-sample score of a row depends on which rows happened to share
    its fold. With ``n_repeats`` different splits, every row gets that many
    scores, each from models that were trained without it, and the average is
    less random. ``spread`` tells how much the scores of a row differ.

    The cost is ``n_repeats`` times that of one wrapper. Rather than more
    repeats, more folds make each model closer to one trained on all rows.

    How the repeats are combined for known rows:

    - Probabilities, predicted values and decision values: mean. Labels
      follow from the mean probabilities, or from a majority vote for models
      without probabilities and for ``OOSThresholdClassifier``, whose repeats
      have a cutoff each.
    - Intervals: median of the lower and of the upper ends. Prediction sets:
      labels that are in more than half of the sets. If every repeat covers
      with probability ``1 - alpha``, a majority of them covers with at least
      ``1 - 2 * alpha`` in the worst case (Gasparin and Ramdas, 2024).
      Repeats on the same data agree so much that the coverage is about
      ``1 - alpha`` in practice; check it with ``coverage``.

    New rows are scored by the general model of the first repeat, or, with
    ``new_rows="average"``, by all fold models of all repeats.

    Args:
        estimator: Any wrapper except ``OOSTransformer`` (also an
            ``OOSPipeline`` or ``OOSSearch``), or a plain estimator. Its
            ``id_col``, ``cv``, ``random_state``, ``group_col`` and
            ``strict`` are replaced by those given here.
        n_repeats: Number of splits.
        id_col: ID column.
        cv: Number of folds. Splitters are not supported, because they would
            have to give different folds in every repeat.
        random_state: Seed; every repeat gets its own seed from it.
        group_col: Group column.
        stratified: For a plain estimator, see ``OOSClassifier``.
        scoring: Metrics in ``cv_results_`` (see ``OOSClassifier``).
        strict: See ``OOSClassifier``.
        n_jobs: Number of folds fitted at the same time, in threads. None
            keeps the setting of the wrapper.
        new_rows: ``"global"`` or ``"average"`` for unseen IDs (see
            ``OOSClassifier``). None keeps the setting of the wrapper.

    Attributes:
        repeats_: The fitted wrappers.
        cv_results_: ``"overall"``: metrics of the averaged predictions;
            ``"repeats"``: overall metrics of every single repeat;
            ``"folds"``: metrics of the folds of all repeats, one after the
            other. Single fold models score a little worse than the average.

    Examples:
        >>> from outofsample import OOSCalibratedClassifier, OOSRepeated
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> model = OOSRepeated(OOSCalibratedClassifier(RandomForestClassifier()), n_repeats=5)
        >>> model.fit(X, y)
        >>> model.predict_proba(X)  # mean of 5 out-of-sample probabilities per row
        >>> model.spread(X)         # their standard deviation
    """

    def __init__(
        self,
        estimator: Any = None,
        n_repeats: int = 5,
        *,
        id_col: str | int | None = "id",
        cv: int = 5,
        random_state: Any = None,
        group_col: str | None = None,
        stratified: bool = True,
        scoring: Any = None,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str | None = None,
    ) -> None:
        self.estimator = estimator
        self.n_repeats = n_repeats
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.group_col = group_col
        self.stratified = stratified
        self.scoring = scoring
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        add_new_parameters(self)

    def _wrapped(self) -> Any:
        return self.estimator

    # The first repeat stands for the others where they agree: classes,
    # features, routing and available methods
    @property
    def final_estimator_(self) -> Any:  # type: ignore[override]
        """The first repeat."""
        try:
            return self.repeats_[0]
        except AttributeError:
            raise AttributeError("OOSRepeated is not fitted yet") from None

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSRepeated:
        """Fit the wrapper ``n_repeats`` times on different folds.

        Args:
            X: Training data with ID (and optionally group) columns.
            y: Target values.
            ids: Explicit ID array.
            sample_weight: Sample weights, passed to the wrapper's ``fit``.
            **fit_params: Passed to the wrapper's ``fit``.

        Returns:
            self
        """
        is_int = isinstance(self.n_repeats, (int, np.integer))
        if not is_int or isinstance(self.n_repeats, bool) or self.n_repeats < 1:
            raise ValueError(f"n_repeats must be an int >= 1, got {self.n_repeats!r}")
        if not isinstance(check_cv(self.cv), int):
            raise ValueError("OOSRepeated needs an integer cv: a splitter gives the same folds")
        fit_params = merge_sample_weight(fit_params, sample_weight)
        rows = fit_rows(self, X, ids)
        y_arr = validate_target(y)
        frame = with_group_column(self, rows.features, rows)
        seeds = check_random_state(self.random_state).randint(2**31 - 1, size=self.n_repeats)
        template = self._template()

        repeats = []
        with content_as_ids(rows):
            for r, seed in enumerate(seeds.tolist()):
                wrapper = clone(template).set_params(random_state=seed)
                if r > 0 and _can_skip_general(wrapper):
                    # New rows never use the general models of later repeats
                    wrapper.set_params(new_rows="average")
                with warnings.catch_warnings():
                    if r > 0:  # the first repeat has said everything about the data
                        warnings.simplefilter("ignore", UserWarning)
                    wrapper.fit(frame, y_arr, ids=rows.ids, **fit_params)
                repeats.append(wrapper)
        self.repeats_ = repeats
        self._new_rows_in_fit_ = _new_rows(repeats[0])
        self._store_oos(frame, y_arr, rows.ids)
        return self

    def _template(self) -> Any:
        """The unfitted wrapper with the shared parameters."""
        from ._estimators import OOSModel, _OOSBase
        from ._transformer import OOSTransformer

        inner = self.estimator
        if isinstance(inner, (OOSTransformer, OOSRepeated)):
            raise ValueError(f"OOSRepeated does not support {type(inner).__name__}")
        shared = shared_parameters(self)
        if isinstance(inner, (_OOSBase, DelegatingWrapper)) or is_composite(inner):
            shared = {k: v for k, v in shared.items() if k in inner.get_params(deep=False)}
            return clone(inner).set_params(**shared)
        return OOSModel(clone(inner), stratified=self.stratified, scoring=self.scoring, **shared)

    def _store_oos(self, frame: pd.DataFrame, y: np.ndarray, ids: np.ndarray) -> None:
        """Averaged predictions of the training rows, and their metrics."""
        self._row_labels_ = frame.index.to_numpy()
        self._oos_ids_ = ids
        self._oos_preds_ = self.predict(frame, ids=ids)
        has_proba = hasattr(self, "predict_proba")
        self._oos_probs_ = self.predict_proba(frame, ids=ids) if has_proba else None
        is_clf = is_classifier(self.repeats_[0])
        scoring = resolve_scoring(self.scoring, is_clf, strict=self.strict)
        if is_clf:
            check_computable(self.scoring, scoring, self, self.classes_, strict=self.strict)

        def metrics(labels: Any, probs: Any, part: Any = slice(None)) -> dict[str, float]:
            return compute_fold_metrics(
                y[part],
                labels[part],
                None if probs is None else probs[part],
                is_clf,
                scoring,
                classes=self.classes_ if is_clf else None,
            )

        # The final output of every repeat, so that all numbers are of one kind
        labels = self.predict_repeats(frame, ids=ids)
        probs = None
        if has_proba or (hasattr(self, "decision_function") and len(self.classes_) == 2):
            method = "predict_proba" if has_proba else "decision_function"
            probs = self.predict_repeats(frame, ids=ids, method=method)
        rows = predict_rows(self, frame, ids, check=False)
        repeats, folds = [], []
        for r, repeat in enumerate(self.repeats_):
            single = None if probs is None else probs[r]
            repeats.append(metrics(labels[r], single))
            if _router(repeat)[1] is not None:  # bags have no folds
                routes = _routes(repeat, rows)
                folds += [metrics(labels[r], single, routes == k) for k in np.unique(routes)]
        self._cv_results_ = {
            "overall": metrics(self._oos_preds_, None if probs is None else probs.mean(axis=0)),
            "repeats": repeats,
            "folds": folds,
        }
        # The statistics describe prediction calls, not fit
        self.__dict__.pop("_last_routing_", None)

    # ------------------------------------------------------------------
    # Combining the repeats
    # ------------------------------------------------------------------

    def predict_repeats(
        self, X: Any, *, ids: Any | None = None, method: str = "predict", **kwargs: Any
    ) -> np.ndarray:
        """Output of every single repeat.

        Args:
            X: Input data.
            ids: Explicit ID array.
            method: ``"predict"``, ``"predict_proba"``, ``"predict_interval"``
                or another prediction method of the wrapper.
            **kwargs: Passed to the method.

        Returns:
            Array with the repeats as first axis. For new rows and
            ``new_rows="global"``, all repeats hold the output of the one
            general model.
        """
        check_is_fitted(self)
        rows = predict_rows(self, X, ids)
        frame = with_group_column(self, rows.features, rows)
        average = self._averages_new_rows()
        first = self.repeats_[0]
        if self.new_rows is not None:
            first.new_rows = self.new_rows
        outputs = [np.asarray(getattr(first, method)(frame, ids=rows.ids, **kwargs))]
        self._last_routing_ = first.last_routing_
        new = _routes(first, rows) == -1
        for repeat in self.repeats_[1:]:
            if _can_skip_general(repeat):
                repeat.new_rows = "average"
            out = np.asarray(getattr(repeat, method)(frame, ids=rows.ids, **kwargs))
            if new.any() and not average:
                out = np.where(new.reshape(-1, *[1] * (out.ndim - 1)), outputs[0], out)
            outputs.append(out)
        return np.stack(outputs)

    def _averages_new_rows(self) -> bool:
        setting = self._new_rows_in_fit_ if self.new_rows is None else self.new_rows
        return setting == "average"

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Metrics of the averaged predictions and of every repeat."""
        check_is_fitted(self)
        return self._cv_results_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call (first repeat)."""
        return self._last_routing_

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Mean prediction, or the label with the highest mean probability.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples,)``.
        """
        check_is_fitted(self)
        if not is_classifier(self.repeats_[0]):
            return self.predict_repeats(X, ids=ids).mean(axis=0)
        if hasattr(self, "predict_proba") and not _has_cutoff(self.repeats_[0]):
            return pick_labels(np.asarray(self.classes_), self.predict_proba(X, ids=ids))
        votes = self.predict_repeats(X, ids=ids)
        counts = np.stack([(votes == label).sum(axis=0) for label in self.classes_])
        return self.classes_[counts.argmax(axis=0)]

    @available_if(_wrapped_has("predict_proba"))
    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Mean class probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, n_classes)``.
        """
        return self.predict_repeats(X, ids=ids, method="predict_proba").mean(axis=0)

    @available_if(_wrapped_has("decision_function"))
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Mean decision values.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Decision values.
        """
        return self.predict_repeats(X, ids=ids, method="decision_function").mean(axis=0)

    @available_if(_wrapped_has("predict_interval"))
    def predict_interval(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Median of the interval ends (see the class description).

        Args:
            X: Input data.
            ids: Explicit ID array.
            **kwargs: Passed to the wrapper, e.g. ``alpha``.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        return np.median(
            self.predict_repeats(X, ids=ids, method="predict_interval", **kwargs), axis=0
        )

    @available_if(_wrapped_has("predict_interval"))
    def interval_width(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Width of every interval."""
        lower, upper = self.predict_interval(X, ids=ids, **kwargs).T
        return upper - lower

    @available_if(_wrapped_has("predict_set"))
    def predict_set(
        self, X: Any, *, ids: Any | None = None, return_labels: bool = False, **kwargs: Any
    ) -> Any:
        """Labels in more than half of the prediction sets.

        Args:
            X: Input data.
            ids: Explicit ID array.
            return_labels: Return a list of label arrays, not a matrix.
            **kwargs: Passed to the wrapper, e.g. ``alpha``.

        Returns:
            Boolean matrix of shape ``(n_samples, n_classes)``, or the list.
        """
        share = self.predict_repeats(X, ids=ids, method="predict_set", **kwargs).mean(axis=0)
        sets = share > 0.5
        # No set stays empty: without a majority the labels with most votes are in
        most = share.max(axis=1, keepdims=True)
        sets |= (most <= 0.5) & (most > 0) & (share == most)
        return [self.classes_[row] for row in sets] if return_labels else sets

    @available_if(_wrapped_has("predict_set"))
    def set_size(self, X: Any, *, ids: Any | None = None, **kwargs: Any) -> np.ndarray:
        """Number of labels in every set."""
        return self.predict_set(X, ids=ids, **kwargs).sum(axis=1)

    @available_if(_wrapped_has("coverage"))
    def coverage(self, X: Any, y: Any, *, ids: Any | None = None, **kwargs: Any) -> float:
        """Share of rows whose target is in the combined interval or set.

        Args:
            X: Input data.
            y: True targets.
            ids: Explicit ID array.
            **kwargs: Passed to the wrapper, e.g. ``alpha``.

        Returns:
            Empirical coverage.
        """
        y_arr = validate_target(y)
        if hasattr(self, "predict_interval"):
            return interval_coverage(y_arr, self.predict_interval(X, ids=ids, **kwargs))
        sets = self.predict_set(X, ids=ids, **kwargs)
        return float((sets & (y_arr[:, None] == np.asarray(self.classes_)[None, :])).any(1).mean())

    def spread(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Standard deviation of a row's scores over the repeats.

        For classifiers with probabilities it refers to these, one column per
        class. It measures the influence of the split (and of random
        training), not the full uncertainty of a prediction.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array with the shape of ``predict_proba`` or ``predict``. NaN for new
            rows, unless ``new_rows="average"``: one general model scores them,
            so there is nothing to compare.
        """
        has_proba = hasattr(self, "predict_proba")
        if is_classifier(self.repeats_[0]) and not has_proba:
            raise ValueError("spread needs predict_proba for classifiers")
        method = "predict_proba" if has_proba else "predict"
        spread = self.predict_repeats(X, ids=ids, method=method).std(axis=0)
        if not self._averages_new_rows():
            rows = predict_rows(self, X, ids, check=False)
            spread[_routes(self.repeats_[0], rows) == -1] = np.nan
        return spread

    def score(
        self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any | None = None
    ) -> float:
        """Accuracy or R^2 of the combined predictions.

        Args:
            X: Input data.
            y: True targets or labels.
            ids: Explicit ID array.
            sample_weight: Sample weights.

        Returns:
            Score.
        """
        from sklearn.metrics import accuracy_score, r2_score

        metric = accuracy_score if is_classifier(self.repeats_[0]) else r2_score
        y_scored, preds, weight = drop_unscored(self.predict(X, ids=ids), y, sample_weight)
        return metric(y_scored, preds, sample_weight=weight)

    def get_oos_predictions(self) -> pd.DataFrame:
        """Averaged out-of-sample predictions of the training rows.

        Returns:
            DataFrame in the order of the training data and with its index:
            ``id``, ``prediction`` and, for classifiers with probabilities,
            ``probability_<class>``. There is no ``fold``, because every
            repeat has other folds. Not available for loaded models.
        """
        from ._estimators import oos_frame

        check_is_fitted(self)
        if not hasattr(self, "_oos_preds_"):
            raise ValueError("OOS predictions are only available after fit(), not after loading")
        return oos_frame(
            pd.Index(self._row_labels_),
            self._oos_ids_,
            None,
            self._oos_preds_,
            self._oos_probs_,
            getattr(self, "classes_", None),
        )

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "repeats_")


def _has_cutoff(wrapper: Any) -> bool:
    """True if a fitted wrapper cuts its scores somewhere else than at the largest one."""
    while wrapper is not None:
        if hasattr(wrapper, "best_threshold_"):
            return True
        wrapper = getattr(wrapper, "final_estimator_", None)
    return False


def _can_skip_general(wrapper: Any) -> bool:
    """True if the wrapper can be fitted and used without a general model."""
    from ._search import OOSSearch

    if isinstance(wrapper, OOSSearch):
        return False
    if hasattr(wrapper, "steps") and isinstance(wrapper.steps[-1][1], OOSSearch):
        return False
    return "new_rows" in wrapper.get_params(deep=False)


def _new_rows(wrapper: Any) -> str:
    """Setting in effect in a fitted wrapper."""
    while getattr(wrapper, "new_rows", "global") is None:
        wrapper = wrapper.final_estimator_
    return getattr(wrapper, "new_rows", "global")


def _routes(wrapper: Any, rows: Any) -> np.ndarray:
    """Fold of every row in one repeat, ``-1`` for new rows."""
    owner, n_folds = _router(wrapper)
    return owner._bag_rows(rows) if n_folds is None else route_rows(owner, rows)
