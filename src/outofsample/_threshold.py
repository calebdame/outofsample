"""Decision cutoff chosen from out-of-sample scores.

``OOSThresholdClassifier`` is the counterpart of scikit-learn's
``TunedThresholdClassifierCV``: it chooses the cutoff of a binary classifier
for a metric, a metric under a constraint, or a gain per outcome. All scores
it looks at come from models that never saw the row, and the value it
reports is measured with cutoffs chosen without the fold it is measured on.

The defaults come from the study in ``benchmarks/cutoff_study.py``;
``docs/best-cutoff.md`` has the numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted

from ._estimators import OOSClassifier
from ._routing import unit_codes
from ._rows import fit_rows
from ._sklearn import WrapperTagsMixin, if_estimator_has, merge_sample_weight
from ._time import TimeFolds
from ._validation import reset_fitted_state, validate_target

_OUTCOMES = ("tp", "fp", "fn", "tn")
_RESPONSE_METHODS = ("auto", "predict_proba", "decision_function")


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, and 0 where b is 0 (as scikit-learn's metrics do)."""
    return np.divide(a, b, out=np.zeros(np.shape(a), dtype=float), where=b > 0)


_METRICS = {
    "accuracy": lambda tp, fp, fn, tn: _ratio(tp + tn, tp + fp + fn + tn),
    "balanced_accuracy": lambda tp, fp, fn, tn: (_ratio(tp, tp + fn) + _ratio(tn, tn + fp)) / 2,
    "f1": lambda tp, fp, fn, tn: _ratio(2 * tp, 2 * tp + fp + fn),
    "precision": lambda tp, fp, fn, tn: _ratio(tp, tp + fp),
    "recall": lambda tp, fp, fn, tn: _ratio(tp, tp + fn),
}


def metric_values(scoring: Any, tp: Any, fp: Any, fn: Any, tn: Any) -> np.ndarray:
    """Value of a metric, or of a gain per outcome, for arrays of confusion counts.

    Args:
        scoring: A name in ``_METRICS`` or a dict with a gain for some of
            ``"tp"``, ``"fp"``, ``"fn"``, ``"tn"`` (mean gain per row).
        tp, fp, fn, tn: Counts (or summed weights), arrays of one shape.

    Returns:
        Array of that shape.
    """
    counts = [np.asarray(c, dtype=float) for c in (tp, fp, fn, tn)]
    if isinstance(scoring, dict):
        gain = np.zeros_like(counts[0])
        rows = np.zeros_like(counts[0])
        for name, count in zip(_OUTCOMES, counts, strict=True):
            gain = gain + scoring.get(name, 0.0) * count
            rows = rows + count
        return _ratio(gain, rows)
    return _METRICS[scoring](*counts)


class ScoreCurve:
    """Confusion counts for every way to cut a set of scores.

    Candidate 0 predicts no row positive. Candidate ``j >= 1`` predicts the
    rows with the ``j`` largest distinct scores positive. ``cuts[j]`` is the
    cutoff of candidate ``j`` for the rule ``score >= cutoff``: halfway
    between the last score it includes and the first it leaves out.

    Args:
        positive: Boolean array, True for rows of the positive class.
        score: Finite scores, larger for the positive class.
    """

    def __init__(self, positive: np.ndarray, score: np.ndarray) -> None:
        order = np.argsort(-score, kind="stable")
        ordered = score[order]
        self._order = order
        self._positive = positive[order].astype(float)
        # Last row of every run of equal scores
        self._ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
        distinct = ordered[self._ends]
        below = np.r_[distinct[1:], distinct[-1]]
        self.cuts = np.r_[np.nextafter(distinct[0], np.inf), (distinct + below) / 2]

    def counts(self, weight: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """``tp, fp, fn, tn`` per candidate; ``weight`` is per row, in input order."""
        w = np.ones(len(self._order)) if weight is None else weight[self._order]
        tp = np.r_[0.0, np.cumsum(w * self._positive)[self._ends]]
        fp = np.r_[0.0, np.cumsum(w * (1 - self._positive))[self._ends]]
        return tp, fp, tp[-1] - tp, fp[-1] - fp

    def objective(
        self, scoring: Any, constraint: tuple[str, float] | None, weight: np.ndarray | None = None
    ) -> np.ndarray:
        """Value to maximise per candidate; ``-inf`` where the constraint fails."""
        counts = self.counts(weight)
        value = metric_values(scoring, *counts)
        if constraint is not None:
            value = np.where(metric_values(constraint[0], *counts) >= constraint[1], value, -np.inf)
        return value

    def best_cut(
        self, scoring: Any, constraint: tuple[str, float] | None, weight: np.ndarray | None = None
    ) -> float:
        """Cutoff of the best candidate (the middle one of exact ties); NaN if none qualifies."""
        value = self.objective(scoring, constraint, weight)
        top = value.max()
        if not np.isfinite(top):
            return float("nan")
        best = np.flatnonzero(value == top)
        return float(self.cuts[best[len(best) // 2]])


def _score_of(
    scoring: Any, positive: np.ndarray, predicted: np.ndarray, weight: Any = 1.0
) -> float:
    """Metric of predictions, with optional row weights."""
    w = np.broadcast_to(np.asarray(weight, dtype=float), positive.shape)
    counts = (
        w[predicted & positive].sum(),
        w[predicted & ~positive].sum(),
        w[~predicted & positive].sum(),
        w[~predicted & ~positive].sum(),
    )
    return float(metric_values(scoring, *counts))


class OOSThresholdClassifier(WrapperTagsMixin, ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Binary classifier whose decision cutoff is chosen from out-of-sample scores.

    Wraps an ``OOSClassifier``. The cutoff maximises ``scoring`` over the
    out-of-sample scores of the training rows, so no score comes from a model
    that saw the row. ``predict`` applies the cutoff to the scores of the
    usual routing: training IDs use the fold model that held them out, unseen
    IDs the general model.

    Choosing a cutoff and measuring its value on the same scores is
    optimistic. ``best_score_`` is therefore measured with cutoffs chosen
    without the fold they are applied to, and ``best_score_interval_`` comes
    from resamples that score a cutoff only on rows it was not chosen on.

    Parameters
    ----------
    estimator : estimator
        A binary classifier with ``predict_proba`` or ``decision_function``.
    scoring : str or dict, default="balanced_accuracy"
        What the cutoff maximises: ``"balanced_accuracy"``, ``"f1"``,
        ``"accuracy"``, ``"precision"`` or ``"recall"``, or a dict with the
        gain of an outcome, for example ``{"tp": 50, "fp": -5, "fn": -100}``
        (keys ``"tp"``, ``"fp"``, ``"fn"``, ``"tn"``; missing keys count 0;
        the value is the mean gain per row, costs are negative gains).
    constraint : tuple (str, float) or None, default=None
        A metric that must reach a minimum, for example
        ``scoring="precision", constraint=("recall", 0.8)``: the most precise
        cutoff that still finds 80% of the positives. The constraint holds on
        the training scores; on new data it holds on average, not for sure.
    pos_label : label or None, default=None
        The positive class. ``None`` takes ``classes_[1]``.
    response_method : {"auto", "predict_proba", "decision_function"}, default="auto"
        Method of the classifier that gives the scores. ``"auto"`` takes
        ``predict_proba`` if the classifier has it, else
        ``decision_function``.
    n_resamples : int, default=200
        Number of bootstrap resamples of the out-of-sample scores. They give
        the cutoff (the median of the cutoffs chosen on the resamples) and
        the intervals. More resamples make the interval ends steadier; the
        time grows in proportion. ``0`` takes the best cutoff of the scores
        as they are and gives no intervals.
    confidence_level : float, default=0.95
        Level of ``best_score_interval_`` and ``best_threshold_interval_``.
    id_col, cv, random_state, stratified, verbose, group_col, strict, n_jobs, new_rows
        As in ``OOSClassifier``. With ``new_rows="average"`` the cutoff, chosen on the
        scores of single fold models, is applied to their mean.
        ``random_state`` also seeds the resamples.

    Attributes
    ----------
    best_threshold_ : float
        The cutoff: ``predict`` returns ``pos_label`` when the score is at
        least this value.
    best_score_ : float
        Value of ``scoring`` when every fold is predicted with a cutoff chosen
        on the other folds (with time-based folds: on earlier folds).
    best_score_interval_ : tuple of float or None
        Percentile interval of ``scoring`` on the rows left out of a resample,
        with the cutoff chosen on that resample.
    best_threshold_interval_ : tuple of float or None
        Percentile interval of the cutoffs chosen on the resamples.
    optimistic_score_ : float
        Value of ``scoring`` at ``best_threshold_`` on the scores it was
        chosen on. Shown for comparison; this is what a search on one set of
        scores reports.
    constraint_score_ : float
        Value of the constraint metric measured like ``best_score_`` (only
        with ``constraint``).
    thresholds_, scores_ : ndarray
        Every candidate cutoff and the value of ``scoring`` on the training
        scores at that cutoff (``-inf`` where the constraint fails).
    n_unscored_ : int
        Training rows without an out-of-sample score (first block of
        time-based folds). They take no part in the search.
    oos_classifier_ : OOSClassifier
        The fitted inner wrapper.
    classes_ : ndarray
        The two class labels.
    """

    def __init__(
        self,
        estimator: Any = None,
        *,
        scoring: str | dict[str, float] = "balanced_accuracy",
        constraint: tuple[str, float] | None = None,
        pos_label: Any = None,
        response_method: str = "auto",
        n_resamples: int = 200,
        confidence_level: float = 0.95,
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        stratified: bool = True,
        verbose: int = 0,
        group_col: str | None = None,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str = "global",
    ) -> None:
        self.estimator = estimator
        self.scoring = scoring
        self.constraint = constraint
        self.pos_label = pos_label
        self.response_method = response_method
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.stratified = stratified
        self.verbose = verbose
        self.group_col = group_col
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "best_threshold_")

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False  # one cutoff separates two classes
        return tags

    def _more_tags(self) -> dict[str, Any]:  # scikit-learn < 1.6
        return {"binary_only": True}

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Overall and per-fold metrics from the inner OOS classifier (cutoff of the estimator)."""
        check_is_fitted(self)
        return self.oos_classifier_.cv_results_

    @property
    def id_to_fold_(self) -> dict[Any, int]:
        """ID-to-fold mapping from the inner OOS classifier."""
        check_is_fitted(self)
        return self.oos_classifier_.id_to_fold_

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call."""
        check_is_fitted(self)
        return self.oos_classifier_.last_routing_

    def _validate_params(self) -> None:
        if isinstance(self.scoring, dict):
            unknown = sorted(set(self.scoring) - set(_OUTCOMES))
            if unknown or not self.scoring:
                raise ValueError(
                    f"a scoring dict gives gains for {_OUTCOMES}, got keys {sorted(self.scoring)}"
                )
        elif self.scoring not in _METRICS:
            raise ValueError(
                f"scoring must be one of {sorted(_METRICS)} or a dict of gains per outcome, "
                f"got {self.scoring!r}"
            )
        if self.constraint is not None:
            valid = (
                isinstance(self.constraint, (tuple, list))
                and len(self.constraint) == 2
                and self.constraint[0] in _METRICS
                and not isinstance(self.constraint[1], bool)
                and isinstance(self.constraint[1], (int, float, np.integer, np.floating))
            )
            if not valid:
                raise ValueError(
                    f"constraint must be None or (metric, minimum) with a metric in "
                    f"{sorted(_METRICS)}, for example ('recall', 0.8); got {self.constraint!r}"
                )
        if self.response_method not in _RESPONSE_METHODS:
            raise ValueError(
                f"response_method must be one of {_RESPONSE_METHODS}, got {self.response_method!r}"
            )
        if (
            isinstance(self.n_resamples, bool)
            or not isinstance(self.n_resamples, (int, np.integer))
            or self.n_resamples < 0
        ):
            raise ValueError(f"n_resamples must be an int >= 0, got {self.n_resamples!r}")
        if isinstance(self.confidence_level, bool) or not 0 < self.confidence_level < 1:
            raise ValueError(f"confidence_level must be in (0, 1), got {self.confidence_level!r}")

    def _constraint(self) -> tuple[str, float] | None:
        return None if self.constraint is None else (self.constraint[0], float(self.constraint[1]))

    def _scores(self, X: Any, ids: Any | None) -> np.ndarray:
        """Score of the positive class for every row, from the routed models."""
        inner = self.oos_classifier_
        inner.new_rows = self.new_rows
        if self._response_method_ == "predict_proba":
            column = int(np.flatnonzero(self.classes_ == self._pos_label_)[0])
            return np.asarray(inner.predict_proba(X, ids=ids), dtype=float)[:, column]
        score = np.asarray(inner.decision_function(X, ids=ids), dtype=float)
        # decision_function is the score of classes_[1]
        return score if self._pos_label_ == self.classes_[1] else -score

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        ids: Any | None = None,
        sample_weight: Any | None = None,
        **fit_params: Any,
    ) -> OOSThresholdClassifier:
        """Fit the OOS classifier and choose the cutoff from its out-of-sample scores.

        Args:
            X: Training data, optionally containing the ID column.
            y: Labels of two classes.
            ids: Explicit ID array when X does not contain an ID column.
            sample_weight: Sample weights, passed to the underlying ``fit``.
                The cutoff search counts every row once.
            **fit_params: Passed to the underlying estimator's ``fit``.

        Returns:
            self

        Raises:
            ValueError: If ``y`` does not have two classes, the estimator has
                no usable response method, or no cutoff meets ``constraint``.
        """
        fit_params = merge_sample_weight(fit_params, sample_weight)
        self._validate_params()
        y_arr = validate_target(y, single_output_for=type(self).__name__)
        reset_fitted_state(self)
        if type_of_target(y_arr) == "multiclass":
            raise ValueError(
                f"Only binary classification is supported. y has {len(pd.unique(y_arr))} "
                "classes, and one cutoff cannot separate more than two."
            )
        inner = OOSClassifier(
            estimator=self.estimator,
            id_col=self.id_col,
            cv=self.cv,
            random_state=self.random_state,
            stratified=self.stratified,
            verbose=self.verbose,
            group_col=self.group_col,
            strict=self.strict,
            n_jobs=self.n_jobs,
            new_rows=self.new_rows,
        )
        inner.fit(X, y_arr, ids=ids, **fit_params)
        classes = inner.classes_
        if len(classes) != 2:
            raise ValueError(
                f"Only binary classification is supported. y has {len(classes)} class."
            )
        pos_label = classes[1] if self.pos_label is None else self.pos_label
        if isinstance(pos_label, np.generic):
            pos_label = pos_label.item()  # a plain Python value, for saving
        if pos_label not in classes:
            raise ValueError(
                f"pos_label {pos_label!r} is not one of the classes {classes.tolist()}"
            )
        methods = (
            ("predict_proba", "decision_function")
            if self.response_method == "auto"
            else (self.response_method,)
        )
        available = [m for m in methods if hasattr(inner.models_[0], m)]
        if not available:
            raise ValueError(
                f"{type(self.estimator).__name__} has none of the methods {methods} that give "
                "the scores for the cutoff."
            )

        self.oos_classifier_ = inner
        self.classes_ = classes
        self._pos_label_ = pos_label
        self._response_method_ = available[0]
        self.n_features_in_ = inner.n_features_in_
        if hasattr(inner, "feature_names_in_"):
            self.feature_names_in_ = inner.feature_names_in_

        # Out-of-sample score and fold of every training row; rows without a
        # score (first block of time-based folds) stay out of everything
        score = self._scores(X, ids)
        fold = np.full(len(y_arr), -1)
        for k, held_out in enumerate(inner.oos_index_):
            fold[held_out] = k
        scored = np.isfinite(score) & (fold >= 0)
        self.n_unscored_ = int(len(y_arr) - scored.sum())
        rows = fit_rows(inner, X, ids)
        self._search(
            y_arr[scored] == pos_label,
            score[scored],
            fold[scored],
            unit_codes(rows.ids, rows.groups)[scored],
        )
        return self

    def _search(
        self, positive: np.ndarray, score: np.ndarray, fold: np.ndarray, unit: np.ndarray
    ) -> None:
        scoring, constraint = self.scoring, self._constraint()
        curve = ScoreCurve(positive, score)
        self.thresholds_ = curve.cuts
        self.scores_ = curve.objective(scoring, constraint)
        if not np.isfinite(self.scores_.max()):
            raise ValueError(
                f"No cutoff reaches {constraint[0]} >= {constraint[1]} on the out-of-sample "  # type: ignore[index]
                "scores. Lower the minimum or improve the model."
            )

        # Bootstrap weights: whole units (rows that share an ID or a group)
        rng = check_random_state(self.random_state)
        _, unit = np.unique(unit, return_inverse=True)
        n_units = unit.max() + 1
        weights = []
        for _ in range(int(self.n_resamples)):
            drawn = rng.multinomial(n_units, np.full(n_units, 1 / n_units))
            # One byte per row and resample: how often a unit was drawn is a small number
            weights.append(drawn.astype(np.min_scalar_type(int(drawn.max())))[unit])

        def choose(keep: np.ndarray | None = None) -> tuple[float, np.ndarray]:
            """Cutoff from the rows in ``keep``, and the cutoff of every resample."""
            if not weights:
                mask = None if keep is None else keep.astype(float)
                return curve.best_cut(scoring, constraint, mask), np.empty(0)
            cuts = np.array(
                [
                    curve.best_cut(scoring, constraint, w if keep is None else w * keep)
                    for w in weights
                ]
            )
            usable = cuts[np.isfinite(cuts)]
            if not len(usable):
                return float("nan"), cuts
            return float(np.median(usable)), cuts

        self.best_threshold_, cuts = choose()
        predicted = score >= self.best_threshold_
        self.optimistic_score_ = _score_of(scoring, positive, predicted)

        # Honest value: every fold predicted with a cutoff chosen without it
        forward = isinstance(self.cv, TimeFolds)
        honest = np.zeros(len(score), dtype=bool)
        judged = np.zeros(len(score), dtype=bool)
        for k in np.unique(fold):
            others = fold < k if forward else fold != k
            if not others.any():
                continue
            cut, _ = choose(others)
            if np.isfinite(cut):
                honest[fold == k] = score[fold == k] >= cut
                judged |= fold == k
        self.best_score_ = (
            _score_of(scoring, positive[judged], honest[judged]) if judged.any() else float("nan")
        )
        if constraint is not None:
            self.constraint_score_ = (
                _score_of(constraint[0], positive[judged], honest[judged])
                if judged.any()
                else float("nan")
            )

        # Intervals: a cutoff chosen on a resample is scored on the rows left out of it
        self.best_score_interval_ = None
        self.best_threshold_interval_ = None
        if weights:
            tail = (1 - self.confidence_level) / 2
            left_out = [
                _score_of(scoring, positive[w == 0], score[w == 0] >= cut)
                for w, cut in zip(weights, cuts, strict=True)
                if np.isfinite(cut) and (w == 0).any()
            ]
            usable = cuts[np.isfinite(cuts)]
            if left_out and len(usable):
                low, high = np.quantile(left_out, [tail, 1 - tail])
                self.best_score_interval_ = (float(low), float(high))
                low, high = np.quantile(usable, [tail, 1 - tail])
                self.best_threshold_interval_ = (float(low), float(high))

    def predict(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict ``pos_label`` where the score reaches ``best_threshold_``.

        Rows without a score (rows before the training period of time-based
        folds) get what the inner classifier returns for them.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of class labels.
        """
        check_is_fitted(self)
        score = self._scores(X, ids)
        negative = self.classes_[self.classes_ != self._pos_label_][0]
        labels = np.where(score >= self.best_threshold_, self._pos_label_, negative)
        missing = ~np.isfinite(score)
        if missing.any():
            fallback = np.asarray(self.oos_classifier_.predict(X, ids=ids), dtype=object)
            labels = np.where(missing, fallback, labels.astype(object))
        return labels

    @if_estimator_has("predict_proba")
    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Class probabilities of the inner classifier (the cutoff does not change them)."""
        check_is_fitted(self)
        self.oos_classifier_.new_rows = self.new_rows
        return self.oos_classifier_.predict_proba(X, ids=ids)

    @if_estimator_has("decision_function")
    def decision_function(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Decision scores of the inner classifier."""
        check_is_fitted(self)
        self.oos_classifier_.new_rows = self.new_rows
        return self.oos_classifier_.decision_function(X, ids=ids)

    def score(self, X: Any, y: Any, *, ids: Any | None = None, sample_weight: Any = None) -> float:
        """Mean accuracy of ``predict`` on the given data."""
        from sklearn.metrics import accuracy_score

        return float(accuracy_score(y, self.predict(X, ids=ids), sample_weight=sample_weight))

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)
