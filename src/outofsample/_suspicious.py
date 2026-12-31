"""Rank rows whose label disagrees with the model that never saw them.

``suspicious_rows`` needs nothing but a fitted wrapper and labelled rows: it
asks the wrapper for predictions, which are out-of-sample for every row, and
compares them with the given labels. Classification follows confident
learning (Northcutt, Jiang and Chuang, 2021, "Confident Learning: Estimating
Uncertainty in Dataset Labels", JAIR 70); regression ranks by the
out-of-sample residual, scaled by how hard rows of that kind are to predict.

The defaults come from the studies in ``benchmarks/suspicious_rows_*.py``;
``docs/suspicious-rows.md`` has the numbers.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from ._diagnostics import routing_report
from ._polars import like_input, to_numpy, to_pandas
from ._validation import extract_ids_and_features, validate_target

#: Share of flagged rows above which the model is more likely to blame than the labels
_MANY_FLAGS = 0.3
_SCORES = ("self_confidence", "margin")


def suspicious_rows(
    model: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None = None,
    score: str = "self_confidence",
    scale: bool = True,
) -> pd.DataFrame:
    """Rank rows by how strongly their label disagrees with an out-of-sample prediction.

    Every row is scored by a model that never saw it: training rows by the
    fold model that held them out, new rows by the general model. A label
    that such a model finds implausible is either wrong or belongs to an
    unusual row; the table says which rows to look at first, not which
    labels are wrong.

    Parameters
    ----------
    model : fitted outofsample wrapper
        A classifier with ``predict_proba`` (``OOSClassifier``,
        ``OOSCalibratedClassifier``, ``OOSConformalClassifier``,
        ``OOSStackingClassifier``, ``OOSPipeline``, ``OOSSearch``,
        ``OOSRepeated``) or a regressor.
    X : array-like of shape (n_samples, n_features)
        Rows to rank, normally the training data, in the layout ``model``
        was fitted with (ID and group columns included).
    y : array-like of shape (n_samples,)
        The given labels or target values of these rows.
    ids : array-like, optional
        Explicit ID array when ``X`` does not contain an ID column.
    score : {"self_confidence", "margin"}, default="self_confidence"
        Classification only. ``"self_confidence"``: one minus the probability
        of the given label. ``"margin"``: largest probability of another class
        minus the probability of the given label. Both give the same order
        for two classes.
    scale : bool, default=True
        Regression only. Divide the absolute residual by the local
        difficulty, so that a large residual counts for less where large
        residuals are normal. The difficulty is the out-of-sample prediction
        of the absolute residual by a copy of ``model`` that is fitted on the
        rows given here, which costs as much as fitting ``model`` once more
        (all repeats of an ``OOSRepeated``, the whole search of an ``OOSSearch``).
        ``False`` ranks by the absolute residual.

    Returns
    -------
    DataFrame
        One line per row of ``X``, most suspicious first, indexed by the row
        position in ``X``:

        ``id``
            ID of the row.
        ``given_label``
            The label or target value in ``y``.
        ``suggested_label``
            Classification: the most probable class among those the model is
            confident about (see Notes). Regression: the out-of-sample
            prediction.
        ``score``
            Larger is more suspicious. Classification: see ``score``.
            Regression: absolute out-of-sample residual, divided by the local
            difficulty with ``scale=True``.
        ``p_value``
            Share of rows that are at least as suspicious; in classification
            among the rows with the same given label. Small values mark rows
            that stand out (see Notes).
        ``flagged`` (classification only)
            True for likely label errors by the confident-learning rule.

        Rows without an out-of-sample score (the first block of a time-based
        split) are never given an in-sample score. They take no part in the
        thresholds, p-values and flags, have NaN in ``score`` and
        ``p_value``, come last, and are counted in a warning and in
        ``result.attrs["n_unscored"]``.

    Notes
    -----
    Classification uses confident learning. The threshold of a class is the
    mean out-of-sample probability of that class over the rows labelled with
    it. A row is confidently of a class when its probability reaches the
    threshold of that class, which adjusts for classes the model predicts with
    more or less confidence. Among the confident rows with a given label, the
    share that is confidently of another class estimates the share of wrong
    labels in that class. That share of the rows with the label is flagged,
    starting with the lowest probability of the given label, except rows
    whose given label is the most probable class ("prune by class" in the
    paper).

    ``p_value`` is a conformal p-value: for a row that is exchangeable with
    the rows it is compared with, the chance of a value of at most ``p`` is at
    most ``p``. It cannot be smaller than one over the number of compared
    rows, and many wrong labels in one class hide each other, so use it to
    read the rank, not to count errors.

    Regression with ``scale=True``: the difficulty of a row is never taken
    to be less than the median difficulty, so a row in an easy region is
    judged like a typical row and a row in a hard region is judged more
    mildly. Without this floor, small predicted difficulties, which are
    mostly estimation noise, would dominate the ranking.

    Limits: the result is only as good as the model, and a weak model flags
    hard but correct rows. Label errors that follow the features (two classes
    that annotators confuse on the same kind of row) look right to the model
    and are mostly missed. Rows scored by the general model are out-of-sample
    only if the model was not trained on them, which the function cannot
    check; it warns when there are such rows.
    """
    given = X
    X, ids = to_pandas(X), to_numpy(ids)
    stats = _routing(model, X, ids)
    if _is_positive_unlabeled(model):
        raise ValueError(
            "suspicious_rows does not support positive-unlabeled models: an unlabeled row "
            "is not a row with a negative label, so its label cannot be called wrong."
        )
    y_arr = validate_target(y, single_output_for="suspicious_rows")
    if len(y_arr) != stats["n_rows"]:
        raise ValueError(
            f"X and y must have the same length, got {stats['n_rows']} and {len(y_arr)}"
        )
    if pd.isna(y_arr).any():
        raise ValueError("y has missing values; remove these rows or fill in their labels.")
    if stats["n_general"]:
        warnings.warn(
            f"{stats['n_general']} of {stats['n_rows']} rows have IDs unknown to the model and "
            "are scored by the general model. That is out-of-sample only for rows the model "
            "was not trained on; for training rows it hides label errors. Check the IDs with "
            "routing_report.",
            UserWarning,
            stacklevel=2,
        )

    classes = _classes(model)
    if classes is not None:
        columns = _classification(model, X, y_arr, ids, classes, score)
    else:
        columns = _regression(model, X, y_arr, ids, scale)

    table = pd.DataFrame({"id": _display_ids(model, X, ids), **columns})
    n_unscored = int(table["score"].isna().sum())
    if n_unscored:
        warnings.warn(
            f"{n_unscored} of {len(table)} rows have no out-of-sample score (no model was "
            "trained without them, for example the first block of a time-based split). They "
            "are left out of the ranking and listed last.",
            UserWarning,
            stacklevel=2,
        )
    table.attrs["n_unscored"] = n_unscored
    if "flagged" in table and table["flagged"].mean() > _MANY_FLAGS:
        warnings.warn(
            f"{table['flagged'].mean():.0%} of the rows are flagged. That many wrong labels are "
            "unlikely: the model probably cannot tell the classes apart, so its flags mean "
            "little. Check its score in cv_results_.",
            UserWarning,
            stacklevel=2,
        )
    # Stable sort, most suspicious first; rows without a score (NaN) go last
    order = np.argsort(-table["score"].to_numpy(), kind="stable")
    # Polars has no index: the row position becomes the column "row"
    return like_input(given, table.iloc[order], index="row")


# ----------------------------------------------------------------------
# Model inspection (public attributes only)
# ----------------------------------------------------------------------


def _routing(model: Any, X: Any, ids: Any | None) -> dict[str, Any]:
    """Routing statistics of X; raises for anything but a fitted wrapper."""
    if hasattr(model, "steps") and not hasattr(model, "final_estimator_"):
        raise NotFittedError(
            f"This {type(model).__name__} instance is not fitted yet. Call 'fit' first."
        )
    try:
        return routing_report(model, X, ids=ids)
    except TypeError as exc:
        if "outofsample wrapper" not in str(exc):
            raise
        raise TypeError(
            f"suspicious_rows needs a fitted outofsample wrapper, got {type(model).__name__}. "
            "Wrap the estimator, for example OOSClassifier(estimator).fit(X, y), so that "
            "every row is scored by a model that never saw it."
        ) from None


def _is_positive_unlabeled(model: Any) -> bool:
    from ._pu import OOSPUClassifier

    # Pipelines, searches and repeats hold the wrapper in final_estimator_
    while model is not None:
        if isinstance(model, OOSPUClassifier):
            return True
        model = getattr(model, "final_estimator_", None)
    return False


def _classes(model: Any) -> np.ndarray | None:
    """Class labels of a classifier, None for a regressor."""
    classes = getattr(model, "classes_", None)
    return None if classes is None else np.asarray(classes)


def _display_ids(model: Any, X: Any, ids: Any | None) -> np.ndarray:
    """IDs to show next to each row, read the way the wrappers read them."""
    id_col = getattr(model, "id_col", None)
    if ids is None and id_col is None and isinstance(X, pd.DataFrame) and X.index.is_unique:
        return X.index.to_numpy()
    return extract_ids_and_features(X, id_col, ids=ids)[1]


# ----------------------------------------------------------------------
# Classification: confident learning
# ----------------------------------------------------------------------


def _classification(
    model: Any, X: Any, y: np.ndarray, ids: Any | None, classes: np.ndarray, score: str
) -> dict[str, Any]:
    if score not in _SCORES:
        raise ValueError(f"score must be one of {_SCORES}, got {score!r}")
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "suspicious_rows needs class probabilities, but the underlying classifier has "
            "no predict_proba. Use a classifier with probabilities or wrap it in "
            "OOSCalibratedClassifier."
        )
    proba = model.predict_proba(X, ids=ids)
    if isinstance(proba, list) or np.ndim(proba) != 2 or classes.ndim != 1:
        raise ValueError(
            "suspicious_rows supports single-output targets only. Fit one wrapper per "
            "target column."
        )
    proba = np.asarray(proba, dtype=float)

    # Position of every given label in classes_
    position = pd.Index(classes).get_indexer(y)
    unknown = position < 0
    if unknown.any():
        raise ValueError(
            f"y has labels that are not among the classes of the model ({classes.tolist()}): "
            f"{pd.unique(y[unknown]).tolist()[:5]}"
        )

    n = len(y)
    rows = np.arange(n)
    scored = np.isfinite(proba).all(axis=1)
    given = proba[rows, position]
    others = proba.copy()
    others[rows, position] = -np.inf
    best_other = others.max(axis=1)
    suspicion = best_other - given if score == "margin" else 1 - given
    suspicion = np.where(scored, suspicion, np.nan)

    # Confident learning: a class threshold is the mean probability of the
    # class over the rows labelled with it; a class without rows gets none
    thresholds = np.full(len(classes), np.nan)
    for k in range(len(classes)):
        members = scored & (position == k)
        if members.any():
            thresholds[k] = proba[members, k].mean()
    with np.errstate(invalid="ignore"):
        confident = np.where(proba >= thresholds, proba, -np.inf)
    has_confident = np.isfinite(confident).any(axis=1)
    most_probable = np.where(scored, np.nan_to_num(proba, nan=0.0).argmax(axis=1), position)
    suggested = np.where(has_confident, confident.argmax(axis=1), most_probable)

    p_value = np.full(n, np.nan)
    flagged = np.zeros(n, dtype=bool)
    for k in np.unique(position[scored]):
        members = np.flatnonzero(scored & (position == k))
        p_value[members] = _share_at_least(suspicion[members])
        # Estimated share of wrong labels in the class: among its confident
        # rows, the share that is confidently of another class. That many
        # rows are flagged, the least probable for their given label first.
        counted = has_confident[members]
        if counted.any():
            share = (suggested[members][counted] != k).mean()
            n_wrong = int(np.rint(share * len(members)))
            flagged[members[np.argsort(given[members], kind="stable")[:n_wrong]]] = True
    flagged &= most_probable != position

    return {
        "given_label": y,
        "suggested_label": classes[suggested],
        "score": suspicion,
        "p_value": p_value,
        "flagged": flagged,
    }


def _share_at_least(values: np.ndarray) -> np.ndarray:
    """For every value, the share of values that are at least as large."""
    ordered = np.sort(values)
    return (len(values) - np.searchsorted(ordered, values, side="left")) / len(values)


# ----------------------------------------------------------------------
# Regression: out-of-sample residual
# ----------------------------------------------------------------------


def _regression(model: Any, X: Any, y: np.ndarray, ids: Any | None, scale: bool) -> dict[str, Any]:
    try:
        target = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "y is not numeric, but the model is a regressor (it has no classes_)."
        ) from None
    prediction = np.asarray(model.predict(X, ids=ids), dtype=float)
    if prediction.ndim != 1:
        raise ValueError(
            "suspicious_rows supports single-output targets only. Fit one wrapper per "
            "target column."
        )
    suspicion = np.abs(target - prediction)
    scored = np.isfinite(suspicion)
    if scale and scored.any():
        suspicion[scored] /= _difficulty(model, X, ids, suspicion, scored)
    p_value = np.full(len(target), np.nan)
    p_value[scored] = _share_at_least(suspicion[scored])
    return {
        "given_label": target,
        "suggested_label": prediction,
        "score": np.where(scored, suspicion, np.nan),
        "p_value": p_value,
    }


def _difficulty(
    model: Any, X: Any, ids: Any | None, abs_residual: np.ndarray, scored: np.ndarray
) -> np.ndarray:
    """Out-of-sample prediction of the absolute residual of the scored rows.

    A copy of the wrapper learns the absolute residual from the features, on
    its own folds, so the difficulty of a row never depends on the residual
    of that row. Values below the median, and values that are missing, count
    as the median.
    """
    rows = np.flatnonzero(scored)
    if scored.all():
        X_scored, ids_scored = X, ids
    else:
        X_scored = X.iloc[rows] if hasattr(X, "iloc") else np.asarray(X)[rows]
        ids_scored = None if ids is None else np.asarray(ids)[rows]
    learner = clone(model).fit(X_scored, abs_residual[rows], ids=ids_scored)
    with warnings.catch_warnings():
        # Fitting a model on its own training rows cannot route to the general model
        warnings.simplefilter("ignore", UserWarning)
        difficulty = np.asarray(learner.predict(X_scored, ids=ids_scored), dtype=float)
    usable = np.isfinite(difficulty) & (difficulty > 0)
    if not usable.any():
        return np.ones(len(rows))
    floor = np.median(difficulty[usable])
    return np.where(usable, np.maximum(difficulty, floor), floor)
