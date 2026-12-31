"""Metrics computation using sklearn's scoring API.

Resolves the ``scoring`` parameter (string, list, dict, or None) into
metric functions and computes them from raw predictions. This avoids
needing an estimator+X pair that sklearn's scorer objects require.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# All known metric names and how to compute them from (y_true, y_pred, y_prob).
# Each callable takes (y_true, y_pred_or_prob, classes, averaging_kwargs).
_PRED_METRICS: dict[str, Any] = {
    "accuracy": lambda yt, yp, _c, _a: accuracy_score(yt, yp),
    "balanced_accuracy": lambda yt, yp, _c, _a: balanced_accuracy_score(yt, yp),
    "f1": lambda yt, yp, _c, akw: f1_score(yt, yp, **akw, zero_division=0),
    "f1_weighted": lambda yt, yp, _c, _a: f1_score(yt, yp, average="weighted", zero_division=0),
    "f1_macro": lambda yt, yp, _c, _a: f1_score(yt, yp, average="macro", zero_division=0),
    "precision": lambda yt, yp, _c, akw: precision_score(yt, yp, **akw, zero_division=0),
    "precision_weighted": lambda yt, yp, _c, _a: precision_score(
        yt, yp, average="weighted", zero_division=0
    ),
    "recall": lambda yt, yp, _c, akw: recall_score(yt, yp, **akw, zero_division=0),
    "recall_weighted": lambda yt, yp, _c, _a: recall_score(
        yt, yp, average="weighted", zero_division=0
    ),
    "r2": lambda yt, yp, _c, _a: r2_score(yt, yp),
    "neg_mean_squared_error": lambda yt, yp, _c, _a: -mean_squared_error(yt, yp),
    "neg_mean_absolute_error": lambda yt, yp, _c, _a: -mean_absolute_error(yt, yp),
    "neg_root_mean_squared_error": lambda yt, yp, _c, _a: -(mean_squared_error(yt, yp) ** 0.5),
}


def _roc_auc(yt: np.ndarray, yprob: np.ndarray, classes: Any, multi_class: str) -> float:
    if classes is not None and len(classes) == 2:
        # Probability columns follow the sorted class order: column 1 is
        # the greater label, which roc_auc_score treats as positive
        return roc_auc_score(yt, yprob[:, 1])
    return roc_auc_score(yt, yprob, multi_class=multi_class, labels=classes)


def _average_precision(yt: np.ndarray, yprob: np.ndarray, classes: Any) -> float:
    if len(classes) == 2:
        return average_precision_score(yt == classes[1], yprob[:, 1])
    present = [j for j, c in enumerate(classes) if np.any(yt == c)]
    return float(np.mean([average_precision_score(yt == classes[j], yprob[:, j]) for j in present]))


def _brier(yt: np.ndarray, yprob: np.ndarray, classes: Any) -> float:
    if len(classes) == 2:
        return float(np.mean((yprob[:, 1] - (yt == classes[1])) ** 2))
    return float(np.mean(((yprob - (yt[:, None] == np.asarray(classes))) ** 2).sum(axis=1)))


_PROB_METRICS: dict[str, Any] = {
    "average_precision": lambda yt, yprob, c, _a: _average_precision(yt, yprob, c),
    "neg_brier_score": lambda yt, yprob, c, _a: -_brier(yt, yprob, c),
    "log_loss": lambda yt, yprob, c, _a: log_loss(yt, yprob, labels=c),
    "neg_log_loss": lambda yt, yprob, c, _a: -log_loss(yt, yprob, labels=c),
    "roc_auc": lambda yt, yprob, c, _a: _roc_auc(yt, yprob, c, "ovr"),
    "roc_auc_ovr": lambda yt, yprob, c, _a: _roc_auc(yt, yprob, c, "ovr"),
    "roc_auc_ovo": lambda yt, yprob, c, _a: _roc_auc(yt, yprob, c, "ovo"),
}


_PRF_COLUMN = {"precision": 0, "recall": 1, "f1": 2}
#: Metrics that need the order of the scores only. ``decision_function`` is enough for
#: them with two classes
_RANK_METRICS = {"roc_auc", "roc_auc_ovr", "roc_auc_ovo", "average_precision"}
#: Suffixes of default metrics that apply to some targets only
_BINARY, _MULTICLASS = " (binary)", " (multiclass)"


def resolve_scoring(
    scoring: str | list[str] | dict[str, Any] | None,
    is_classifier: bool,
    *,
    strict: bool = False,
) -> dict[str, str | Any]:
    """Resolve the ``scoring`` parameter into ``{display_name: metric_key}`` pairs.

    Args:
        scoring: A metric name, a list of names, or a dict mapping display
            names to names or to metric functions ``f(y_true, y_pred) ->
            float``. ``None`` uses sensible defaults. Unlike
            ``cross_validate``, sklearn scorer objects are not accepted:
            metrics are computed from stored OOS predictions, without an
            estimator/X pair.
        is_classifier: Whether default metrics should be for classification.
        strict: Raise ``ValueError`` on unknown metric names instead of
            warning and skipping them.

    Returns:
        Dict mapping display names to metric keys (strings) or callables.
    """
    if scoring is None:
        return _default_metrics(is_classifier)

    if isinstance(scoring, str):
        resolved: dict[str, str | Any] = {scoring: scoring}
    elif isinstance(scoring, (list, tuple)):
        resolved = {name: name for name in scoring}
    elif isinstance(scoring, dict):
        resolved = dict(scoring)
    else:
        raise ValueError(
            f"scoring must be a string, list, dict, or None, got {type(scoring).__name__}"
        )

    for display_name, metric in resolved.items():
        if not isinstance(metric, str) and (hasattr(metric, "_score_func") or not callable(metric)):
            raise TypeError(
                f"scoring[{display_name!r}] must be a metric name or a metric function "
                "f(y_true, y_pred) -> float, got "
                f"{type(metric).__name__}. sklearn scorer objects (make_scorer / "
                "get_scorer) are not supported; pass the underlying metric function, "
                "e.g. sklearn.metrics.f1_score, or a lambda for extra arguments."
            )

    unknown = [
        m
        for m in resolved.values()
        if isinstance(m, str) and m not in _PRED_METRICS and m not in _PROB_METRICS
    ]
    if unknown:
        supported = sorted([*_PRED_METRICS, *_PROB_METRICS])
        if strict:
            raise ValueError(
                f"Unknown metric name(s) {unknown}. Supported: {supported}. "
                "Pass strict=False to skip unknown metrics with a warning."
            )
        warnings.warn(
            f"Unknown metric name(s) {unknown} will be skipped. Supported: {supported}",
            UserWarning,
            stacklevel=3,
        )
    return resolved


def check_computable(
    scoring: Any, resolved: dict[str, Any], model: Any, classes: Any, *, strict: bool
) -> None:
    """Refuse (``strict``) or name requested metrics that this classifier cannot have.

    Args:
        scoring: The ``scoring`` parameter; None asks for nothing in particular.
        resolved: Result of ``resolve_scoring``.
        model: Classifier, whose methods decide which metrics are possible.
        classes: Class labels.
        strict: Raise instead of warn.
    """
    if scoring is None or isinstance(classes, list):
        return
    binary = len(classes) <= 2
    problems = []
    for name in resolved.values():
        if name in _PRF_COLUMN and not binary:
            problems.append(
                f"{name!r} needs two classes, use '{name}_weighted'"
                + (" or 'f1_macro'" if name == "f1" else "")
            )
        elif isinstance(name, str) and name in _PROB_METRICS:
            if hasattr(model, "predict_proba"):
                continue
            if not (name in _RANK_METRICS and binary and hasattr(model, "decision_function")):
                problems.append(f"{name!r} needs predict_proba, which the estimator does not have")
    if not problems:
        return
    message = "scoring cannot be computed: " + "; ".join(dict.fromkeys(problems)) + "."
    if strict:
        raise ValueError(message + " Pass strict=False to skip it with a warning.")
    warnings.warn(message + " It is skipped.", UserWarning, stacklevel=3)


def _default_metrics(is_classifier: bool) -> dict[str, str]:
    """Return default metric name mappings for classification or regression."""
    if is_classifier:
        return {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            # A name means the same as in scikit-learn: "f1" is that of the positive class
            **{name: name + _BINARY for name in _PRF_COLUMN},
            **{f"{name}_weighted": f"{name}_weighted" + _MULTICLASS for name in _PRF_COLUMN},
            "roc_auc": "roc_auc" + _BINARY,
            "neg_log_loss": "neg_log_loss",
        }
    return {
        "r2": "r2",
        "neg_mean_squared_error": "neg_mean_squared_error",
        "neg_mean_absolute_error": "neg_mean_absolute_error",
    }


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Any,
    is_classifier: bool,
    scoring: str | list[str] | dict[str, Any] | None,
    classes: Any = None,
) -> dict[str, float]:
    """Compute metrics for a single fold.

    Args:
        y_true: Ground truth labels/values.
        y_pred: Predictions.
        y_prob: Probability estimates, decision values of the positive class
            (one-dimensional, for metrics that need the order only), or None.
        is_classifier: Whether the task is classification.
        scoring: Either a pre-resolved dict from ``resolve_scoring()``, or
            a raw scoring parameter (str, list, dict, None) that will be
            resolved internally.
        classes: Full sorted class labels of the fitted classifier. A fold's
            ``y_true`` can miss rare classes; without the full label set,
            binary-vs-multiclass handling, ``log_loss`` and ``roc_auc``
            would be decided from the fold alone. Falls back to the labels
            in ``y_true`` when None. A list with one array per output for
            multi-output targets.

    Returns:
        Dict of ``{display_name: metric_value}``.
    """
    is_multioutput = np.asarray(y_true).ndim > 1

    metric_map = scoring if isinstance(scoring, dict) else resolve_scoring(scoring, is_classifier)

    if is_multioutput:
        return _multioutput_metrics(y_true, y_pred, y_prob, is_classifier, metric_map, classes)
    label_set = np.asarray(classes) if classes is not None else np.unique(y_true)
    avg_kw: dict[str, Any]
    several = len(label_set) > 2
    if several:
        avg_kw = {"average": "weighted"}
    else:
        # Positive class is the greater label, matching predict_proba[:, 1]
        avg_kw = {"average": "binary", "pos_label": label_set[-1]}
    results: dict[str, float] = {}
    prf_cache: dict[str, Any] = {}

    for display_name, metric_key in metric_map.items():
        try:
            if isinstance(metric_key, str):
                if metric_key.endswith(_MULTICLASS if not several else _BINARY):
                    continue
                default = metric_key.endswith(_BINARY)
                metric_key = metric_key.removesuffix(_BINARY).removesuffix(_MULTICLASS)
                if several and metric_key in _PRF_COLUMN:
                    continue  # there is no positive class
                if default and metric_key == "roc_auc" and len(np.unique(y_true)) < 2:
                    continue
                val = _prf_metric(metric_key, y_true, y_pred, avg_kw, prf_cache)
                if val is None:
                    val = _compute_metric(metric_key, y_true, y_pred, y_prob, label_set, avg_kw)
            else:
                val = metric_key(y_true, y_pred)
            if val is not None:
                results[display_name] = float(val)
        except Exception as e:
            warnings.warn(
                f"Metric '{display_name}' failed: {e}",
                RuntimeWarning,
                stacklevel=2,
            )

    return results


def _prf_metric(name: str, y_true: Any, y_pred: Any, avg_kw: dict[str, Any], cache: dict) -> Any:
    """Precision, recall and F1 of one averaging mode from a single confusion pass."""
    base, _, avg = name.partition("_")
    if base not in _PRF_COLUMN or avg not in ("", "weighted", "macro"):
        return None
    if avg not in cache:
        kw = avg_kw if avg == "" else {"average": avg}
        cache[avg] = precision_recall_fscore_support(y_true, y_pred, **kw, zero_division=0)
    return cache[avg][_PRF_COLUMN[base]]


def _multioutput_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: list[np.ndarray] | None,
    is_classifier: bool,
    metric_map: dict[str, Any],
    classes: list[np.ndarray] | None,
) -> dict[str, float]:
    """Named metrics averaged over the outputs; metric functions get all outputs."""
    names = {k: v for k, v in metric_map.items() if isinstance(v, str)}
    per_output = [
        compute_fold_metrics(
            y_true[:, j],
            np.asarray(y_pred)[:, j],
            y_prob[j] if y_prob is not None else None,
            is_classifier,
            names,
            classes=classes[j] if classes is not None else None,
        )
        for j in range(y_true.shape[1])
    ]
    results: dict[str, float] = {}
    for name, metric in metric_map.items():
        if not isinstance(metric, str):
            results[name] = float(metric(y_true, y_pred))
        elif all(name in output for output in per_output):
            results[name] = float(np.mean([output[name] for output in per_output]))
    return results


def _compute_metric(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    classes: np.ndarray | None,
    avg_kw: dict[str, Any],
) -> float | None:
    """Compute a single metric by its canonical name."""
    if name in _PRED_METRICS:
        return _PRED_METRICS[name](y_true, y_pred, classes, avg_kw)

    if y_prob is not None and y_prob.ndim == 1:
        if name not in _RANK_METRICS:
            return None
        y_prob = np.column_stack([-y_prob, y_prob])
    if y_prob is not None and name in _PROB_METRICS:
        return _PROB_METRICS[name](y_true, y_prob, classes, avg_kw)

    return None
