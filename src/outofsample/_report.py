"""One report for a fitted model: scores, gap to training, calibration, intervals, rows to check.

``model_report`` computes no statistic of its own. Every number comes from
``cv_results_``, the metric function behind it, scikit-learn's
``calibration_curve`` and ``brier_score_loss``, the model's ``coverage``,
``interval_width`` and ``set_size``, ``suspicious_rows`` or ``routing_report``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._diagnostics import _is_extra_column, routing_report
from ._estimators import _OOSBase
from ._facade import DelegatingWrapper
from ._metrics import compute_fold_metrics, resolve_scoring
from ._polars import to_numpy, to_pandas
from ._prediction import metric_scores
from ._repeated import OOSRepeated
from ._rows import predict_rows
from ._suspicious import suspicious_rows
from ._validation import validate_target

_MAX_SEGMENTS = 20
_PARTS = ("scores", "calibration", "intervals", "segments", "suspicious", "leaks")


@dataclass
class ModelReport:
    """Result of ``model_report``. A part that does not apply is None.

    Attributes:
        model: Short description of the model.
        n_rows: Number of rows passed in.
        routing: ``routing_report(model, X)``.
        scores: One line per metric. ``out_of_sample`` is
            ``cv_results_["overall"]``; ``fold_mean``, ``fold_std``,
            ``fold_min`` and ``fold_max`` summarise ``cv_results_["folds"]``;
            ``training`` is the same metric for the model for new rows on its
            own training rows; ``gap`` is ``training - out_of_sample``, where
            a positive value means that the training score looks better than
            the model is (``greater_is_better`` is None for a metric function
            of yours, whose direction is not known).
        calibration: Per class, the points of scikit-learn's
            ``calibration_curve`` on the out-of-sample probabilities and the
            Brier score of the class.
        intervals: Coverage and mean width (or set size) on the rows passed
            in, for models with intervals or prediction sets.
        segments: ``n`` and the metrics of ``scores`` per segment.
        suspicious: First lines of ``suspicious_rows``; ``n_flagged`` counts
            the flagged rows of the whole table (classifiers).
        leaks: The leak check result passed in.
        warnings: What the reader should know before trusting the numbers.
        not_applicable: Why a part is missing, by part name.
    """

    model: str
    n_rows: int
    routing: dict[str, Any]
    scores: pd.DataFrame | None = None
    calibration: pd.DataFrame | None = None
    intervals: dict[str, Any] | None = None
    segments: pd.DataFrame | None = None
    suspicious: pd.DataFrame | None = None
    n_flagged: int | None = None
    leaks: Any = None
    warnings: list[str] = field(default_factory=list)
    not_applicable: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Plain Python data: tables as lists of records."""

        def plain(value: Any) -> Any:
            if isinstance(value, pd.DataFrame):
                return value.reset_index().to_dict(orient="records")
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            if hasattr(value, "to_dict"):
                return value.to_dict()
            return value

        return {name: plain(value) for name, value in vars(self).items()}

    def __str__(self) -> str:
        lines = [f"Model report: {self.model}, {self.n_rows} rows"]
        if self.scores is not None and len(self.scores):
            name, first = self.scores.index[0], self.scores.iloc[0]
            line = f"Out-of-sample {name}: {first['out_of_sample']:.4g}"
            if pd.notna(first["fold_std"]):
                line += (
                    f" (folds from {first['fold_min']:.4g} to {first['fold_max']:.4g},"
                    f" standard deviation {first['fold_std']:.2g})"
                )
            if pd.notna(first["training"]):
                line += f". Training {first['training']:.4g}, gap {first['gap']:+.2g}"
            lines.append(line)
        if self.warnings:
            lines.append("Warnings:")
            lines += [f"  - {text}" for text in self.warnings]
        if self.scores is not None:
            lines += ["", "Scores (gap: positive means the training score looks better)"]
            lines.append(
                self.scores.drop(columns="greater_is_better").to_string(float_format="%.4g")
            )
        if self.calibration is not None:
            brier = self.calibration.groupby("class", sort=False)["brier"].first()
            lines += ["", "Calibration, Brier score by class (lower is better)"]
            lines.append(brier.to_string(float_format="%.4g"))
        if self.intervals is not None:
            shown = {k: v for k, v in self.intervals.items() if not isinstance(v, pd.DataFrame)}
            lines += ["", "Intervals: " + ", ".join(f"{k} {v:.4g}" for k, v in shown.items())]
        if self.segments is not None:
            lines += ["", "Segments", self.segments.to_string(float_format="%.4g")]
        if self.suspicious is not None:
            head = "Suspicious rows"
            if self.n_flagged is not None:
                head += f": {self.n_flagged} flagged as likely label errors. Most suspicious"
            lines += ["", head, self.suspicious.to_string(float_format="%.4g")]
        if self.leaks is not None:
            lines += ["", "Leak check", str(self.leaks)]
        if self.not_applicable:
            lines += ["", "Not in this report:"]
            lines += [f"  - {part}: {reason}" for part, reason in self.not_applicable.items()]
        return "\n".join(lines)


def model_report(
    model: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None = None,
    segments: Any | None = None,
    top: int = 10,
    leaks: Any | None = None,
) -> ModelReport:
    """The honest picture of a fitted model in one place.

    Parameters
    ----------
    model : fitted outofsample wrapper
        ``OOSClassifier``, ``OOSRegressor``, ``OOSPipeline`` or a calibrated,
        conformal or threshold wrapper. Other wrappers get the parts that
        apply to them.
    X, y : the training rows and their targets
        The model does not store them. The rows must be the rows the model
        was fitted on: the function raises if it knows none of them and warns
        if it does not know all of them.
    ids : array-like, optional
        Explicit ID array when ``X`` does not contain an ID column.
    segments : str or array-like, optional
        A column of ``X`` or one label per row, with at most 20 different
        values. Bin a numeric column yourself.
    top : int, default=10
        Number of suspicious rows to keep.
    leaks : object, optional
        The result of a leak check, to show with the report.

    Returns
    -------
    ModelReport
        ``str(report)`` is a readable text, ``report.to_dict()`` plain data,
        and every part is an attribute (see ``ModelReport``).

    Notes
    -----
    ``fold_std`` is the spread of the fold scores. It is not a confidence
    interval: the folds share training rows, so their scores are not
    independent. Rows without an out-of-sample score (first block of
    time-based folds) are left out of every part and counted in ``routing``.
    """
    if hasattr(model, "transform") and not hasattr(model, "predict"):
        raise TypeError(f"model_report does not support {type(model).__name__}: it has no score")
    # Polars input is converted once, here
    X, ids = to_pandas(X), to_numpy(ids)
    routing = routing_report(model, X, ids=ids)
    y_arr = validate_target(y)
    n_rows = routing["n_rows"]
    if len(y_arr) != n_rows:
        raise ValueError(f"X and y must have the same length, got {n_rows} and {len(y_arr)}")
    if routing["n_seen"] + routing.get("n_unscored", 0) == 0:
        raise ValueError(
            "The model knows none of these rows, so they are not its training rows. "
            "model_report describes the training rows: pass the X and y of fit, with the same "
            "IDs (see routing_report)."
        )
    report = ModelReport(model=_describe(model), n_rows=n_rows, routing=routing, leaks=leaks)
    if routing["n_general"]:
        text = (
            f"{routing['n_general']} of {n_rows} rows are not known to the model and are scored "
            "as new rows. If they are training rows with changed IDs, their scores are in-sample "
            "and the report is too optimistic."
        )
        report.warnings.append(text)
        warnings.warn(text, UserWarning, stacklevel=2)
    if routing.get("n_unscored"):
        report.warnings.append(
            f"{routing['n_unscored']} of {n_rows} rows have no out-of-sample score and are left "
            "out of every part."
        )

    if isinstance(segments, str) and _is_extra_column(model, X, segments):
        segments, X = X[segments].to_numpy(), X.drop(columns=[segments])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        base, base_X, base_ids = _base(model, X, ids)
        outputs = _outputs(base, base_X, base_ids) if base is not None else None
        _add_scores(report, model, base, base_X, base_ids, y_arr)
        _add_calibration(report, model, X, y_arr, ids)
        _add_intervals(report, model, X, y_arr, ids)
        if segments is not None:
            _add_segments(report, model, base, outputs, X, y_arr, ids, segments)
        _add_suspicious(report, model, X, y_arr, ids, top)
    for message in dict.fromkeys(str(w.message) for w in caught):
        report.warnings.append(message)
    if leaks is None:
        report.not_applicable["leaks"] = "no leak check result was passed (leaks=...)"
    return report


# ----------------------------------------------------------------------
# The model behind the scores
# ----------------------------------------------------------------------


def _describe(model: Any) -> str:
    inner = getattr(model, "estimator", None)
    name = type(model).__name__
    return f"{name}({type(inner).__name__})" if inner is not None else name


def _base(model: Any, X: Any, ids: Any | None) -> tuple[Any, Any, Any]:
    """The base wrapper whose scores are in ``cv_results_``, and its input."""
    if isinstance(model, OOSRepeated):  # its scores are those of the averaged predictions
        return model, X, ids
    if isinstance(model, DelegatingWrapper):  # OOSPipeline, OOSSearch
        frame, id_array = model._inner_input(X, ids)
        return _base(model.final_estimator_, frame, id_array)
    for name in ("oos_classifier_", "oos_regressor_"):
        if hasattr(model, name):
            return getattr(model, name), X, ids
    return (model, X, ids) if isinstance(model, _OOSBase) else (None, X, ids)


def _is_classifier(base: Any) -> bool:
    return hasattr(base, "classes_")


def _outputs(base: Any, X: Any, ids: Any | None) -> dict[str, Any]:
    """Routed predictions of the base model, and which rows have one."""
    prediction = np.asarray(base.predict(X, ids=ids))
    probability = None
    if _is_classifier(base) and hasattr(base, "predict_proba"):
        probability = base.predict_proba(X, ids=ids)
    elif _is_classifier(base) and len(base.classes_) == 2 and hasattr(base, "decision_function"):
        probability = base.decision_function(X, ids=ids)
    missing = pd.isna(prediction)
    scored = ~(missing.any(axis=1) if missing.ndim > 1 else missing)
    return {"prediction": prediction, "probability": probability, "scored": scored}


def _metrics(base: Any, y: np.ndarray, prediction: Any, probability: Any) -> dict[str, float]:
    """The metrics of ``cv_results_`` for some rows, from the same function."""
    is_clf = _is_classifier(base)
    scoring = resolve_scoring(base.scoring, is_clf)
    classes = base.classes_ if is_clf and y.ndim == 1 else None
    if is_clf and prediction.dtype != y.dtype:
        prediction = prediction.astype(y.dtype)
    return compute_fold_metrics(y, prediction, probability, is_clf, scoring, classes=classes)


# ----------------------------------------------------------------------
# Parts
# ----------------------------------------------------------------------


def _add_scores(
    report: ModelReport, model: Any, base: Any, X: Any, ids: Any | None, y: np.ndarray
) -> None:
    results = getattr(base if base is not None else model, "cv_results_", None)
    if not (isinstance(results, dict) and "overall" in results and "folds" in results):
        report.not_applicable["scores"] = (
            f"{type(model).__name__} has no cv_results_ with overall and fold scores"
        )
        return
    if not results["overall"]:
        report.not_applicable["scores"] = (
            "cv_results_ is empty: the model was saved by 1.1.0 or earlier, or fitted with "
            "metrics that this estimator cannot have"
        )
        return
    folds = pd.DataFrame(results["folds"])
    table = pd.DataFrame({"out_of_sample": pd.Series(results["overall"], dtype=float)})
    folds = folds.reindex(columns=table.index)
    table["fold_mean"] = folds.mean()
    table["fold_std"] = folds.std()
    table["fold_min"] = folds.min()
    table["fold_max"] = folds.max()
    table["training"] = np.nan
    table["gap"] = np.nan
    functions = resolve_scoring(base.scoring, _is_classifier(base)) if base is not None else {}
    table["greater_is_better"] = [
        True if isinstance(functions.get(name, name), str) else None for name in table.index
    ]
    table.index.name = "metric"
    report.scores = table

    general = getattr(base, "general_model_", None)
    if isinstance(base, OOSRepeated):
        first = base.final_estimator_
        while isinstance(first, DelegatingWrapper):
            first = first.final_estimator_
        # A calibrated or conformal wrapper changes the output of its general model
        general = first.general_model_ if isinstance(first, _OOSBase) else None
    if general is None:
        report.not_applicable["training scores"] = (
            "the model has no single model for new rows whose scores can be compared "
            "(new_rows='average', or OOSRepeated around a calibrated or conformal wrapper)"
        )
        return
    features = predict_rows(base, X, ids, check=False).features
    probability = metric_scores(general, features, base.classes_) if _is_classifier(base) else None
    training = _metrics(base, y, np.asarray(general.predict(features)), probability)
    table["training"] = pd.Series(training, dtype=float).reindex(table.index)
    table["gap"] = table["training"] - table["out_of_sample"]


def _add_calibration(report: ModelReport, model: Any, X: Any, y: np.ndarray, ids: Any) -> None:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    classes = getattr(model, "classes_", None)
    if classes is None:
        report.not_applicable["calibration"] = "the model is not a classifier"
        return
    if not hasattr(model, "predict_proba") or y.ndim != 1:
        report.not_applicable["calibration"] = "the model gives no class probabilities"
        return
    probability = np.asarray(model.predict_proba(X, ids=ids), dtype=float)
    scored = np.isfinite(probability).all(axis=1)
    parts = []
    for column, label in enumerate(classes):
        if len(classes) == 2 and column == 0:
            continue  # the curve of the other class is its mirror image
        truth = y[scored] == label
        chance = probability[scored, column]
        observed, predicted = calibration_curve(truth, chance, n_bins=10, strategy="quantile")
        parts.append(
            pd.DataFrame(
                {
                    "class": label,
                    "mean_predicted": predicted,
                    "observed": observed,
                    "brier": brier_score_loss(truth, chance),
                }
            )
        )
    report.calibration = pd.concat(parts, ignore_index=True)


def _interval_numbers(model: Any, X: Any, y: np.ndarray, ids: Any) -> dict[str, Any] | None:
    if hasattr(model, "predict_interval"):
        return {
            "coverage": float(model.coverage(X, y, ids=ids)),
            "mean_width": float(np.nanmean(model.interval_width(X, ids=ids))),
        }
    if hasattr(model, "predict_set") and hasattr(model, "coverage"):
        return {
            "coverage": float(model.coverage(X, y, ids=ids)),
            "mean_set_size": float(np.nanmean(model.set_size(X, ids=ids))),
        }
    return None


def _add_intervals(report: ModelReport, model: Any, X: Any, y: np.ndarray, ids: Any) -> None:
    numbers = _interval_numbers(model, X, y, ids)
    if numbers is None:
        report.not_applicable["intervals"] = (
            "the model has no intervals or prediction sets with a coverage method"
        )
        return
    owner = model
    while isinstance(owner, DelegatingWrapper):  # the wrapper inside knows its alpha
        owner = owner.final_estimator_
    report.intervals = {"target_coverage": 1 - float(owner.alpha), **numbers}


def _take(values: Any, rows: np.ndarray) -> Any:
    if values is None:
        return None
    return values.iloc[rows] if hasattr(values, "iloc") else np.asarray(values)[rows]


def _add_segments(
    report: ModelReport,
    model: Any,
    base: Any,
    outputs: dict[str, Any] | None,
    X: Any,
    y: np.ndarray,
    ids: Any,
    segments: Any,
) -> None:
    if isinstance(segments, str):
        if not isinstance(X, pd.DataFrame) or segments not in X.columns:
            raise ValueError(f"segments column {segments!r} not found in X")
        labels = X[segments].to_numpy()
    else:
        labels = np.asarray(segments)
        if labels.shape != (len(y),):
            raise ValueError(f"segments must have one label per row, got shape {labels.shape}")
    labels = pd.Series(labels).astype(object).where(pd.notna(labels), "missing")
    if labels.nunique() > _MAX_SEGMENTS:
        raise ValueError(
            f"segments has {labels.nunique()} different values, at most {_MAX_SEGMENTS} are "
            "supported. Bin the values first, for example with pandas.qcut."
        )
    if base is None or outputs is None:
        report.not_applicable["segments"] = (
            f"{type(model).__name__} has no single scored model to split by segment"
        )
        return
    scored = outputs["scored"]
    records = []
    for label, rows in labels.groupby(labels, sort=True).groups.items():
        rows = np.asarray(rows)
        use = rows[scored[rows]]
        record: dict[str, Any] = {"segment": label, "n": len(rows)}
        if len(use):
            probability = outputs["probability"]
            record.update(
                _metrics(
                    base,
                    y[use],
                    outputs["prediction"][use],
                    None if probability is None else probability[use],
                )
            )
            numbers = _interval_numbers(model, _take(X, use), y[use], _take(ids, use))
            record.update(numbers or {})
        records.append(record)
    table = pd.DataFrame(records).set_index("segment")
    undefined = [
        f"{column} in segment {label!r}"
        for column in table.columns
        for label in table.index[table[column].isna()]
    ]
    if undefined:
        report.warnings.append(
            "Not defined (too few rows or one class only): " + ", ".join(undefined)
        )
    report.segments = table


def _add_suspicious(
    report: ModelReport, model: Any, X: Any, y: np.ndarray, ids: Any, top: int
) -> None:
    try:
        # scale=False: the report fits no model
        table = suspicious_rows(model, X, y, ids=ids, scale=False)
    except (TypeError, ValueError) as exc:
        report.not_applicable["suspicious"] = str(exc)
        return
    if "flagged" in table:
        report.n_flagged = int(table["flagged"].sum())
    report.suspicious = table.head(top)
