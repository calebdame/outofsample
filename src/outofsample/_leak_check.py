"""``leak_check``: look for target leakage in a model evaluation, in one call.

The checks fall into two kinds.

*Facts* are read from the data or from a fitted wrapper: exact copies of a
row in different folds, IDs that no fold model holds out, a column that
equals the per-category mean of the target. They are marked ``proven``.

*Measured effects* compare cross-validated scores. To decide whether a
structure in the data (repeated IDs, groups, near-copies, time) inflates the
score, the estimator is cross-validated with folds that keep the structure
together and with folds built from the same structure after its labels were
shuffled over the rows. Without leakage the two are exchangeable, so the
shuffled runs give the reference distribution of the score. A finding
states the estimated inflation and the error rate of the claim; it is
called *suspicious*, because a score difference does not prove how the
model will be used.

Severities use two named quantities, both arguments of ``leak_check``:
``alpha``, the error rate of every statistical claim, and ``tolerance``,
the smallest score inflation worth acting on.
"""

from __future__ import annotations

import contextlib
import inspect
import re
import warnings
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as skm
from sklearn.base import clone, is_classifier
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ._diagnostics import _router
from ._parallel import run_tasks
from ._polars import from_pandas, is_polars, to_numpy, to_pandas
from ._routing import as_id_array
from ._rows import check_ids, predict_rows, route_rows
from ._validation import to_dataframe, validate_target

__all__ = ["LeakFinding", "LeakReport", "leak_check"]

SEVERITIES = ("high", "medium", "low")

#: Names of the checks, in the order they run.
CHECKS = (
    "routing",
    "pipeline",
    "target_encoding",
    "target_proxy",
    "id_columns",
    "ids",
    "groups",
    "duplicates",
    "near_duplicates",
    "time",
    "score_gap",
)

#: Skill of a single feature: 0 = chance, 1 = perfect (Gini for two classes,
#: accuracy above the majority class for more, R2 for regression). From
#: ``NEAR_PERFECT_SKILL`` on a feature "predicts the target almost perfectly",
#: from ``STRONG_SKILL`` on "strongly". On 41 public datasets the strongest
#: honest feature has a skill of 0.97 and none above 0.90 beats the other
#: columns (docs/leak-check.md).
NEAR_PERFECT_SKILL = 0.98
STRONG_SKILL = 0.90
#: Exact copies are tested when the distinct rows are at least this share of
#: all rows: below it, repeats are how the data looks (few distinct values).
MOSTLY_UNIQUE = 0.25
#: An ID-like column "carries signal" from this skill on (an AUC of 0.575 for two
#: classes), when the signal is also clear at error rate ``alpha``.
ID_SIGNAL_SKILL = 0.15
#: A column is ID-like when at least this share of its values is distinct.
ID_LIKE_DISTINCT = 0.95
#: Integer columns count as counters when they fill this share of their range.
ID_LIKE_DENSITY = 0.5
#: The second look of an effect test uses this many times the scores of the first.
SECOND_LOOK = 3
#: Units up to this share of a fold use the reference runs of single rows.
SMALL_UNIT_SHARE = 0.05
#: Neighbours used by the near-duplicate test: the nearest one is compared
#: with number ``NEAR_M``, the local dimension comes from ``NEAR_M..NEAR_K``.
NEAR_M = 5
NEAR_K = 20
#: Rows used by the near-duplicate search (a random sample above it).
NEAR_MAX_ROWS = 20000
#: Categorical columns up to this number of levels count in row distances.
NEAR_MAX_LEVELS = 20
#: Most single features that get a cross-validated look.
PROXY_MAX_FEATURES = 60
_N_BOOT = 200
_KEY_NAME = re.compile(
    r"(^|[_\W])(id|key|code|no|nbr|num|number|patient|customer|client|user|subject|account|"
    r"member|person|household|session|device|group)($|[_\W])",
    re.I,
)
_ID_NAME = re.compile(r"(^|[_\W])(id|idx|index|key|uuid|guid|row|rownum|number|no)$", re.I)


# ----------------------------------------------------------------------
# Result objects
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LeakFinding:
    """One thing ``leak_check`` found.

    Attributes:
        check: Name of the check (one of ``CHECKS``).
        severity: ``"high"``, ``"medium"`` or ``"low"``.
        proven: True for facts; False for findings that are only suspicious.
        summary: One sentence that says what was found.
        advice: What to do about it.
        effect: Estimated inflation of the score, in score units, or None.
        effect_low: Lower confidence bound of ``effect`` at ``1 - alpha``.
        p_value: Error rate of the claim that the score is inflated at all
            (or of the claim named in ``evidence["test"]``), or None.
        evidence: The numbers behind the finding.
    """

    check: str
    severity: str
    proven: bool
    summary: str
    advice: str
    effect: float | None = None
    effect_low: float | None = None
    p_value: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The finding as a plain dict."""
        return asdict(self)


@dataclass
class LeakReport:
    """Result of ``leak_check``. ``print(report)`` gives the short text form.

    Attributes:
        findings: The findings, most severe first.
        scores: ``metric`` and the scores that were computed: ``evaluated``
            (the folds under test), ``honest`` (folds that keep together
            what the findings are about), ``claimed`` (if given),
            ``time_blocks`` and ``time_folds`` (after a time finding: folds
            of whole time blocks, and ``TimeFolds``), ``n_unscored`` (rows
            of a wrapper without an out-of-sample score).
        passed: Checks that ran and found nothing.
        skipped: Checks that did not run, with the reason.
        details: Numbers of checks that found nothing to report, by check
            (for example how many near-copies the screen flagged).
        alpha: Error rate used for every statistical claim.
        tolerance: Smallest score inflation counted as material.
        n_rows: Number of rows checked.
    """

    findings: list[LeakFinding]
    scores: dict[str, Any]
    passed: list[str]
    skipped: dict[str, str]
    alpha: float
    tolerance: float
    n_rows: int
    details: dict[str, dict[str, Any]] = field(default_factory=dict)
    polars: bool = field(default=False, repr=False)

    @property
    def max_severity(self) -> str | None:
        """Highest severity among the findings, None without findings."""
        return self.findings[0].severity if self.findings else None

    def by_severity(self, severity: str) -> list[LeakFinding]:
        """Findings of one severity."""
        return [f for f in self.findings if f.severity == severity]

    def to_dict(self) -> dict[str, Any]:
        """The report as plain dicts and lists."""
        return {
            "findings": [f.to_dict() for f in self.findings],
            "scores": dict(self.scores),
            "passed": list(self.passed),
            "skipped": dict(self.skipped),
            "alpha": self.alpha,
            "tolerance": self.tolerance,
            "n_rows": self.n_rows,
            "details": dict(self.details),
        }

    def to_frame(self) -> Any:
        """One row per finding (without the evidence dict); Polars for Polars input."""
        columns = ["check", "severity", "proven", "effect", "effect_low", "p_value", "summary"]
        rows = [[getattr(f, c) for c in columns] for f in self.findings]
        frame = pd.DataFrame(rows, columns=columns)
        if self.polars:
            return from_pandas(frame)
        return frame

    def __str__(self) -> str:
        counts = [f"{len(self.by_severity(s))} {s}" for s in SEVERITIES if self.by_severity(s)]
        head = f"Leak check, {self.n_rows} rows: "
        head += ", ".join(counts) if counts else "nothing found"
        lines = [head]
        metric = self.scores.get("metric")
        for key, label in (
            ("claimed", "claimed"),
            ("evaluated", "evaluated"),
            ("honest", "honest"),
            ("time_folds", "in time"),
        ):
            if self.scores.get(key) is not None:
                note = self.scores.get(f"{key}_folds")
                lines.append(
                    f"  {label:<9} {metric} {self.scores[key]:.3f}"
                    + (f"  ({note})" if note else "")
                )
        if self.scores.get("n_unscored"):
            lines.append(f"  {self.scores['n_unscored']} rows have no out-of-sample score")
        for f in self.findings:
            lines.append(f"{f.severity.upper():<6} {f.check}: {f.summary}")
            lines.append(f"       Do: {f.advice}")
        if self.passed:
            lines.append("Passed: " + ", ".join(self.passed))
        if self.skipped:
            lines.append("Not run: " + ", ".join(self.skipped))
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Metric:
    name: str
    kind: str  # "proba", "label" or "value"
    fn: Callable[[np.ndarray, np.ndarray], float]


def _auc(y: np.ndarray, proba: np.ndarray) -> float:
    if proba.shape[1] == 2:
        return float(skm.roc_auc_score(y, proba[:, 1]))
    return float(skm.roc_auc_score(y, proba, multi_class="ovr", labels=np.arange(proba.shape[1])))


def _log_loss(y: np.ndarray, proba: np.ndarray) -> float:
    return -float(skm.log_loss(y, proba, labels=np.arange(proba.shape[1])))


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    average = "binary" if len(np.unique(y)) <= 2 else "macro"
    return float(skm.f1_score(y, pred, average=average, zero_division=0))


_CLASSIFIER_METRICS: dict[str, _Metric] = {
    "accuracy": _Metric("accuracy", "label", lambda y, p: float(skm.accuracy_score(y, p))),
    "balanced_accuracy": _Metric(
        "balanced_accuracy", "label", lambda y, p: float(skm.balanced_accuracy_score(y, p))
    ),
    "f1": _Metric("f1", "label", _f1),
    "roc_auc": _Metric("roc_auc", "proba", _auc),
    "average_precision": _Metric(
        "average_precision", "proba", lambda y, p: float(skm.average_precision_score(y, p[:, 1]))
    ),
    "neg_log_loss": _Metric("neg_log_loss", "proba", _log_loss),
}
_REGRESSOR_METRICS: dict[str, _Metric] = {
    "r2": _Metric("r2", "value", lambda y, p: float(skm.r2_score(y, p))),
    "neg_mean_absolute_error": _Metric(
        "neg_mean_absolute_error", "value", lambda y, p: -float(skm.mean_absolute_error(y, p))
    ),
    "neg_mean_squared_error": _Metric(
        "neg_mean_squared_error", "value", lambda y, p: -float(skm.mean_squared_error(y, p))
    ),
    "neg_root_mean_squared_error": _Metric(
        "neg_root_mean_squared_error",
        "value",
        lambda y, p: -float(np.sqrt(skm.mean_squared_error(y, p))),
    ),
}


def _has_scores(estimator: Any) -> bool:
    return hasattr(estimator, "predict_proba") or hasattr(estimator, "decision_function")


def _resolve_metric(
    scoring: Any, estimator: Any, classes: np.ndarray | None, strict_names: bool = True
) -> _Metric:
    table = _REGRESSOR_METRICS if classes is None else _CLASSIFIER_METRICS
    if scoring is None:
        if classes is None:
            return table["r2"]
        return table["roc_auc" if len(classes) == 2 and _has_scores(estimator) else "accuracy"]
    if callable(scoring):
        name = getattr(scoring, "__name__", "score")
        if classes is None:
            return _Metric(name, "value", lambda y, p: float(scoring(y, p)))
        labels = classes
        return _Metric(name, "label", lambda y, p: float(scoring(labels[y], labels[p])))
    if isinstance(scoring, str) and scoring in table:
        metric = table[scoring]
        if metric.kind == "proba" and not _has_scores(estimator):
            raise ValueError(f"scoring={scoring!r} needs predict_proba or decision_function")
        if scoring == "average_precision" and classes is not None and len(classes) != 2:
            raise ValueError("scoring='average_precision' needs two classes")
        return metric
    raise ValueError(
        f"scoring must be None, a function f(y_true, y_pred) (higher is better) or one of "
        f"{sorted(table)}, got {scoring!r}"
    )


def _aligned_proba(raw: np.ndarray, model_classes: Any, classes: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if raw.ndim == 1:  # decision_function of a two-class model
        raw = np.column_stack([-raw, raw])
    if model_classes is None or len(model_classes) == len(classes):
        return raw
    out = np.zeros((len(raw), len(classes)))
    out[:, np.searchsorted(classes, np.asarray(model_classes))] = raw
    return out


def _model_output(
    model: Any, X: Any, kind: str, classes: np.ndarray | None, **kwargs: Any
) -> np.ndarray:
    """Predictions of ``model`` in the form the metric needs."""
    if classes is None:
        return np.asarray(model.predict(X, **kwargs), dtype=float).reshape(len(X), -1)[:, 0]
    if kind == "proba":
        method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
        raw = getattr(model, method)(X, **kwargs)
        return _aligned_proba(raw, getattr(model, "classes_", None), classes)
    return np.searchsorted(classes, np.asarray(model.predict(X, **kwargs)))


def _skill(y: np.ndarray, pred: np.ndarray, classes: np.ndarray | None) -> float:
    """Share of the target explained: 0 = chance, 1 = perfect."""
    if classes is None:
        return float(skm.r2_score(y, pred))
    if pred.ndim == 2 and pred.shape[1] == 2:
        if len(np.unique(y)) < 2:
            return 0.0
        return 2.0 * float(skm.roc_auc_score(y, pred[:, 1])) - 1.0
    labels = pred.argmax(axis=1) if pred.ndim == 2 else pred
    majority = np.bincount(y).max() / len(y)
    if majority >= 1.0:
        return 0.0
    return float((np.mean(labels == y) - majority) / (1.0 - majority))


# ----------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------


def _codes(values: Any) -> np.ndarray:
    """Integer code per row; missing values get a code of their own each."""
    codes, _ = pd.factorize(np.asarray(values, dtype=object), use_na_sentinel=True)
    codes = codes.astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def _merge_units(*unit_arrays: np.ndarray) -> np.ndarray:
    """Units that keep together all rows sharing a unit in any of the arrays."""
    n = len(unit_arrays[0])
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for units in unit_arrays:
        order = np.argsort(units, kind="stable")
        same = np.flatnonzero(units[order][1:] == units[order][:-1])
        for a, b in zip(order[same], order[same + 1], strict=True):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def _unit_folds(units: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Fold per row: whole units, random, as equal in size as the units allow."""
    _, inverse, sizes = np.unique(units, return_inverse=True, return_counts=True)
    fold_of_unit = np.empty(len(sizes), dtype=np.int64)
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    order = rng.permutation(len(sizes))
    order = order[np.argsort(-sizes[order], kind="stable")]
    multi = order[sizes[order] > 1]
    for unit in multi:
        fold = int(np.argmin(fold_sizes))
        fold_of_unit[unit] = fold
        fold_sizes[fold] += sizes[unit]
    single = order[sizes[order] == 1]
    if len(single):
        # Fill the folds up to equal size, then deal the rest out in turn
        target = int(np.ceil((fold_sizes.sum() + len(single)) / n_folds))
        room = np.maximum(target - fold_sizes, 0)
        filled = np.repeat(np.arange(n_folds), room)[: len(single)]
        rest = np.arange(len(single) - len(filled)) % n_folds
        fold_of_unit[single] = np.concatenate([filled, rest])
    return fold_of_unit[inverse]


def _n_split(units: np.ndarray, *fold_sets: np.ndarray) -> tuple[int, int]:
    """Number of units with rows in several folds, and number of rows in them.

    Several fold sets are the splits of ``OOSRepeated``. A unit counts when one
    of them splits it.
    """
    split: set[int] = set()
    for folds in fold_sets:
        routed = folds >= 0
        n_folds = pd.Series(folds[routed]).groupby(units[routed]).nunique()
        split.update(n_folds.index[n_folds.to_numpy() > 1].tolist())
    in_split = np.isin(units, np.array(sorted(split), dtype=units.dtype))
    return len(split), int(np.count_nonzero(in_split & (fold_sets[0] >= 0)))


def _time_blocks(times: np.ndarray, n_blocks: int) -> np.ndarray:
    """Consecutive blocks of about equal size; equal times share a block."""
    rank = pd.Series(times).rank(method="average").to_numpy()
    return np.minimum((rank - 0.5) * n_blocks / len(rank), n_blocks - 1).astype(np.int64)


def _folds_follow_time(times: np.ndarray, folds: np.ndarray) -> bool:
    """True when every fold is one stretch of time (or the rows are unrouted)."""
    order = np.argsort(pd.Series(times).rank(method="average").to_numpy(), kind="stable")
    seq = folds[order]
    seq = seq[seq >= 0]
    n_runs = 1 + int(np.count_nonzero(seq[1:] != seq[:-1])) if len(seq) else 0
    return n_runs <= len(np.unique(seq))


# ----------------------------------------------------------------------
# Cross-validation of the estimator and the permutation reference
# ----------------------------------------------------------------------


@dataclass
class _Effect:
    """Outcome of a structure test."""

    score: float
    reference: list[float]
    inflation: float
    low: float
    p_any: float
    p_material: float

    def severity(self, alpha: float, tolerance: float) -> str:
        if self.p_material <= alpha:
            return "high"
        if self.p_any <= alpha and self.inflation >= tolerance:
            return "medium"
        return "low"


FoldTransform = Callable[[pd.DataFrame, np.ndarray, np.ndarray], pd.DataFrame]


class _Engine:
    """Cross-validates the estimator on given folds and caches reference runs."""

    def __init__(
        self,
        estimator: Any,
        features: pd.DataFrame,
        y: np.ndarray,
        classes: np.ndarray | None,
        metric: _Metric,
        n_folds: int,
        seed: int | None,
        n_permutations: int,
        alpha: float,
        tolerance: float,
        n_jobs: int | None = None,
    ) -> None:
        self.n_jobs = n_jobs
        self.estimator = estimator
        self.features = features
        self.y = y
        self.classes = classes
        self.metric = metric
        self.n_folds = n_folds
        self.n_permutations = n_permutations
        self.alpha = alpha
        self.tolerance = tolerance
        self.n = len(y)
        self._seeds = np.random.SeedSequence(seed)
        self._references: dict[Any, list[float]] = {}
        self.plain_folds = _unit_folds(np.arange(self.n), n_folds, self.rng())
        self._plain: tuple[float, np.ndarray] | None = None

    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self._seeds.spawn(1)[0])

    def predict(
        self,
        folds: np.ndarray,
        *,
        kind: str | None = None,
        columns: list[Any] | None = None,
        transform: FoldTransform | None = None,
    ) -> np.ndarray:
        """Out-of-fold predictions of fresh clones of the estimator."""
        kind = kind or self.metric.kind
        features = self.features if columns is None else self.features[columns]

        def fit_fold(fold: int) -> tuple[np.ndarray, np.ndarray]:
            test = np.flatnonzero(folds == fold)
            train = np.flatnonzero(folds != fold)
            frame = features if transform is None else transform(features, train, self.y)
            model = clone(self.estimator).fit(frame.iloc[train], self._raw_y(train))
            return test, _model_output(model, frame.iloc[test], kind, self.classes)

        tasks = [lambda fold=fold: fit_fold(fold) for fold in np.unique(folds)]
        parts = run_tasks(tasks, self.n_jobs)
        out = np.zeros((self.n, *parts[0][1].shape[1:]), dtype=parts[0][1].dtype)
        for test, pred in parts:
            out[test] = pred
        return out

    def _raw_y(self, rows: np.ndarray) -> np.ndarray:
        return self.y[rows] if self.classes is None else self.classes[self.y[rows]]

    def score(self, pred: np.ndarray, rows: np.ndarray | None = None) -> float:
        if rows is None:
            return self.metric.fn(self.y, pred)
        return self.metric.fn(self.y[rows], pred[rows])

    def plain(self) -> tuple[float, np.ndarray]:
        """Score and predictions for random folds of single rows."""
        if self._plain is None:
            pred = self.predict(self.plain_folds)
            self._plain = (self.score(pred), pred)
        return self._plain

    def _reference(
        self, units: np.ndarray, base: np.ndarray | None = None, runs: int | None = None
    ) -> list[float]:
        """Scores for folds of units whose labels were shuffled over the rows.

        With ``base`` (units that are known already), the reference is folds
        of whole ``base`` units instead: the question is then what ``units``
        add beyond them. At least ``runs`` scores are returned (default
        ``n_permutations``); runs are kept and shared between checks.
        """
        runs = runs or self.n_permutations
        with_base = base is not None and len(np.unique(base)) < self.n
        sizes = np.unique(units, return_counts=True)[1]
        small = sizes.max() <= max(1.0, SMALL_UNIT_SHARE * self.n / self.n_folds)
        key: Any
        if with_base:
            assert base is not None
            key = ("base", base.tobytes())
        else:
            key = "rows" if small else tuple(np.sort(sizes))
        scores = self._references.setdefault(key, [])
        if key == "rows" and not scores:
            scores.append(self.plain()[0])
        while len(scores) < runs:
            rng = self.rng()
            if with_base:
                assert base is not None
                shuffled = base
            else:
                shuffled = np.arange(self.n) if small else rng.permutation(units)
            scores.append(self.score(self.predict(_unit_folds(shuffled, self.n_folds, rng))))
        return scores

    def effect(
        self,
        units: np.ndarray,
        transform: FoldTransform | None = None,
        base: np.ndarray | None = None,
    ) -> _Effect:
        """Compare folds of whole units with folds of shuffled units.

        Under the hypothesis that the units carry no information, a score
        with whole units is one more draw from the distribution of the
        reference scores. With ``c`` such scores and ``R`` reference scores,
        ``(mean_ref - mean) / (sd_ref * sqrt(1/c + 1/R))`` then has a t
        distribution with ``R - 1`` degrees of freedom (for scores that are
        about normal across random folds).

        Two looks: one score against ``n_permutations`` reference scores
        first. If that shows neither a material inflation nor an estimate
        below ``tolerance``, three scores against three times as many
        reference scores decide. Every p-value is doubled for the two looks.
        """

        def candidate() -> float:
            folds = _unit_folds(units, self.n_folds, self.rng())
            return self.score(self.predict(folds, transform=transform))

        scores = [candidate()]
        result = self._compare(scores, self._reference(units, base))
        if result.p_material > self.alpha and result.inflation >= self.tolerance:
            reference = self._reference(units, base, runs=SECOND_LOOK * self.n_permutations)
            scores += [candidate() for _ in range(SECOND_LOOK - 1)]
            result = self._compare(scores, reference)
        return result

    def _compare(self, scores: list[float], reference: list[float], pair: bool = False) -> _Effect:
        """Test ``scores`` against ``reference``; ``pair``: gap of two single scores."""
        ref = np.asarray(reference, dtype=float)
        r = len(ref)
        # A score cannot be resolved more finely than one row in n
        sd = max(float(ref.std(ddof=1)), 1.0 / self.n)
        se = sd * np.sqrt(2.0) if pair else sd * np.sqrt(1.0 / len(scores) + 1.0 / r)
        score = float(np.mean(scores))
        center = float(ref.mean()) if not pair else 0.0
        inflation = center - score
        looks = 2.0
        return _Effect(
            score=score,
            reference=[float(v) for v in ref],
            inflation=inflation,
            low=inflation - float(stats.t.ppf(1.0 - self.alpha / looks, r - 1)) * se,
            p_any=min(1.0, looks * float(stats.t.sf(inflation / se, r - 1))),
            p_material=min(
                1.0, looks * float(stats.t.sf((inflation - self.tolerance) / se, r - 1))
            ),
        )

    def claim(self, gap: float, base: np.ndarray | None) -> _Effect:
        """Is a claimed score above an honest one by more than the folds explain?

        An honest evaluation of the same rows differs from this one by the
        choice of folds only, so the gap of two such scores has twice the
        variance of the score across random folds. Two looks as in ``effect``.
        """
        rows = np.arange(self.n)
        result = self._compare([-gap], self._reference(rows, base), pair=True)
        if result.p_material > self.alpha and result.inflation >= self.tolerance:
            reference = self._reference(rows, base, runs=SECOND_LOOK * self.n_permutations)
            result = self._compare([-gap], reference, pair=True)
        return result


# ----------------------------------------------------------------------
# Checks on the data alone
# ----------------------------------------------------------------------


def _row_hashes(features: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(features, index=False).to_numpy()


def _duplicate_chance(features: pd.DataFrame, clusters: np.ndarray, alpha: float) -> dict[str, Any]:
    """Can as many repeated rows as observed be coincidence?

    Two rows are equal at most as often as they are equal in any single
    column. That rate is measured, per column, on the rows without a copy
    (upper confidence limit), which bounds the expected number of equal
    pairs among all rows. ``p_value`` is the Poisson probability of the
    observed number of groups of equal rows under that bound.
    """
    sizes = np.bincount(clusters)
    single = sizes[clusters] == 1
    n, m = len(clusters), int(single.sum())
    n_clusters = int((sizes > 1).sum())
    if m < 2:
        return {"p_value": 1.0, "n_single": m, "expected_max": float("inf"), "column": None}
    pairs = m * (m - 1) / 2.0
    best, best_col = float("inf"), None
    level = 1.0 - alpha / max(features.shape[1], 1)
    for col in features.columns:
        counts = pd.Series(_row_hashes(features.loc[single, [col]])).value_counts().to_numpy()
        collisions = float((counts * (counts - 1) / 2.0).sum())
        rate = float(stats.chi2.ppf(level, 2.0 * (collisions + 1.0))) / 2.0 / pairs
        if rate < best:
            best, best_col = rate, col
    expected = n * (n - 1) / 2.0 * best
    return {
        "p_value": float(stats.poisson.sf(n_clusters - 1, expected)),
        "n_single": m,
        "expected_max": float(expected),
        "column": best_col,
    }


def _distance_matrix(features: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Standardized numeric columns plus one-hot columns of small categoricals."""
    blocks: list[np.ndarray] = []
    n_ignored = 0
    for col in features.columns:
        series = features[col]
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            values = np.where(np.isfinite(values), values, np.nan)
            sd = np.nanstd(values)
            if not np.isfinite(sd) or sd == 0:
                continue
            values = (values - np.nanmean(values)) / sd
            blocks.append(np.nan_to_num(values, nan=0.0)[:, None])
        else:
            codes = _codes(series.to_numpy())
            levels = int(codes.max()) + 1
            if levels > NEAR_MAX_LEVELS:
                n_ignored += 1
                continue
            blocks.append(np.eye(levels)[codes] / np.sqrt(2.0))
    if not blocks:
        return np.zeros((len(features), 0)), n_ignored
    return np.hstack(blocks), n_ignored


def _near_duplicates(
    features: pd.DataFrame, alpha: float, rng: np.random.Generator
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Rows whose nearest neighbour is closer than the local density allows.

    For points spread evenly in ``D`` dimensions around a row, the ratio of
    the distance to the nearest and to the ``m``-th nearest neighbour,
    raised to the power ``D``, is the smallest of ``m - 1`` uniform numbers.
    ``D`` is estimated for every row from neighbours ``m`` to ``k`` (Levina
    and Bickel, 2004), which does not use the nearest one, and is capped at
    the median over all rows. Rows are flagged with the Benjamini-Hochberg
    procedure at ``alpha``. This is a screen: the error rate holds for
    continuous features, and on real data with rounded or sparse columns
    more rows are flagged. Whether flagged rows matter is decided by their
    measured effect on the score.

    Returns:
        Unit per row (flagged rows share a unit with their nearest
        neighbour), or None when the test cannot run, and the evidence.
    """
    matrix, n_ignored = _distance_matrix(features)
    info: dict[str, Any] = {"n_columns_ignored": n_ignored}
    if matrix.shape[1] == 0:
        return None, {**info, "reason": "no numeric or small categorical columns"}
    unique, inverse = np.unique(matrix, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    m_rows = len(unique)
    if m_rows <= 2 * NEAR_K:
        return None, {**info, "reason": f"fewer than {2 * NEAR_K + 1} distinct rows"}
    sample: np.ndarray = np.arange(m_rows)
    if m_rows > NEAR_MAX_ROWS:
        sample = np.sort(rng.choice(m_rows, NEAR_MAX_ROWS, replace=False))
        info["n_sampled"] = NEAR_MAX_ROWS
    points = unique[sample]
    dist, index = NearestNeighbors(n_neighbors=NEAR_K + 1).fit(points).kneighbors(points)
    dist, index = dist[:, 1:], index[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(dist[:, [NEAR_K - 1]] / dist[:, NEAR_M - 1 : NEAR_K - 1])
        local_dim = (NEAR_K - NEAR_M) / logs.sum(axis=1)
    usable = np.isfinite(local_dim) & (local_dim > 0)
    if usable.mean() < 0.5:
        return None, {**info, "reason": "most neighbour distances are tied (discrete data)"}
    dim_cap = float(np.median(local_dim[usable]))
    dim = np.where(usable, np.minimum(local_dim, dim_cap), dim_cap)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dist[:, NEAR_M - 1] > 0, dist[:, 0] / dist[:, NEAR_M - 1], 1.0)
    p_values = 1.0 - (1.0 - ratio**dim) ** (NEAR_M - 1)
    order = np.argsort(p_values)
    passed = p_values[order] <= alpha * np.arange(1, len(order) + 1) / len(order)
    n_flagged = int(np.flatnonzero(passed).max() + 1) if passed.any() else 0
    info.update(dimension=dim_cap, n_tested=len(points))
    if n_flagged == 0:
        return np.arange(len(features)), {**info, "n_rows": 0, "n_clusters": 0}
    flagged = order[:n_flagged]
    point_units = _merge_units(
        np.arange(len(points)),
        _pair_units(len(points), flagged, index[flagged, 0]),
    )
    in_cluster = np.zeros(len(points), dtype=bool)
    in_cluster[flagged] = True
    in_cluster[index[flagged, 0]] = True
    near_unique = np.zeros(m_rows, dtype=bool)
    near_unique[sample] = in_cluster
    # Rows of a flagged point share its unit; all other rows stay alone (exact
    # copies of an unflagged row belong to the duplicates check)
    unit_of_unique = np.zeros(m_rows, dtype=np.int64)
    unit_of_unique[sample] = point_units
    alone = m_rows + np.arange(len(inverse))
    units = np.where(near_unique[inverse], unit_of_unique[inverse], alone)
    info.update(
        n_rows=int(near_unique[inverse].sum()),
        n_clusters=len(np.unique(point_units[in_cluster])),
        median_ratio=float(np.median(ratio[flagged])),
    )
    return np.unique(units, return_inverse=True)[1], info


def _pair_units(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unit array that joins ``a[i]`` with ``b[i]`` (chains are joined by ``_merge_units``)."""
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i, j in zip(a, b, strict=True):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _column_matrix(series: pd.Series) -> np.ndarray | None:
    """Numeric view of one column for the single-feature model, None for categories."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=float)[:, None]
    if _is_numeric(series):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, np.nan)
        low = np.nanmin(values) if np.isfinite(values).any() else 0.0
        return np.nan_to_num(values, nan=low - 1.0)[:, None]
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("int64").to_numpy(dtype=float)[:, None]
    return None


def _id_matrix(values: np.ndarray) -> np.ndarray:
    """Numeric traits of an ID-like column: value or digits, length, first letters."""
    series = pd.Series(values)
    direct = _column_matrix(series)
    if direct is not None:
        return direct
    text = series.astype(str)
    digits = pd.to_numeric(text.str.extract(r"(\d+)")[0], errors="coerce").fillna(-1.0)
    return np.column_stack(
        [
            digits.to_numpy(dtype=float),
            text.str.len().to_numpy(dtype=float),
            _codes(text.str[:1].to_numpy()).astype(float),
            _codes(text.str[:2].to_numpy()).astype(float),
        ]
    )


def _single_feature_oof(
    matrix: np.ndarray | None,
    levels: np.ndarray | None,
    y: np.ndarray,
    classes: np.ndarray | None,
    folds: np.ndarray,
    coarse: bool = False,
) -> np.ndarray:
    """Out-of-fold predictions from one column alone.

    Numeric columns go through a small tree (``coarse``: at most 8 leaves of
    at least 5% of the rows, which suits weak signals; otherwise 32 leaves,
    which suits near-perfect ones); categorical ones are scored by the
    target mean (class shares) of their level in the training folds.
    """
    n_classes = 0 if classes is None else len(classes)
    out = np.zeros((len(y), n_classes)) if n_classes else np.zeros(len(y))
    onehot = np.eye(n_classes)[y] if n_classes else None
    for fold in np.unique(folds):
        test, train = folds == fold, folds != fold
        if matrix is not None:
            n_train = int(train.sum())
            params = (
                {"max_leaf_nodes": 8, "min_samples_leaf": max(2, n_train // 20)}
                if coarse
                else {"max_leaf_nodes": 32, "min_samples_leaf": max(2, n_train // 200)}
            )
            if n_classes:
                tree = DecisionTreeClassifier(random_state=0, **params)
                tree.fit(matrix[train], y[train])
                out[np.ix_(test, tree.classes_)] = tree.predict_proba(matrix[test])
            else:
                reg = DecisionTreeRegressor(random_state=0, **params)
                out[test] = reg.fit(matrix[train], y[train]).predict(matrix[test])
            continue
        assert levels is not None
        target = onehot[train] if onehot is not None else y[train].astype(float)[:, None]
        frame = pd.DataFrame(target).groupby(levels[train]).mean()
        fallback = target.mean(axis=0)
        pred = frame.reindex(levels[test]).to_numpy()
        pred = np.where(np.isnan(pred), fallback, pred)
        out[test] = pred if n_classes else pred[:, 0]
    return out


def _signal_skill(y: np.ndarray, pred: np.ndarray, classes: np.ndarray | None) -> float:
    """Skill for weak signals: with several classes, the mean one-vs-rest Gini."""
    if classes is None or len(classes) == 2:
        return _skill(y, pred, classes)
    ginis = [
        2.0 * float(skm.roc_auc_score(y == k, pred[:, k])) - 1.0
        for k in range(len(classes))
        if 0 < np.sum(y == k) < len(y)
    ]
    return float(np.mean(ginis)) if ginis else 0.0


def _signal_p_value(y: np.ndarray, pred: np.ndarray, classes: np.ndarray | None) -> float:
    """Error rate of the claim that predictions for held-out rows carry signal.

    Exact when the rows were not used to fit the model that predicts them.
    Classes: Mann-Whitney for the probability of each class against the
    rest, Bonferroni over the classes. Regression: Spearman.
    """

    def one(score: np.ndarray, positive: np.ndarray | None) -> float:
        if np.ptp(score) == 0:
            return 1.0
        if positive is None:
            rho, p_two = stats.spearmanr(score, y)
            return float(p_two / 2.0 if rho > 0 else 1.0 - p_two / 2.0)
        if positive.all() or not positive.any():
            return 1.0
        return float(
            stats.mannwhitneyu(score[positive], score[~positive], alternative="greater").pvalue
        )

    if classes is None:
        return one(pred, None)
    if len(classes) == 2:
        return one(pred[:, 1], y == 1)
    p_values = [one(pred[:, k], y == k) for k in range(len(classes))]
    return min(1.0, min(p_values) * len(p_values))


def _is_group_key(series: pd.Series, n: int, n_folds: int) -> bool:
    """Does the column look like the key of an entity with several rows?

    At least 20 values that repeat, none of them in more than 5% of a fold,
    and the form of a key: strings, or integers with an ID-like name.
    """
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    if pd.api.types.is_float_dtype(series):
        return False
    counts = series.value_counts(dropna=True)
    if len(counts) < 20 or len(counts) > n / 2 or series.isna().any():
        return False
    if counts.iloc[0] > max(1.0, SMALL_UNIT_SHARE * n / n_folds):
        return False
    return not _is_numeric(series) or bool(_KEY_NAME.search(str(series.name)))


def _target_copy(series: pd.Series, y: np.ndarray, classes: np.ndarray | None) -> bool:
    """Is the column the target itself: equal, recoded one to one, or rescaled?"""
    if classes is not None:
        levels = _codes(series.to_numpy())
        pairs = len(np.unique(levels.astype(np.int64) * (len(classes) + 1) + y))
        return pairs == len(classes) == int(levels.max()) + 1
    if not _is_numeric(series):
        return False
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0 or np.ptp(y) == 0:
        return False
    slope, intercept = np.polyfit(x, y, 1)
    return bool(np.max(np.abs(slope * x + intercept - y)) <= 1e-9 * np.ptp(y))


def _is_id_like(series: pd.Series) -> bool:
    """Does the column look like a row or entity identifier?"""
    n = len(series)
    if n < 20 or series.nunique(dropna=True) < ID_LIKE_DISTINCT * n:
        return False
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    if _is_numeric(series):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
            return False
        dense = series.nunique() / (values.max() - values.min() + 1.0) >= ID_LIKE_DENSITY
        return bool(dense or _ID_NAME.search(str(series.name)))
    return True


# Encodings of a categorical column by statistics of the target, as functions of
# the per-level count, mean and variance and of the overall mean and variance.
def _encode_mean(n: Any, mean: Any, var: Any, prior: float, prior_var: float) -> Any:
    return mean


def _encode_sklearn(n: Any, mean: Any, var: Any, prior: float, prior_var: float) -> Any:
    if prior_var == 0:
        return np.full_like(np.asarray(mean, dtype=float), prior)
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = prior_var * n / (prior_var * n + var)
    return weight * mean + (1.0 - weight) * prior


_ENCODERS: dict[str, Callable[..., Any]] = {
    "the mean of the target": _encode_mean,
    "scikit-learn's TargetEncoder": _encode_sklearn,
}


def _level_stats(levels: np.ndarray, target: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"t": target}).groupby(levels)["t"].agg(["count", "mean", "var"])


def _encoding_of(
    levels: np.ndarray, column: np.ndarray, target: np.ndarray, rows: np.ndarray | None = None
) -> Callable[..., Any] | None:
    """The encoder that reproduces ``column`` from the target per level, if any."""
    stats_ = _level_stats(levels, target)
    count = stats_["count"].to_numpy(dtype=float)
    mean = stats_["mean"].to_numpy(dtype=float)
    # Population variance, as the encoders use
    var = np.nan_to_num(stats_["var"].to_numpy(dtype=float)) * (count - 1) / count
    position = pd.Series(np.arange(len(stats_)), index=stats_.index).reindex(levels).to_numpy()
    scale = max(float(np.ptp(column)), 1e-12)
    for name, encoder in _ENCODERS.items():
        values = np.asarray(encoder(count, mean, var, float(target.mean()), float(target.var())))
        if np.allclose(values[position], column, rtol=0.0, atol=1e-7 * scale):
            return _ENCODERS[name]
    # m-estimate: (n * mean + m * prior) / (n + m), one m for all levels
    prior = float(target.mean())
    value = pd.Series(column).groupby(levels).first().reindex(stats_.index).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = count * (mean - value) / (value - prior)
    m = m[np.isfinite(m)]
    if len(m) >= 3 and m.min() > 0 and np.ptp(m) <= 1e-6 * max(1.0, float(np.median(m))):
        weight = float(np.median(m))

        def m_estimate(n: Any, mean: Any, var: Any, prior: float, prior_var: float) -> Any:
            return (n * mean + weight * prior) / (n + weight)

        m_estimate.__name__ = f"an m-estimate of the target mean (m = {weight:.3g})"
        return m_estimate
    return None


def _encoder_name(encoder: Callable[..., Any]) -> str:
    for name, fn in _ENCODERS.items():
        if fn is encoder:
            return name
    return encoder.__name__


def _find_target_encodings(
    features: pd.DataFrame, y: np.ndarray, classes: np.ndarray | None
) -> list[dict[str, Any]]:
    """Columns that equal a target statistic per level of themselves or of another column."""
    if classes is None:
        targets = {"": y.astype(float)}
    elif len(classes) == 2:
        targets = {str(classes[1]): (y == 1).astype(float)}
    else:
        targets = {str(c): (y == k).astype(float) for k, c in enumerate(classes)}
    n = len(y)
    floats = [
        c
        for c in features.columns
        if pd.api.types.is_float_dtype(features[c]) and features[c].notna().all()
    ]
    keys = [
        c
        for c in features.columns
        if not pd.api.types.is_float_dtype(features[c]) and 3 <= features[c].nunique() < n
    ][:30]
    found: list[dict[str, Any]] = []
    for col in floats[:200]:
        column = features[col].to_numpy(dtype=float)
        own = _codes(column)
        n_levels = int(own.max()) + 1
        sizes = np.bincount(own)
        # Levels with one row equal the target of that row for any mean encoding:
        # demand levels with several rows that cover most of the data
        if n_levels < 3 or n_levels == n or (sizes[own] > 1).mean() < 0.5:
            continue
        candidates: list[tuple[Any, np.ndarray]] = [(col, own)]
        for key in keys:
            key_codes = _codes(features[key].to_numpy())
            constant = pd.Series(column).groupby(key_codes).nunique().max() == 1
            if constant and key != col:
                candidates.append((key, key_codes))
        hit = None
        for key, levels in reversed(candidates):
            for label, target in targets.items():
                encoder = _encoding_of(levels, column, target)
                # Per level of itself, only the plain mean can be recognised
                if encoder is not None and (key != col or encoder is _encode_mean):
                    hit = {
                        "column": col,
                        "levels_from": key,
                        "levels": levels,
                        "encoder": encoder,
                        "class": label,
                        "target": target,
                        "n_levels": int(levels.max()) + 1,
                    }
                    break
            if hit:
                break
        if hit:
            found.append(hit)
    return found


def _drop_column(col: Any) -> FoldTransform:
    """Fold transform that replaces a column by a constant."""

    def transform(features: pd.DataFrame, train: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        out = features.copy()
        out[col] = float(out[col].iloc[train].mean())
        return out

    return transform


def _refit_encoding(hit: dict[str, Any]) -> FoldTransform:
    """Fold transform that recomputes a target encoding from the training rows."""
    levels, encoder, target, col = hit["levels"], hit["encoder"], hit["target"], hit["column"]

    def transform(features: pd.DataFrame, train: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        stats_ = _level_stats(levels[train], target[train])
        count = stats_["count"].to_numpy(dtype=float)
        var = np.nan_to_num(stats_["var"].to_numpy(dtype=float)) * (count - 1) / count
        prior = float(target[train].mean())
        values = encoder(
            count, stats_["mean"].to_numpy(dtype=float), var, prior, float(target[train].var())
        )
        mapped = pd.Series(np.asarray(values, dtype=float), index=stats_.index).reindex(levels)
        out = features.copy()
        out[col] = mapped.fillna(prior).to_numpy()
        return out

    return transform


# ----------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------


@dataclass
class _Subject:
    """What is under test."""

    features: pd.DataFrame
    ids: np.ndarray
    groups: np.ndarray | None
    times: np.ndarray | None
    base: Any  # estimator that is refitted, or None
    wrapper: Any  # fitted outofsample wrapper, or None
    owner: Any  # wrapper that holds the folds, or None
    id_name: str
    explicit_ids: bool


def _is_wrapper(estimator: Any) -> bool:
    return type(estimator).__module__.split(".")[0] == "outofsample"


def _is_fitted(wrapper: Any) -> bool:
    fitted = getattr(wrapper, "__sklearn_is_fitted__", None)
    return bool(fitted()) if fitted is not None else hasattr(wrapper, "final_estimator_")


def _base_estimator(wrapper: Any) -> Any:
    """The scikit-learn estimator whose folds a wrapper evaluates, or None."""
    if hasattr(wrapper, "steps"):  # OOSPipeline: all steps are fitted inside the folds
        *front, (name, last) = wrapper.steps
        inner = _base_estimator(last) if _is_wrapper(last) else last
        if inner is None:
            return None
        return Pipeline([*front, (name, inner)]) if front else inner
    inner = wrapper.get_params(deep=False).get("estimator")
    if inner is not None and _is_wrapper(inner):  # OOSRepeated or OOSSearch around a wrapper
        return _base_estimator(inner)
    return inner if hasattr(inner, "fit") else None


def _column(frame: pd.DataFrame, name: Any, what: str) -> np.ndarray:
    if name not in frame.columns:
        raise ValueError(f"{what} {name!r} not found in X")
    return frame[name].to_numpy()


def _prepare(
    estimator: Any,
    X: Any,
    y_len: int,
    ids: Any | None,
    id_col: Any,
    group_col: Any,
    time_col: Any,
    fit: Callable[[Any], Any],
) -> _Subject:
    frame = to_dataframe(X)
    if len(frame) != y_len:
        raise ValueError(f"X and y must have the same length, got {len(frame)} and {y_len}")
    times = None if time_col is None else _column(frame, time_col, "time_col")
    if times is not None and pd.isna(times).any():
        raise ValueError(f"time_col {time_col!r} has missing values")

    if not _is_wrapper(estimator):
        explicit = ids is not None or id_col is not None
        if ids is not None:
            id_array = as_id_array(ids)
            if len(id_array) != len(frame):
                raise ValueError("ids must have one entry per row of X")
        elif id_col is not None:
            id_array = _column(frame, id_col, "id_col")
        elif isinstance(X, pd.DataFrame) and X.index.is_unique:
            id_array = X.index.to_numpy()
        else:
            id_array = np.arange(len(frame))
        groups = None if group_col is None else _column(frame, group_col, "group_col")
        drop = [c for c in (id_col, group_col, time_col) if c is not None and c in frame.columns]
        return _Subject(
            features=frame.drop(columns=drop),
            ids=id_array,
            groups=groups,
            times=times,
            base=estimator,
            wrapper=None,
            owner=None,
            id_name=str(id_col) if id_col is not None else "ids",
            explicit_ids=explicit,
        )

    name = type(estimator).__name__
    if name in ("OOSTransformer", "OOSPUClassifier"):
        raise TypeError(f"leak_check does not support {name}: it has no score against y")
    if id_col is not None and id_col != estimator.id_col:
        raise ValueError(
            f"id_col={id_col!r} differs from the id_col of the wrapper ({estimator.id_col!r})"
        )
    wrapper = estimator if _is_fitted(estimator) else fit(estimator)
    owner, n_folds = _router(wrapper)
    if n_folds is None:
        raise TypeError(f"leak_check does not support {name} without fold models")
    source = wrapper if hasattr(wrapper, "_id_source_") else owner
    rows = predict_rows(source, X, ids)
    if source is not owner:
        check_ids(owner, rows.ids)
    if times is None and getattr(rows, "times", None) is not None:
        times = np.asarray(rows.times)  # the time column of TimeFolds
    groups = rows.groups
    own_group = getattr(wrapper, "group_col", None)
    if group_col is not None and group_col != own_group:
        groups = _column(frame, group_col, "group_col")
    return _Subject(
        features=rows.features,
        ids=rows.ids,
        groups=groups,
        times=times,
        base=_base_estimator(wrapper),
        wrapper=wrapper,
        owner=owner,
        id_name=str(wrapper.id_col) if wrapper.id_col is not None else "ids",
        explicit_ids=ids is not None or wrapper.id_col is not None,
    )


# ----------------------------------------------------------------------
# The check
# ----------------------------------------------------------------------


def _fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def leak_check(
    estimator: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None = None,
    id_col: str | int | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    cv: int = 5,
    random_state: int | None = 0,
    scoring: str | Callable[[Any, Any], float] | None = None,
    claimed_score: float | None = None,
    alpha: float = 0.01,
    tolerance: float = 0.01,
    n_permutations: int = 5,
    checks: Iterable[str] | None = None,
    strict: bool = False,
    n_jobs: int | None = None,
) -> LeakReport:
    """Look for target leakage in the evaluation of a model.

    What is checked depends on ``estimator``:

    - A scikit-learn estimator: the evaluation under test is plain K-fold
      cross-validation on random rows, as ``cross_val_score`` would do.
      The report says what such an evaluation would get wrong for this data.
    - An outofsample wrapper, fitted or not (an unfitted one is cloned and
      fitted): the evaluation under test is that of its own folds. ``X``
      and ``y`` must be its training data.

    Checks (names for ``checks`` and ``LeakFinding.check``):

    - ``routing``: rows that no fold model holds out (fitted wrappers).
    - ``pipeline``: steps that use the target and were fitted outside the
      folds (pipelines saved by outofsample 1.1.0 or earlier).
    - ``target_encoding``: a column equals a per-category statistic of the
      target computed on all rows.
    - ``target_proxy``: one feature alone predicts the target almost
      perfectly, and the other features cannot.
    - ``id_columns``: an ID-like column carries signal about the target.
    - ``ids``, ``groups``: rows that share an ID or a group sit in
      different folds, and the score is higher than with whole units.
    - ``duplicates``, ``near_duplicates``: exact or near copies of a row
      sit in different folds.
    - ``time``: random folds score higher than folds of whole time blocks.
    - ``score_gap``: ``claimed_score`` is above the honest score.

    Severity: ``"high"`` when the score is inflated by more than
    ``tolerance`` with error rate ``alpha`` (or a fact with that effect);
    ``"medium"`` when it is inflated at all with error rate ``alpha`` and
    the estimate reaches ``tolerance``; ``"low"`` otherwise. Findings that
    are not facts are worded as suspicious.

    Args:
        estimator: A scikit-learn estimator or an outofsample wrapper.
        X: Features, with the ID, group and time columns if any.
        y: Target (one column).
        ids: Explicit ID array instead of ``id_col``.
        id_col: ID column of ``X``. For a wrapper its own ``id_col`` is used.
        group_col: Group column of ``X``. For a wrapper its own
            ``group_col`` is the default; another column tests a grouping
            the wrapper does not know.
        time_col: Column with the time (or order) of each row. It is not
            used as a feature of a plain estimator.
        cv: Number of folds for the refits.
        random_state: Seed. The default gives the same report on every call.
        scoring: Metric name or function ``f(y_true, y_pred)``, higher is
            better. Default: ROC AUC for two classes, accuracy for more, R2
            for regression.
        claimed_score: A score for this model from your own evaluation on
            the same rows, in the metric of ``scoring``.
        alpha: Error rate of every statistical claim.
        tolerance: Smallest score inflation that counts as material, in
            score units.
        n_permutations: Reference runs per structure test; each costs
            ``cv`` fits.
        checks: Run only these checks.
        strict: Raise ``ValueError`` when a high-severity finding exists.
        n_jobs: Number of folds refitted at the same time, in threads, as in
            the wrappers. The report does not depend on it.

    Returns:
        The report.

    Raises:
        TypeError: For wrappers without a score against ``y``.
        ValueError: For invalid arguments, or under ``strict``.
    """
    selected = set(CHECKS) if checks is None else set(checks)
    unknown = selected - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {list(CHECKS)}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    if n_permutations < 3:
        raise ValueError("n_permutations must be at least 3")
    if not isinstance(cv, (int, np.integer)) or cv < 2:
        raise ValueError("cv must be an integer of at least 2")

    # Polars input is converted once, here
    from_polars = is_polars(X)
    X, ids = to_pandas(X), to_numpy(ids)
    y_arr = validate_target(y)
    if y_arr.ndim != 1:
        raise ValueError("leak_check needs a target with one column")
    if pd.isna(y_arr).any():
        raise ValueError("y has missing values")

    def fit(wrapper: Any) -> Any:
        fitted = clone(wrapper)
        return fitted.fit(X, y_arr) if ids is None else fitted.fit(X, y_arr, ids=ids)

    subject = _prepare(estimator, X, len(y_arr), ids, id_col, group_col, time_col, fit)
    features, n = subject.features, len(y_arr)
    classifier = is_classifier(subject.wrapper if subject.wrapper is not None else estimator)
    classes = np.unique(y_arr) if classifier else None
    y_num = np.searchsorted(classes, y_arr) if classes is not None else y_arr.astype(float)
    metric = _resolve_metric(scoring, subject.wrapper or subject.base, classes)

    findings: list[LeakFinding] = []
    passed: list[str] = []
    skipped: dict[str, str] = {}
    scores: dict[str, Any] = {"metric": metric.name}
    engine: _Engine | None = None
    if subject.base is not None:
        engine = _Engine(
            subject.base,
            features,
            y_num,
            classes,
            metric,
            int(cv),
            random_state,
            n_permutations,
            alpha,
            tolerance,
            n_jobs,
        )
    rng = np.random.default_rng(random_state)

    # --- the evaluation under test -------------------------------------
    if subject.wrapper is not None:
        rows = _owner_rows(subject, X, ids)
        # OOSRepeated has one split per repeat, other wrappers have one
        owners = [_router(repeat)[0] for repeat in getattr(subject.wrapper, "repeats_", ())]
        fold_sets = [
            np.asarray(route_rows(owner, rows), dtype=np.int64)
            for owner in owners or [subject.owner]
        ]
        kwargs = {} if ids is None else {"ids": ids}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evaluated_pred, scored = _wrapper_output(
                subject.wrapper, X, metric.kind, classes, kwargs
            )
        if not scored.all():
            # Rows without an out-of-sample score (e.g. before the first time fold)
            scores["n_unscored"] = int((~scored).sum())
            fold_sets = [np.where(scored, folds, -2) for folds in fold_sets]
        scores["evaluated"] = metric.fn(y_num[scored], evaluated_pred[scored])
        scores["evaluated_folds"] = f"folds of the {type(subject.wrapper).__name__}"
    else:
        assert engine is not None
        fold_sets = [engine.plain_folds]
        scores["evaluated"], evaluated_pred = engine.plain()
        scores["evaluated_folds"] = "random folds"
        scored = np.ones(n, dtype=bool)

    def add(check: str, severity: str, proven: bool, summary: str, advice: str, **kw: Any) -> None:
        findings.append(LeakFinding(check, severity, proven, summary, advice, **kw))

    def effect_kwargs(effect: _Effect, **evidence: Any) -> dict[str, Any]:
        return {
            "effect": effect.inflation,
            "effect_low": effect.low,
            "p_value": effect.p_any,
            "evidence": {
                **evidence,
                "score_whole_units": effect.score,
                "reference_scores": effect.reference,
                "p_material": effect.p_material,
            },
        }

    def effect_text(effect: _Effect) -> str:
        return (
            f"{metric.name} is about {effect.inflation:.3f} higher than with them kept together "
            f"({_fmt_p(effect.p_any)})"
        )

    details: dict[str, dict[str, Any]] = {}
    honest_units: list[np.ndarray] = []
    honest_parts: list[str] = []

    def structure(
        check: str,
        units: np.ndarray,
        what: str,
        advice: str,
        *,
        screen: bool = False,
        cap: str = "high",
        beyond: np.ndarray | None = None,
        **evidence: Any,
    ) -> None:
        """Test one structure the folds under test do not respect.

        ``screen``: the units come from a screen, not from a fact or from the
        caller, so without an effect on the score there is nothing to report.
        ``cap``: highest severity the finding may get.
        ``beyond``: units that are known already (IDs, groups); the effect is
        then measured against folds that keep those together.
        """
        n_units, n_rows = _n_split(units, *fold_sets)
        evidence = {**evidence, "n_units_split": n_units, "n_rows_in_split_units": n_rows}
        if n_units == 0:
            passed.append(check)
            return
        fact = f"{_plural(n_rows, 'row')} {what} in different folds"
        if engine is None:
            if screen:
                skipped[check] = "the effect on the score cannot be measured for this wrapper"
                return
            reason = "the effect on the score cannot be measured for this wrapper"
            add(check, "low", True, f"{fact}; {reason}.", advice, evidence=evidence)
            return
        if len(np.unique(units)) < engine.n_folds:
            skipped[check] = "fewer units than folds"
            return
        if n_rows < tolerance * n:
            # A share of the rows below ``tolerance`` cannot move a score that
            # averages over rows by ``tolerance``
            if screen:
                passed.append(check)
            else:
                add(check, "low", True, f"{fact}; too few to matter.", advice, evidence=evidence)
            return
        try:
            effect = engine.effect(units, base=beyond)
        except ValueError as err:  # e.g. a training fold with one class
            skipped[check] = f"refit failed: {err}"
            return
        severity = effect.severity(alpha, tolerance)
        if severity == "high":
            severity = cap
        if severity == "low" and screen:
            passed.append(check)
            details[check] = effect_kwargs(effect, **evidence)["evidence"]
            details[check].update(effect=effect.inflation, p_value=effect.p_any)
            return
        if severity == "low":
            summary = f"{fact}; no effect on the score shown ({_fmt_p(effect.p_any)})."
        else:
            summary = f"Suspicious: {fact}, and {effect_text(effect)}."
            honest_units.append(units)
            honest_parts.append(check)
        add(check, severity, False, summary, advice, **effect_kwargs(effect, **evidence))

    # --- routing ----------------------------------------------------------
    if "routing" in selected:
        if subject.wrapper is None:
            skipped["routing"] = "needs an outofsample wrapper"
        else:
            _check_routing(
                subject, fold_sets[0], metric, y_num, evaluated_pred, tolerance, add, passed
            )

    # --- pipeline ---------------------------------------------------------
    if "pipeline" in selected:
        if subject.wrapper is None or not hasattr(subject.wrapper, "steps"):
            skipped["pipeline"] = "needs an OOSPipeline"
        else:
            _check_pipeline(subject.wrapper, engine, scores, add, passed)

    # --- target encoding ----------------------------------------------------
    if "target_encoding" in selected:
        hits = _find_target_encodings(features, y_num, classes)
        for hit in hits:
            col, key = hit["column"], hit["levels_from"]
            per = "its own values" if key == col else f"column {key!r}"
            fact = (
                f"Column {col!r} equals {_encoder_name(hit['encoder'])} per level of {per} "
                f"({hit['n_levels']} levels), computed on all rows"
            )
            advice = (
                "Fit the encoder inside the folds: put it in a scikit-learn Pipeline or an "
                "OOSPipeline and pass the raw column."
            )
            evidence = {"column": col, "levels_from": key, "n_levels": hit["n_levels"]}
            if engine is None:
                add("target_encoding", "medium", True, fact + ".", advice, evidence=evidence)
                continue
            own = key == col
            # Levels read from the encoded values merge categories with equal target
            # means, so the encoding cannot be refitted honestly: the score without
            # the column bounds the effect from above
            transform = _drop_column(col) if own else _refit_encoding(hit)
            try:
                effect = engine.effect(np.arange(n), transform=transform)
            except ValueError as err:
                add("target_encoding", "medium", True, fact + ".", advice, evidence=evidence)
                skipped["target_encoding effect"] = f"refit failed: {err}"
                continue
            severity = effect.severity(alpha, tolerance)
            if severity == "low":
                summary = fact + f"; no effect on the score shown ({_fmt_p(effect.p_any)})."
            elif own:
                # An upper bound cannot make the finding more than medium
                severity = "medium"
                summary = (
                    f"{fact}; {metric.name} is {effect.inflation:.3f} higher than without "
                    f"the column ({_fmt_p(effect.p_any)}), which bounds the effect of the leak."
                )
            else:
                summary = (
                    f"{fact}; {metric.name} is about {effect.inflation:.3f} higher than with "
                    f"the encoding fitted inside the folds ({_fmt_p(effect.p_any)})."
                )
            add(
                "target_encoding",
                severity,
                True,
                summary,
                advice,
                **effect_kwargs(effect, **evidence),
            )
        if not hits:
            passed.append("target_encoding")

    # --- IDs, groups ----------------------------------------------------------
    id_units = _codes(subject.ids)
    repeated = len(np.unique(id_units)) < n
    group_units = None if subject.groups is None else _codes(subject.groups)
    if "ids" in selected:
        if not repeated:
            passed.append("ids")
        elif subject.wrapper is not None:
            _check_wrapper_ids(subject, add, passed)
        else:
            nested = group_units is not None and _n_split(id_units, group_units)[0] == 0
            how = "ids=" if subject.id_name == "ids" else f"id_col={subject.id_name!r}"
            if nested and "groups" in selected:
                skipped["ids"] = "every ID lies in one group; see groups"
            else:
                structure(
                    "ids",
                    id_units,
                    f"share their {subject.id_name!r} with a row",
                    "Keep rows with the same ID in one fold: OOSClassifier and OOSRegressor do "
                    f"this with {how}.",
                    n_repeated_ids=int((np.bincount(id_units) > 1).sum()),
                )
    if "groups" in selected:
        if group_units is None:
            # No group column given: is a group key among the features?
            keys = [c for c in features.columns if _is_group_key(features[c], n, int(cv))]
            keys = sorted(keys, key=lambda c: -features[c].nunique())[:2]
            if not keys:
                skipped["groups"] = "no group_col"
            for key in keys:
                structure(
                    "groups",
                    _codes(features[key].to_numpy()),
                    f"share their {key!r} (it looks like a group key and is a feature) with a row",
                    f"If rows with the same {key!r} belong together, pass group_col={key!r}: "
                    "it is then no feature and its rows share a fold.",
                    screen=True,
                    cap="medium",
                    column=key,
                    n_groups=int(features[key].nunique()),
                )
        else:
            name = group_col if group_col is not None else subject.wrapper.group_col
            # As in the wrappers, groups take the place of repeated IDs
            structure(
                "groups",
                group_units,
                f"share their {name!r} with a row",
                f"Keep groups together: pass group_col={name!r} to the wrapper.",
                n_groups=len(np.unique(group_units)),
            )

    # --- duplicates -------------------------------------------------------------
    # Copies inside one ID or group are covered by the ids and groups checks
    declared = id_units if group_units is None else _merge_units(id_units, group_units)
    dup_units: np.ndarray | None = None
    if "duplicates" in selected or "near_duplicates" in selected:
        try:
            dup_units = np.unique(_row_hashes(features), return_inverse=True)[1]
        except TypeError:
            skipped["duplicates"] = "rows cannot be compared (unhashable values)"
    if "duplicates" in selected and dup_units is not None:
        sizes = np.bincount(dup_units)
        n_dup = int((sizes[dup_units] > 1).sum())
        if n_dup == 0 or _n_split(dup_units, declared)[0] == 0:
            passed.append("duplicates")
        elif len(sizes) < MOSTLY_UNIQUE * n:
            skipped["duplicates"] = (
                f"only {len(sizes)} distinct rows among {n}: the features have few distinct "
                "values, so equal rows are normal here"
            )
        else:
            chance = _duplicate_chance(features, dup_units, alpha)
            same = pd.Series(y_num).groupby(dup_units).nunique().to_numpy()
            evidence = {
                "n_duplicate_rows": n_dup,
                "n_groups_of_equal_rows": int((sizes > 1).sum()),
                "share_with_equal_target": float(np.mean(same[sizes > 1] == 1)),
                "chance": chance,
            }
            structure(
                "duplicates",
                _merge_units(dup_units, declared),
                "have an exact copy" + (" with another ID" if subject.explicit_ids else ""),
                "Look at some of them. If one record is stored several times, remove the copies, "
                "or give them one ID or group so that they share a fold. If different cases "
                "happen to have equal values, and new data will repeat old rows in the same way, "
                "the copies are legitimate and the score is right for such data: keep them.",
                beyond=declared,
                screen=True,
                **evidence,
            )

    if dup_units is not None and any(
        f.check == "duplicates" and f.severity != "low" for f in findings
    ):
        # Near-copies are then tested beyond the exact ones
        declared = _merge_units(declared, dup_units)

    # --- near-duplicates ----------------------------------------------------------
    if "near_duplicates" in selected:
        near_units, info = _near_duplicates(features, alpha, rng)
        if near_units is None:
            skipped["near_duplicates"] = info["reason"]
        elif info["n_rows"] == 0 or _n_split(near_units, declared)[0] == 0:
            passed.append("near_duplicates")
        else:
            structure(
                "near_duplicates",
                _merge_units(near_units, declared),
                "have a near-copy" + (" with another ID" if subject.explicit_ids else ""),
                "Find out why rows nearly repeat (same entity measured twice, augmented or "
                "resampled rows) and give them one ID or group.",
                beyond=declared,
                screen=True,
                **info,
            )

    # --- single features ----------------------------------------------------
    encoded = {f.evidence.get("column") for f in findings if f.check == "target_encoding"}
    if "target_proxy" in selected or "id_columns" in selected:
        # The single-feature models hold out whole IDs and groups, and what the
        # checks above found: a column must not score by recognising a copy
        column_units = _merge_units(declared, *honest_units)
        if len(np.unique(column_units)) < 5:
            column_units = id_units
        _check_columns(
            subject,
            engine,
            column_units,
            y_num,
            classes,
            alpha,
            tolerance,
            selected,
            encoded,
            add,
            passed,
        )

    # --- time ------------------------------------------------------------------------
    if "time" in selected:
        if subject.times is None:
            skipped["time"] = "no time_col"
        elif all(_folds_follow_time(subject.times, folds) for folds in fold_sets):
            passed.append("time")
        elif engine is None:
            skipped["time"] = "the effect on the score cannot be measured for this wrapper"
        else:
            blocks = _time_blocks(subject.times, engine.n_folds)
            try:
                effect = engine.effect(blocks)
            except ValueError as err:
                skipped["time"] = f"refit failed: {err}"
            else:
                severity = effect.severity(alpha, tolerance)
                if severity != "low":
                    add(
                        "time",
                        severity,
                        False,
                        f"Suspicious: with folds of whole time blocks {metric.name} is about "
                        f"{effect.inflation:.3f} lower than with random folds "
                        f"({_fmt_p(effect.p_any)}): rows close in time resemble each other.",
                        "If the model predicts later rows, score each row with a model trained "
                        f"on earlier rows: cv=TimeFolds({time_col!r}, {engine.n_folds}) in a "
                        "wrapper. If time is only a nuisance, keep periods together with "
                        "group_col.",
                        **effect_kwargs(effect, n_blocks=engine.n_folds),
                    )
                    scores["time_blocks"] = effect.score
                    forward = _forward_score(engine, subject, metric)
                    if forward is not None:
                        scores["time_folds"] = forward
                        scores["time_folds_folds"] = "TimeFolds: models trained on earlier rows"
                else:
                    passed.append("time")

    # --- honest score and claimed score ------------------------------------------------
    honest_pred: np.ndarray | None = None
    honest_final: np.ndarray | None = None
    if engine is not None and (honest_units or (subject.wrapper is None and repeated)):
        honest_final = _merge_units(id_units, *honest_units)
        honest_pred = engine.predict(_unit_folds(honest_final, engine.n_folds, engine.rng()))
        scores["honest"] = engine.score(honest_pred)
        kept = (["ids"] if repeated and "ids" not in honest_parts else []) + honest_parts
        scores["honest_folds"] = "kept together: " + ", ".join(dict.fromkeys(kept))
    if "score_gap" in selected:
        if claimed_score is None:
            skipped["score_gap"] = "no claimed_score"
        else:
            scores["claimed"] = float(claimed_score)
            honest = scores.get("honest", scores["evaluated"])
            gap = float(claimed_score) - honest
            if engine is not None:
                claim = engine.claim(gap, honest_final)
                p_any, p_material, low = claim.p_any, claim.p_material, claim.low
                sd = float(np.std(claim.reference, ddof=1))
            else:
                pred = honest_pred if honest_pred is not None else evaluated_pred
                sd = _bootstrap_sd(metric, y_num[scored], pred[scored], id_units[scored], rng)
                p_any = float(stats.norm.sf(gap / sd))
                p_material = float(stats.norm.sf((gap - tolerance) / sd))
                low = gap - float(stats.norm.ppf(1 - alpha)) * sd
            if p_material <= alpha or (p_any <= alpha and gap >= tolerance):
                add(
                    "score_gap",
                    "high" if p_material <= alpha else "medium",
                    False,
                    f"Suspicious: the claimed {metric.name} {claimed_score:.3f} is {gap:.3f} "
                    f"above the honest {honest:.3f} ({_fmt_p(p_any)}).",
                    "Look for what the claimed evaluation did differently: preprocessing or "
                    "feature selection fitted on all rows, tuning on the test folds, scores "
                    "of rows the model was trained on.",
                    effect=gap,
                    effect_low=low,
                    p_value=p_any,
                    evidence={"honest": honest, "sd": sd, "p_material": p_material},
                )
            else:
                passed.append("score_gap")

    findings.sort(key=lambda f: (SEVERITIES.index(f.severity), CHECKS.index(f.check)))
    report = LeakReport(
        findings=findings,
        scores=scores,
        passed=[
            c
            for c in CHECKS
            if c in passed and c not in skipped and not any(f.check == c for f in findings)
        ],
        skipped={c: r for c, r in skipped.items() if c in selected or c not in CHECKS},
        alpha=alpha,
        tolerance=tolerance,
        n_rows=n,
        details=details,
        polars=from_polars,
    )
    if strict and report.max_severity == "high":
        raise ValueError("leak_check found high-severity problems:\n" + str(report))
    return report


def _forward_score(engine: _Engine, subject: _Subject, metric: _Metric) -> float | None:
    """Score of ``TimeFolds``: each row by a model trained on earlier rows only."""
    from ._estimators import OOSModel
    from ._time import TimeFolds

    name = "__leak_check_time__"
    frame = subject.features.assign(**{name: subject.times})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = OOSModel(
                engine.estimator,
                id_col=None,
                cv=TimeFolds(name, engine.n_folds),
                strict=False,
                n_jobs=engine.n_jobs,
            )
            model.fit(frame, engine._raw_y(np.arange(engine.n)))
            pred, scored = _wrapper_output(model, frame, metric.kind, engine.classes, {})
        return metric.fn(engine.y[scored], pred[scored])
    except (ValueError, TypeError):
        return None


def _wrapper_output(
    wrapper: Any, X: Any, kind: str, classes: np.ndarray | None, kwargs: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Predictions of a fitted wrapper, and which rows have one (not NaN)."""
    if classes is not None and kind == "label":
        raw = np.asarray(wrapper.predict(X, **kwargs), dtype=object)
        scored = np.asarray(~pd.isna(raw), dtype=bool)
        pred = np.zeros(len(raw), dtype=np.int64)
        pred[scored] = np.searchsorted(classes, raw[scored].astype(classes.dtype))
        return pred, scored
    pred = _model_output(wrapper, X, kind, classes, **kwargs)
    missing = np.isnan(pred.reshape(len(pred), -1)).any(axis=1)
    return np.nan_to_num(pred), np.asarray(~missing, dtype=bool)


def _owner_rows(subject: _Subject, X: Any, ids: Any | None) -> Any:
    """The rows of X as the wrapper that holds the folds identifies them."""
    wrapper, owner = subject.wrapper, subject.owner
    source = wrapper if hasattr(wrapper, "_id_source_") else owner
    return predict_rows(source, X, ids, check=False)


def _bootstrap_sd(
    metric: _Metric, y: np.ndarray, pred: np.ndarray, units: np.ndarray, rng: np.random.Generator
) -> float:
    """Standard deviation of the score over resamples of whole units."""
    order = np.argsort(units, kind="stable")
    starts = np.flatnonzero(np.r_[True, units[order][1:] != units[order][:-1]])
    members = np.split(order, starts[1:])
    values = []
    for _ in range(_N_BOOT):
        draw = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in draw])
        try:
            values.append(metric.fn(y[rows], pred[rows]))
        except ValueError:  # a resample without one of the classes
            continue
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return max(sd, 1.0 / len(y))


def _check_routing(
    subject: _Subject,
    folds: np.ndarray,
    metric: _Metric,
    y: np.ndarray,
    pred: np.ndarray,
    tolerance: float,
    add: Callable[..., None],
    passed: list[str],
) -> None:
    n = len(folds)
    general = folds == -1
    n_general = int(general.sum())
    if n_general == 0:
        passed.append("routing")
        return
    advice = (
        "Give every training row an ID that predict can match (same type and format as in "
        "fit) and use a splitter that holds every row out once."
    )
    evidence: dict[str, Any] = {"n_general": n_general, "share_general": n_general / n}
    if n_general == n:
        add(
            "routing",
            "high",
            True,
            "No row of X is held out by a fold model: every score comes from the general "
            "model, which was trained on these rows if they are the training data.",
            advice + " Check that X is the training data and that its IDs match.",
            evidence=evidence,
        )
        return
    effect = None
    with contextlib.suppress(ValueError):
        routed_score = metric.fn(y[~general], pred[~general])
        effect = metric.fn(y, pred) - routed_score
        evidence["score_routed_rows"] = routed_score
    material = effect is not None and effect >= tolerance
    tail = (
        f"; they raise {metric.name} by {effect:.3f}" if effect is not None and effect > 0 else ""
    )
    add(
        "routing",
        "high" if material else "medium",
        True,
        f"{n_general} of {n} rows are held out by no fold model and are scored by the "
        f"general model, which was trained on them{tail}.",
        advice,
        effect=effect,
        evidence=evidence,
    )


def _check_wrapper_ids(subject: _Subject, add: Callable[..., None], passed: list[str]) -> None:
    """Repeated IDs in a fitted wrapper: does a fold model score an ID it trained on?"""
    owner = subject.owner
    train_ids, oos_ids = getattr(owner, "train_ids_", None), getattr(owner, "oos_ids_", None)
    if not train_ids or not oos_ids:
        passed.append("ids")
        return
    n_leaky = 0
    for train, oos in zip(train_ids, oos_ids, strict=True):
        n_leaky += len(
            pd.Index(pd.unique(np.asarray(oos, dtype=object))).intersection(
                pd.Index(np.asarray(train, dtype=object))
            )
        )
    if n_leaky == 0:
        passed.append("ids")
        return
    add(
        "ids",
        "high",
        True,
        f"{_plural(n_leaky, 'ID')} are scored by a fold model that was trained on another row "
        "with the same ID.",
        "Use an integer cv (repeated IDs then share a fold) or a group-aware splitter, and "
        "keep strict=True.",
        evidence={"n_ids": n_leaky},
    )


def _uses_target(step: Any) -> bool:
    """True for transformers that need the target to fit, or score features with it."""
    try:
        if step.__sklearn_tags__().target_tags.required:
            return True
    except (AttributeError, TypeError):
        pass
    if hasattr(step, "score_func") or type(step).__name__ in ("SelectFromModel", "RFE", "RFECV"):
        return True
    try:
        y_param = inspect.signature(step.fit).parameters.get("y")
    except (TypeError, ValueError, AttributeError):
        return False
    return y_param is not None and y_param.default is inspect.Parameter.empty


def _check_pipeline(
    wrapper: Any,
    engine: _Engine | None,
    scores: dict[str, Any],
    add: Callable[..., None],
    passed: list[str],
) -> None:
    """Pipelines saved by outofsample <= 1.1.0 chained out-of-sample transformers."""
    state = vars(wrapper)
    if "transformers_" not in state:
        # All steps are fitted inside each fold
        passed.append("pipeline")
        return
    nested_from = state.get("nested_from_") if state.get("fold_chains_") else None
    leaky = [
        name
        for i, (name, step) in enumerate(wrapper.steps[:-1])
        if _uses_target(step) and (nested_from is None or i < nested_from)
    ]
    advice = "Fit the pipeline again with this version: every step is then fitted inside each fold."
    if not leaky:
        add(
            "pipeline",
            "low",
            True,
            "This pipeline was fitted by outofsample 1.1.0 or earlier: its transformer steps "
            "were not fitted together with the final model in each fold.",
            advice,
            evidence={"steps": [name for name, _ in wrapper.steps[:-1]]},
        )
        return
    fact = (
        f"Step {', '.join(map(repr, leaky))} uses the target and was fitted outside the "
        "folds of the final model: the features of a fold's training rows contain the "
        "targets of the held-out rows"
    )
    effect = None
    if engine is not None:
        with contextlib.suppress(ValueError):
            # The saved score against refits with every step inside the folds
            reference = engine._reference(np.arange(engine.n))
            effect = engine._compare(
                [2 * float(np.mean(reference)) - scores["evaluated"]], reference
            )
    if effect is None:
        add("pipeline", "high", True, fact + ".", advice, evidence={"steps": leaky})
        return
    material = effect.severity(engine.alpha, engine.tolerance) != "low"  # type: ignore[union-attr]
    name = engine.metric.name  # type: ignore[union-attr]
    tail = (
        f"{name} is {effect.inflation:.3f} above a refit with every step inside the folds"
        if material
        else f"{name} is not shown to be above a refit with every step inside the folds"
    )
    add(
        "pipeline",
        "high" if material else "medium",
        True,
        f"{fact}; {tail} ({_fmt_p(effect.p_any)}).",
        advice,
        effect=effect.inflation,
        effect_low=effect.low,
        p_value=effect.p_any,
        evidence={"steps": leaky, "reference_scores": effect.reference},
    )


def _check_columns(
    subject: _Subject,
    engine: _Engine | None,
    units: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray | None,
    alpha: float,
    tolerance: float,
    selected: set[str],
    encoded: set[Any],
    add: Callable[..., None],
    passed: list[str],
) -> None:
    """Single features: almost perfect predictors, and ID-like columns with signal."""
    features = subject.features
    n = len(y)
    seed = np.random.default_rng(0)
    own_folds = _unit_folds(units, 5, seed)

    def oof(series: pd.Series, id_like: bool, coarse: bool = False) -> np.ndarray:
        matrix = _id_matrix(series.to_numpy()) if id_like else _column_matrix(series)
        levels = None if matrix is not None else _codes(series.to_numpy())
        return _single_feature_oof(matrix, levels, y, classes, own_folds, coarse)

    def best(series: pd.Series, id_like: bool) -> tuple[float, np.ndarray]:
        """The better of the fine and the coarse single-feature model."""
        options = [oof(series, id_like, coarse) for coarse in (False, True)]
        skill = [_skill(y, pred, classes) for pred in options]
        return max(zip(skill, options, strict=True), key=lambda pair: pair[0])

    columns = list(features.columns)
    if len(columns) > PROXY_MAX_FEATURES:
        # A first look on one fold picks the columns worth a full one
        halves = own_folds % 2
        first = [_skill(y, oof_on(features[col], y, classes, halves), classes) for col in columns]
        keep = np.argsort(first)[::-1][:PROXY_MAX_FEATURES]
        columns = [columns[i] for i in sorted(keep)]

    id_like = {col for col in features.columns if _is_id_like(features[col])}
    skills: dict[Any, tuple[float, np.ndarray]] = {}
    for col in dict.fromkeys([*columns, *id_like]):
        skills[col] = best(features[col], col in id_like)

    copies = [c for c in features.columns if _target_copy(features[c], y, classes)]
    if "target_proxy" in selected and len(y) >= 20:
        for col in copies:
            add(
                "target_proxy",
                "high",
                True,
                f"Column {col!r} is the target itself (the same values, recoded or rescaled).",
                f"Drop {col!r} from X.",
                evidence={"column": col, "target_copy": True},
            )
        encoded = encoded | set(copies)
    if "target_proxy" in selected:
        strong = sorted(
            (c for c in skills if skills[c][0] >= STRONG_SKILL and c not in encoded),
            key=lambda c: -skills[c][0],
        )
        near = [c for c in strong if skills[c][0] >= NEAR_PERFECT_SKILL]
        found = bool(copies)
        # What can the other columns do? The better of the estimator on all of them
        # and the best single one. Near-perfect columns are left out: a leaked target
        # often comes in several columns
        others = [c for c in features.columns if c not in near and c not in copies]
        cache: dict[tuple[Any, ...], tuple[float, np.ndarray | None]] = {}

        def rest_of(col: Any) -> tuple[float, np.ndarray | None]:
            rest = tuple(c for c in others if c != col)
            if rest not in cache:
                best_rest: tuple[float, np.ndarray | None] = max(
                    ((skills[c][0], skills[c][1]) for c in rest if c in skills),
                    key=lambda pair: pair[0],
                    default=(0.0, None),
                )
                if engine is not None and rest:
                    kind = "value" if classes is None else "label"
                    if classes is not None and _has_scores(engine.estimator):
                        kind = "proba"
                    with contextlib.suppress(ValueError):
                        pred = engine.predict(own_folds, kind=kind, columns=list(rest))
                        if _skill(y, pred, classes) > best_rest[0]:
                            best_rest = (_skill(y, pred, classes), pred)
                cache[rest] = best_rest
            return cache[rest]

        for col in strong[:3]:
            skill, pred = skills[col]
            rest_skill, rest_pred = rest_of(col)
            diffs = []
            if rest_pred is not None:
                for _ in range(_N_BOOT):
                    rows = seed.integers(0, n, n)
                    diffs.append(
                        _skill(y[rows], pred[rows], classes)
                        - _skill(y[rows], rest_pred[rows], classes)
                    )
            sd = max(float(np.std(diffs, ddof=1)), 1.0 / n) if diffs else 1.0 / n
            p_dominant = float(stats.norm.sf((skill - rest_skill - tolerance) / sd))
            evidence = {
                "column": col,
                "skill_alone": skill,
                "skill_other_columns": rest_skill,
                "near_perfect_columns": near,
                "test": "the column alone beats the other columns by more than tolerance",
            }
            how = "almost perfectly" if col in near else "strongly"
            if p_dominant <= alpha:
                found = True
                add(
                    "target_proxy",
                    "high" if col in near else "medium",
                    False,
                    f"Suspicious: column {col!r} alone predicts the target {how} (skill "
                    f"{skill:.3f} of 1); the other columns reach {rest_skill:.3f} "
                    f"({_fmt_p(p_dominant)}).",
                    f"Check that {col!r} is known before the target exists and is not "
                    "derived from it; drop it otherwise.",
                    p_value=p_dominant,
                    evidence=evidence,
                )
            elif col in near:
                found = True
                add(
                    "target_proxy",
                    "low",
                    False,
                    f"Column {col!r} alone predicts the target almost perfectly (skill "
                    f"{skill:.3f} of 1); the other columns do about as well "
                    f"({rest_skill:.3f}).",
                    f"Check that {col!r} is known before the target exists.",
                    p_value=p_dominant,
                    evidence=evidence,
                )
        if not found:
            passed.append("target_proxy")

    if "id_columns" in selected:
        candidates: list[tuple[str, pd.Series, bool]] = [
            (str(col), features[col], True) for col in id_like
        ]
        if subject.explicit_ids and len(np.unique(_codes(subject.ids))) >= ID_LIKE_DISTINCT * n:
            candidates.append((subject.id_name, pd.Series(subject.ids), False))
        found = False
        for name, series, is_feature in candidates:
            # One model fitted on three fifths of the rows, tested on the rest: scores
            # of cross-fitted models depend on each other, which makes a test on all
            # rows too confident. The coarse model alone, so that no choice between
            # models enters the p-value
            matrix = _id_matrix(series.to_numpy())
            part = (own_folds >= 3).astype(np.int64)
            held = part == 1
            pred = _single_feature_oof(matrix, None, y, classes, part, coarse=True)[held]
            skill = _signal_skill(y[held], pred, classes)
            p_value = min(1.0, _signal_p_value(y[held], pred, classes) * len(candidates))
            if p_value > alpha or skill < ID_SIGNAL_SKILL:
                continue
            found = True
            evidence = {"column": name, "skill_alone": skill, "is_feature": is_feature}
            if is_feature:
                add(
                    "id_columns",
                    "medium",
                    False,
                    f"Suspicious: column {name!r} looks like an ID and is a feature, and it "
                    f"alone predicts the target (skill {skill:.3f} of 1, {_fmt_p(p_value)}).",
                    f"An ID cannot help with new rows. Drop {name!r} or pass it as id_col; "
                    "if it follows time or the order of collection, check with time_col.",
                    p_value=p_value,
                    evidence=evidence,
                )
            else:
                add(
                    "id_columns",
                    "low",
                    False,
                    f"The IDs ({name!r}) carry signal about the target (skill {skill:.3f} of "
                    f"1, {_fmt_p(p_value)}). They are not a feature, so the model cannot use it.",
                    "If IDs follow time or the order of collection, check with time_col.",
                    p_value=p_value,
                    evidence=evidence,
                )
        if not found:
            passed.append("id_columns")


def oof_on(
    series: pd.Series, y: np.ndarray, classes: np.ndarray | None, folds: np.ndarray
) -> np.ndarray:
    """Single-feature predictions for the folds given (used for a first look)."""
    matrix = _column_matrix(series)
    levels = None if matrix is not None else _codes(series.to_numpy())
    return _single_feature_oof(matrix, levels, y, classes, folds)
