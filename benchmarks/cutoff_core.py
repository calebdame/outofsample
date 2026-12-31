"""Core of the cutoff search (prototype for outofsample/_threshold.py)."""

from __future__ import annotations

import numpy as np


class Curve:
    """Confusion counts for every way to cut sorted scores.

    Candidate 0 predicts no row positive. Candidate j >= 1 predicts the rows
    with the j largest distinct scores positive. ``cut[j]`` is the threshold
    of candidate j for the rule ``score >= cut``: halfway between the last
    included and the first excluded distinct score.
    """

    def __init__(self, positive: np.ndarray, score: np.ndarray) -> None:
        order = np.argsort(-score, kind="stable")
        self.order = order
        s = score[order]
        self.positive = positive[order].astype(float)
        # last row of every run of equal scores
        self.ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
        distinct = s[self.ends]
        below = np.r_[distinct[1:], distinct[-1]]
        self.cut = np.r_[np.nextafter(distinct[0], np.inf), (distinct + below) / 2]

    def counts(self, weight: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """tp, fp, fn, tn per candidate; ``weight`` is per row, in input order."""
        w = np.ones(len(self.order)) if weight is None else weight[self.order]
        tp = np.r_[0.0, np.cumsum(w * self.positive)[self.ends]]
        fp = np.r_[0.0, np.cumsum(w * (1 - self.positive))[self.ends]]
        return tp, fp, tp[-1] - tp, fp[-1] - fp


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def metric_values(name, tp, fp, fn, tn):
    if name == "accuracy":
        return _ratio(tp + tn, tp + fp + fn + tn)
    if name == "balanced_accuracy":
        return (_ratio(tp, tp + fn) + _ratio(tn, tn + fp)) / 2
    if name == "f1":
        return _ratio(2 * tp, 2 * tp + fp + fn)
    if name == "precision":
        return _ratio(tp, tp + fp)
    if name == "recall":
        return _ratio(tp, tp + fn)
    if isinstance(name, dict):  # gain per outcome, mean per row
        g = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0, **name}
        return _ratio(g["tp"] * tp + g["fp"] * fp + g["fn"] * fn + g["tn"] * tn, tp + fp + fn + tn)
    raise ValueError(name)


def objective(scoring, constraint, tp, fp, fn, tn):
    """Value to maximise per candidate; -inf where the constraint fails."""
    value = metric_values(scoring, tp, fp, fn, tn)
    if constraint is not None:
        name, minimum = constraint
        ok = metric_values(name, tp, fp, fn, tn) >= minimum
        value = np.where(ok, value, -np.inf)
    return value


def pick(value: np.ndarray, rule: str = "middle") -> int:
    """Index of the best candidate; ``rule`` settles exact ties."""
    best = np.flatnonzero(value == value.max())
    if rule == "first":
        return int(best[0])
    if rule == "last":
        return int(best[-1])
    return int(best[len(best) // 2])
