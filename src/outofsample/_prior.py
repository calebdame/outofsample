"""Labeling propensity and class prior for PU learning, from out-of-sample scores.

With labels selected completely at random among the positives (SCAR), a share
``c = P(s=1|y=1)`` of the positives is labeled and the class prior is
``P(y=1) = P(s=1) / c``. Among rows that are all positive the labeled share is
``c``; among any other rows it is smaller. So ``c`` is the largest labeled
share that a region of the feature space can have, and it is reached on a
region that holds only positives (a "pure positive region").

``top_region`` looks for that region at the top of the out-of-sample ranking:
for every ``k`` it takes the ``k`` best-scored rows and the labeled share among
them, and returns the largest lower confidence bound of that share. The idea
is the one behind TIcE (Bekker & Davis, 2018) and the best-bin estimator
(Garg et al., 2021), which search tree leaves and score thresholds for the
purest region; both subtract a wide confidence term and therefore report a
``c`` that is too small. One standard error is enough to offset the noise that
a maximum over many regions picks up, so the estimate has no systematic error
when a pure positive region exists.

Without a pure positive region the labeled share stays below ``c`` everywhere,
``c`` is underestimated and the prior overestimated. PU data cannot tell the
two situations apart (Blanchard et al., 2010): the result is always the
largest prior that the data allow.

The scores are used for ranking only, so they need not be calibrated. They
must be out-of-sample: a model that has seen a row's own label ranks labeled
rows first and makes every top region look pure.

The estimators of Elkan & Noto (2008) are kept for comparison. They read ``c``
off the calibrated scores of the labeled positives; their mean (``"e1"``) is
``c * E[P(y=1|x) | y=1]``, which is below ``c`` as soon as the classes overlap.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import norm

C_ESTIMATORS = ("top", "e1", "e3", "quantile")

# Standard errors subtracted from the labeled share of a top region. Measured
# on 19 public datasets and synthetic data: no bias with a pure positive
# region for 1.0, an underestimated prior for less, an overestimated one for more
_TOP_Z = 1.0
# Smallest top region considered. Guards against a handful of labeled rows
# that happen to rank first
_TOP_MIN_ROWS = 30


class TopRegion(NamedTuple):
    """Result of ``top_region``.

    Attributes:
        c: Estimated labeling propensity.
        c_low: Lower confidence bound for ``c``. Holds under SCAR alone.
        c_high: Upper confidence bound for ``c``. Holds only if the chosen
            region is a pure positive region.
        rows: Number of rows in the chosen top region.
        labeled: Number of labeled positives among them.
    """

    c: float
    c_low: float
    c_high: float
    rows: int
    labeled: int


def tail_counts(pos_scores: np.ndarray, unl_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count the rows at or above every distinct score.

    Args:
        pos_scores: Scores of the labeled positives.
        unl_scores: Scores of the unlabeled rows.

    Returns:
        Two arrays over the distinct scores in descending order: the number of
        labeled positives and of unlabeled rows with a score at least that
        high. Rows with equal scores enter together.
    """
    scores = np.concatenate([pos_scores, unl_scores])
    labeled = np.zeros(len(scores), dtype=bool)
    labeled[: len(pos_scores)] = True
    order = np.argsort(-scores, kind="stable")
    scores, labeled = scores[order], labeled[order]
    last_of_tie = np.r_[scores[1:] != scores[:-1], True]
    return np.cumsum(labeled)[last_of_tie], np.cumsum(~labeled)[last_of_tie]


def wilson_bounds(
    successes: np.ndarray, trials: np.ndarray, z: float
) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score bounds of a share, ``z`` standard errors wide.

    Unlike the normal approximation they stay inside ``[0, 1]`` and keep a
    width when the share is 0 or 1.
    """
    share = successes / trials
    scale = 1.0 + z * z / trials
    centre = (share + z * z / (2.0 * trials)) / scale
    half = z * np.sqrt(share * (1.0 - share) / trials + z * z / (4.0 * trials * trials)) / scale
    return centre - half, centre + half


def _uniform_z(alpha: float, n_looks_ratio: float) -> float:
    """Standard errors for a bound that holds over all top regions at once.

    The labeled shares of nested regions form a random walk. The probability
    that the walk exceeds ``b`` standard errors somewhere between ``m`` and
    ``n`` rows is about ``b * pdf(b) * log(n / m)`` (Siegmund, 1985).
    """
    single = float(norm.ppf(1.0 - alpha))
    log_ratio = np.log(max(n_looks_ratio, 1.0))
    if log_ratio <= 0.0:
        return single
    lo, hi = single, 10.0
    if lo * norm.pdf(lo) * log_ratio <= alpha:
        return single
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid * norm.pdf(mid) * log_ratio > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def top_region(pos_scores: np.ndarray, unl_scores: np.ndarray, alpha: float = 0.1) -> TopRegion:
    """Labeling propensity from the purest-looking top region of the ranking.

    Args:
        pos_scores: Out-of-sample scores of the labeled positives. Any score
            that ranks likely positives first.
        unl_scores: Out-of-sample scores of the unlabeled rows.
        alpha: Miscoverage of the interval ``[c_low, c_high]``.

    Returns:
        The estimate, its interval and the region it rests on.
    """
    pos_scores = np.asarray(pos_scores, dtype=float)
    unl_scores = np.asarray(unl_scores, dtype=float)
    if len(pos_scores) == 0:
        raise ValueError("Cannot estimate c without labeled positives")
    labeled, unlabeled = tail_counts(pos_scores, unl_scores)
    rows = (labeled + unlabeled).astype(float)
    n = rows[-1]
    regions = np.flatnonzero(rows >= min(_TOP_MIN_ROWS, n))
    labeled, rows = labeled[regions], rows[regions]

    low = wilson_bounds(labeled, rows, _TOP_Z)[0]
    best = int(np.argmax(low))
    c = float(np.clip(low[best], 1e-6, 1.0))

    # c is at least the labeled share of every region, pure or not: the
    # largest lower bound over all regions is a lower bound for c
    z_all = _uniform_z(alpha / 2.0, n / rows[0])
    c_low = float(np.max(wilson_bounds(labeled, rows, z_all)[0]))
    # c is at most the labeled share of a pure region
    z_one = float(norm.ppf(1.0 - alpha / 2.0))
    c_high = float(wilson_bounds(labeled[best], rows[best], z_one)[1])
    return TopRegion(
        c=c,
        c_low=float(np.clip(min(c_low, c), 1e-6, 1.0)),
        c_high=float(np.clip(max(c_high, c), 1e-6, 1.0)),
        rows=int(rows[best]),
        labeled=int(labeled[best]),
    )


def estimate_c(
    pos_scores: np.ndarray, unl_scores: np.ndarray, method: str, quantile: float = 0.9
) -> float:
    """Estimate the labeling propensity c = P(s=1|y=1).

    Args:
        pos_scores: Out-of-sample scores of the labeled positives.
        unl_scores: Out-of-sample scores of the unlabeled rows (used by
            ``"top"`` only).
        method: ``"top"`` (largest labeled share of a top region of the
            ranking), or an Elkan-Noto estimator on calibrated scores
            ``P(s=1|x)``: ``"e1"`` (mean over the labeled positives), ``"e3"``
            (maximum) or ``"quantile"``.
        quantile: Quantile level for ``method="quantile"``.

    Returns:
        The estimated propensity, clipped to ``(0, 1]``.
    """
    if len(pos_scores) == 0:
        raise ValueError("Cannot estimate c without labeled positives")
    if method == "top":
        return top_region(pos_scores, unl_scores).c
    if method == "e1":
        c = float(np.mean(pos_scores))
    elif method == "e3":
        c = float(np.max(pos_scores))
    else:  # quantile
        c = float(np.quantile(pos_scores, quantile))
    return float(np.clip(c, 1e-6, 1.0))
