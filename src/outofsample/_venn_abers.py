"""Venn-ABERS calibration: isotonic regression with the test point added.

For a fixed calibration set, p0 and p1 depend on the test score only through
its position among the calibration scores, and do not decrease in it. They
are therefore step functions, which ``venn_abers_table`` evaluates once at
fit time and ``venn_abers_interval`` looks up.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def venn_abers_table(
    scores: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """p0 and p1 as step functions of the test score.

    Instead of refitting an isotonic regression per test score, the values
    are read off the cumulative sum diagram (CSD) of the calibration data
    (Vovk, Petej & Fedorova, 2015): the isotonic value at the added point is
    the slope of the bridge between the lower convex hull of the CSD prefix
    left of it and the hull of the suffix right of it, shifted by the added
    point: ``max_p min_q slope(p, q + (1, label))``. Both hull families are
    built once, and binary lifting finds the bridge. Calibration ties are
    pooled like in ``IsotonicRegression``, so the result matches the
    definition by refitting up to rounding.

    A bisection over the positions evaluates O(D log n) of them, D being the
    number of distinct steps. Only the scores next to a step are kept.

    Args:
        scores: Sorted calibration scores.
        labels: Their binary labels.
        sample_weight: Sample weights, or None.

    Returns:
        Dict with the kept scores ``"xs"`` and the values ``"p0"`` and
        ``"p1"`` at ``2 * len(xs) + 1`` positions: before, at and after each.
    """
    xs, weights, sums = _pool_ties(scores, labels, sample_weight)
    m = len(xs)
    if m == 0:
        return {"xs": xs, "p0": np.zeros(1), "p1": np.ones(1)}
    cum_w = np.concatenate([[0.0], np.cumsum(weights)])
    cum_y = np.concatenate([[0.0], np.cumsum(sums)])
    # Only locally convex points of the sum diagram can be interior hull
    # vertices; the sequential hull pass runs over those (plus both ends)
    slope = sums / weights
    cand = np.flatnonzero(np.concatenate([[True], slope[:-1] < slope[1:], [True]]))
    cw, cy = cum_w[cand], cum_y[cand]
    links = [_hull_links(cw, cy, reverse=r) for r in (False, True)]
    prv, nxt = (_jump_table(x.astype(np.int32)) for x in links)

    def tangent(
        pw: np.ndarray, py: np.ndarray, q0: np.ndarray, rw: np.ndarray, ry: np.ndarray, label: float
    ) -> np.ndarray:
        """Smallest slope from (pw, py) to the shifted suffix (point r and chain q0)."""

        def slope_to(q: np.ndarray) -> np.ndarray:
            return (cy[q] + label - py) / (cw[q] + 1.0 - pw)

        def improves(q: np.ndarray) -> np.ndarray:
            return slope_to(nxt[0][q]) < slope_to(q)

        q = q0
        move = improves(q)
        for jump in reversed(nxt):
            c = jump[q]
            q = np.where(move & improves(c), c, q)
        q = np.where(move, nxt[0][q], q)
        return np.minimum(slope_to(q), (ry + label - py) / (rw + 1.0 - pw))

    def bridge(left: np.ndarray, right: np.ndarray, label: float) -> np.ndarray:
        p = np.searchsorted(cand, left, side="right") - 1
        q0 = np.searchsorted(cand, right, side="left")
        rw, ry = cum_w[right], cum_y[right]
        own = tangent(cum_w[left], cum_y[left], q0, rw, ry, label)

        def reached(p: np.ndarray, i: Any) -> tuple[np.ndarray, np.ndarray]:
            t = tangent(cw[p], cy[p], q0[i], rw[i], ry[i], label)
            prev = prv[0][p]
            first = prev == p
            run = np.where(first, 1.0, cw[p] - cw[prev])
            edge = np.where(first, -np.inf, (cy[p] - cy[prev]) / run)
            return edge <= t, t

        ok, value = reached(p, slice(None))
        i = np.flatnonzero(~ok)
        if len(i):
            p = p[i]
            for jump in reversed(prv):
                c = jump[p]
                p = np.where(reached(c, i)[0], p, c)
            p = prv[0][p]
            value[i] = tangent(cw[p], cy[p], q0[i], rw[i], ry[i], label)
        return np.maximum(value, own)

    def evaluate(s: np.ndarray) -> np.ndarray:
        # state 2g: between blocks g-1 and g; state 2b+1: tied with block b
        left = s >> 1
        right = left + (s & 1)
        a, b = bridge(left, right, 0.0), bridge(left, right, 1.0)
        return np.stack([np.minimum(a, b), np.maximum(a, b)])

    last = 2 * m
    s = np.unique(np.linspace(0, last, min(last + 1, 257)).astype(np.int64))
    v = evaluate(s)
    while True:
        split = np.flatnonzero((np.diff(s) > 1) & (np.diff(v, axis=1) != 0).any(axis=0))
        if not len(split):
            break
        mid = (s[split] + s[split + 1]) >> 1
        vm = evaluate(mid)
        s = np.insert(s, split + 1, mid)
        v = np.insert(v, split + 1, vm, axis=1)
    # a step lies between adjacent states s, s+1; keep the block it touches
    steps = s[1:][(np.diff(v, axis=1) != 0).any(axis=0)]
    keep = np.unique((steps - 1) >> 1)
    states = np.empty(2 * len(keep) + 1, dtype=np.int64)
    states[0] = 0
    states[1::2] = 2 * keep + 1
    states[2::2] = 2 * keep + 2
    at = np.searchsorted(s, states, side="right") - 1  # constant between evaluated states
    return {"xs": xs[keep], "p0": v[0, at], "p1": v[1, at]}


def _look_up(table: dict[str, np.ndarray], p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read p0 and p1 of each score from the table."""
    xs = table["xs"]
    pos = np.searchsorted(xs, p, side="left")
    padded = np.concatenate([[-np.inf], xs, [np.inf]])
    tie_prev = (p - padded[pos]) < _VA_TIE_EPS
    tie_next = (padded[pos + 1] - p) < _VA_TIE_EPS
    state = 2 * pos + np.where(tie_prev, -1, np.where(tie_next, 1, 0))
    return table["p0"][state], table["p1"][state]


def venn_abers_interval(
    calibrator: tuple[str, Any], p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Venn-ABERS probability interval [p0, p1] for each test score.

    For a test score t, ``p0`` (``p1``) is the value at t of the isotonic
    regression fitted on the calibration pairs plus (t, 0) (plus (t, 1)).
    The pair brackets the calibrated probability without a symmetry
    assumption.

    Args:
        calibrator: ``("venn-abers", table)`` with the result of
            ``venn_abers_table``, or, as saved by outofsample <= 1.1.0,
            ``("venn-abers", (sorted_scores, sorted_labels))``.
        p: 1D array of raw probabilities to calibrate.

    Returns:
        Tuple ``(p0, p1)`` of arrays aligned with ``p``.
    """
    _method, data = calibrator
    if not isinstance(data, dict):
        data = venn_abers_table(*(np.asarray(part, dtype=float) for part in data))
    return _look_up(data, np.asarray(p, dtype=float))


# IsotonicRegression treats X values closer than this as ties
_VA_TIE_EPS = float(np.finfo(np.float64).resolution)


def _pool_ties(
    scores: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool sorted scores into tie blocks: (block score, weight, label sum)."""
    n = len(scores)
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    gaps = np.diff(scores)
    if np.all((gaps == 0) | (gaps >= _VA_TIE_EPS)):  # exact ties only
        start_idx = np.flatnonzero(np.concatenate([[True], gaps != 0]))
    else:
        # Run starts depend on the first score of the current run, so this is
        # a sequential scan
        starts = [0]
        current = scores[0]
        for j, x in enumerate(scores.tolist()):
            if x - current >= _VA_TIE_EPS:
                starts.append(j)
                current = x
        start_idx = np.asarray(starts, dtype=np.intp)
    if sample_weight is not None:
        weights = np.add.reduceat(sample_weight, start_idx)
        return scores[start_idx], weights, np.add.reduceat(labels * sample_weight, start_idx)
    weights = np.diff(np.append(start_idx, n)).astype(float)
    return scores[start_idx], weights, np.add.reduceat(labels, start_idx)


def _hull_links(cum_w: np.ndarray, cum_y: np.ndarray, *, reverse: bool) -> np.ndarray:
    """Lower convex hull links of every CSD prefix (or suffix).

    Built with one monotone-chain pass. Forward (``reverse=False``), the
    hull of the prefix ending at ``i`` is ``i, link[i], link[link[i]], ...``
    down to 0; reversed, the hull of the suffix starting at ``i`` is
    ``i, link[i], ...`` up to the last point. End points link to themselves.
    """
    n_points = len(cum_w)
    link = np.empty(n_points, dtype=np.intp)
    w, y = cum_w.tolist(), cum_y.tolist()
    stack: list[int] = []
    for i in range(n_points - 1, -1, -1) if reverse else range(n_points):
        while len(stack) >= 2:
            b, c = stack[-1], stack[-2]
            # x order is (lo, b, hi); drop b unless strictly below lo -> hi
            lo, hi = (i, c) if reverse else (c, i)
            if (w[b] - w[lo]) * (y[hi] - y[lo]) - (y[b] - y[lo]) * (w[hi] - w[lo]) <= 0:
                stack.pop()
            else:
                break
        link[i] = stack[-1] if stack else i
        stack.append(i)
    return link


def _jump_table(link: np.ndarray) -> list[np.ndarray]:
    """Binary-lifting table: ``table[k][i]`` follows ``link`` 2**k times from i."""
    table = [link]
    while (1 << len(table)) < len(link):
        table.append(table[-1][table[-1]])
    return table
