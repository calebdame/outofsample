"""Quantile bins that give repeated values a bin of their own."""

from __future__ import annotations

import numpy as np


def quantile_cuts(values: np.ndarray, bins: int) -> np.ndarray:
    """Cut points of the quantile bins of ``values``.

    A value that fills a whole quantile bin (e.g. the zeros of a
    zero-inflated column) gets a bin that holds nothing else, and so does
    every value of a column with at most ``bins`` distinct ones. Plain
    quantile edges would merge such a value with its neighbours, or leave a
    single bin.

    Args:
        values: Values without NaN.
        bins: Number of quantile bins.

    Returns:
        Sorted cut points for ``assign_bins``. The outer bins are open-ended.
    """
    distinct = np.unique(values)
    if len(distinct) <= bins:
        cuts, own_bin = distinct, distinct
    else:
        edges = np.quantile(values, np.linspace(0, 1, bins + 1))
        edge_values, counts = np.unique(edges, return_counts=True)
        cuts, own_bin = edges[1:-1], edge_values[counts > 1]
    return np.unique(np.concatenate([cuts, own_bin, np.nextafter(own_bin, np.inf)]))


def assign_bins(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Bin number of every value; a cut point belongs to the bin above it."""
    return np.searchsorted(cuts, values, side="right")


def occupied_cuts(values: np.ndarray, bins: int) -> np.ndarray:
    """``quantile_cuts`` without the bins that none of ``values`` falls into."""
    cuts = quantile_cuts(values, bins)
    occupied = np.unique(assign_bins(values, cuts))
    return cuts[occupied[1:] - 1]
