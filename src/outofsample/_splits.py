"""Cross-validation splitters used by the wrappers."""

from __future__ import annotations

import numbers
from collections.abc import Iterator
from typing import Any

import numpy as np


class _FixedSplitter:
    """CV splitter that yields pre-computed (train, test) index arrays.

    Used to give several models identical fold assignments, and for a ``cv``
    given as a list of splits.
    """

    def __init__(
        self, splits: list[tuple[np.ndarray, np.ndarray]], *, check_rows: bool = True
    ) -> None:
        self.splits = splits
        # Expected row count; None when the splits need not cover every row
        self._n_samples: int | None = None
        if check_rows:
            last_rows = (int(np.max(rows)) for split in splits for rows in split if len(rows))
            self._n_samples = max(last_rows, default=-1) + 1

    def split(
        self, X: Any = None, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield pre-computed splits, validating row count if X is provided."""
        if self._n_samples is not None and hasattr(X, "__len__") and len(X) != self._n_samples:
            raise ValueError(
                f"FixedSplitter expected {self._n_samples} samples but got {len(X)}. "
                "A pipeline step may have changed the number of rows."
            )
        yield from self.splits

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return len(self.splits)


def check_cv(cv: Any) -> Any:
    """Normalize the ``cv`` parameter.

    Args:
        cv: Number of folds, a splitter, or a list of
            ``(train_idx, test_idx)`` pairs.

    Returns:
        A Python int or an object with a ``split`` method.

    Raises:
        ValueError: For any other value, or fewer than two folds.
    """
    if isinstance(cv, numbers.Integral) and not isinstance(cv, bool):
        if cv < 2:
            raise ValueError(f"cv must be an int >= 2, a CV splitter or a list of splits, got {cv}")
        return int(cv)
    if hasattr(cv, "split") and not isinstance(cv, str):
        return cv
    if isinstance(cv, (str, bool)) or not hasattr(cv, "__iter__") or hasattr(cv, "__next__"):
        # A generator could be used once only, but cv is read more often
        raise ValueError(f"cv must be an int >= 2, a CV splitter or a list of splits, got {cv!r}")
    return _FixedSplitter([(_rows(train), _rows(test)) for train, test in cv], check_rows=False)


def _rows(index: Any) -> np.ndarray:
    """Row numbers from row numbers or a boolean mask."""
    index = np.asarray(index)
    return np.flatnonzero(index) if index.dtype.kind == "b" else index


def list_splits(splitter: Any, X: Any, y: Any, groups: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """All splits; ``groups`` is passed only when there are some.

    Splitters of other packages may not have a ``groups`` argument.
    """
    if groups is None:
        try:
            return list(splitter.split(X, y))
        except ValueError as err:
            if "groups" not in str(err):
                raise
            raise ValueError(
                f"cv={type(splitter).__name__} needs groups. Name the group column with "
                "group_col=..., and pass X with that column."
            ) from err
    return list(splitter.split(X, y, groups=groups))
