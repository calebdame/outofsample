"""Recognize rows by their content when there is no ID.

A fingerprint is a 64-bit hash of a row's values. Equal values give equal
fingerprints whatever container or type they arrive in: a DataFrame, a NumPy
array, a list, integers stored as floats, float32, or numbers that went
through a CSV file with all their digits. To allow for the last two, numbers
with decimals are rounded to float32 first. This is a grid, not a tolerance: a
number that was rounded in base 10 can land on the next grid point, so a
rounded export does not match. ``look_alikes`` finds such rows for a warning.
"""

from __future__ import annotations

import datetime
import numbers
from typing import Any

import numpy as np
import pandas as pd

_MULTIPLIER_1 = np.uint64(0xFF51AFD7ED558CCD)
_MULTIPLIER_2 = np.uint64(0xC4CEB9FE1A85EC53)
_SHIFT = np.uint64(33)
_MISSING = np.uint64(0x9E3779B97F4A7C15)
_SEED = np.uint64(0x243F6A8885A308D3)
# Mantissa bits: float64 has 52 of them
_FLOAT32 = 23
#: Precisions that ``look_alikes`` tries: about 2, 4 and 5 digits
_COARSE = (8, 12, 16)
#: Largest share of training rows that may look like another training row
_MAX_ALIKE = 0.001
_CHUNK = 1 << 14


def content_ids(columns: list[Any], n_rows: int, precision: int = _FLOAT32) -> np.ndarray:
    """Fingerprint of every row.

    Args:
        columns: Columns (Series or arrays) that make up the content of a
            row. Their order counts, their names do not.
        n_rows: Number of rows.
        precision: Mantissa bits kept of numbers with decimals.

    Returns:
        ``int64`` array, equal for rows with equal values.
    """
    result = np.full(n_rows, _SEED, dtype=np.uint64)
    for column in columns:
        bits = _column_bits(column, precision)
        # Chunks that fit into the processor cache
        for start in range(0, n_rows, _CHUNK):
            out = result[start : start + _CHUNK]
            out ^= bits[start : start + _CHUNK]
            out *= _MULTIPLIER_1
            out ^= out >> _SHIFT
            out *= _MULTIPLIER_2
            out ^= out >> _SHIFT
    return result.view(np.int64)


def look_alikes(columns: list[Any], ids: np.ndarray) -> dict[str, Any] | None:
    """Coarse fingerprints that tell a rounded copy of a training row from a new row.

    Takes the coarsest precision at which different training rows still look
    different, so that a new row seldom looks like a training row by chance.

    Args:
        columns: Columns of the training rows, as for ``content_ids``.
        ids: Their fingerprints.

    Returns:
        ``precision``, ``keys`` (sorted coarse fingerprints) and ``chance``
        (share of new rows that may look like a training row), or None if the
        rows have no decimals or are too alike.
    """
    first = np.unique(ids, return_index=True)[1]
    for precision in _COARSE:
        coarse = content_ids(columns, len(ids), precision)
        if np.array_equal(coarse, ids):
            return None
        keys, counts = np.unique(coarse[first], return_counts=True)
        alike = counts[counts > 1].sum() / len(first)
        if alike <= _MAX_ALIKE:
            return {
                "precision": precision,
                "keys": keys,
                "chance": float(alike + 1 / len(first)),
            }
    return None


def _column_bits(column: Any, precision: int) -> np.ndarray:
    """One 64-bit pattern per value, equal for equal values."""
    series = column if isinstance(column, pd.Series) else pd.Series(column)
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        table = np.append(_column_bits(pd.Series(series.cat.categories), precision), _MISSING)
        return table[codes]
    if isinstance(dtype, pd.SparseDtype):
        series = pd.Series(np.asarray(series.array))
        dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
        dtype = series.dtype
    if dtype.kind in "mM":
        unit = "datetime64[us]" if dtype.kind == "M" else "timedelta64[us]"
        bits = series.to_numpy().astype(unit).astype(np.int64).astype(np.uint64)
        return np.where(series.isna(), _MISSING, bits)
    if pd.api.types.is_numeric_dtype(dtype):  # bool included
        if dtype.kind in "iub" and isinstance(dtype, np.dtype):
            return series.to_numpy().astype(np.uint64)
        if dtype.kind in "iub" and not series.isna().any():
            return series.to_numpy(dtype=np.int64).astype(np.uint64)
        return _number_bits(series.to_numpy(dtype=np.float64, na_value=np.nan), precision)
    return _object_bits(series.to_numpy(dtype=object), precision)


def _number_bits(values: np.ndarray, precision: int) -> np.ndarray:
    """Integers exactly, other numbers rounded to ``precision`` mantissa bits."""
    dropped = 52 - precision
    half, low_bits = np.uint64(1 << (dropped - 1)), np.uint64((1 << dropped) - 1)
    bits: np.ndarray = (values.copy().view(np.uint64) + half) & ~low_bits
    with np.errstate(invalid="ignore"):
        whole = np.floor(values) == values
        rounded = np.where(whole, values, bits.view(np.float64))
        # 4.99999999999 is 5 in float32, so it counts as the integer 5
        whole = (np.floor(rounded) == rounded) & (np.abs(rounded) < 2.0**63)
        as_int = np.where(whole, rounded, 0).astype(np.int64)
    bits = np.where(whole, as_int.view(np.uint64), bits)
    return np.where(np.isnan(values), _MISSING, bits)


def _object_bits(values: np.ndarray, precision: int) -> np.ndarray:
    """Values of a column without a common type, e.g. from a mixed array."""
    bits = np.empty(len(values), dtype=np.uint64)
    missing = np.asarray(pd.isna(values), dtype=bool)
    bits[missing] = _MISSING
    if pd.api.types.infer_dtype(values, skipna=True) == "string":
        kinds: np.ndarray = np.full(len(values), "s")
    else:
        kinds = np.array([_kind(type(v)) for v in values], dtype="U1")
    for kind in set(kinds[~missing].tolist()):
        rows = np.flatnonzero((kinds == kind) & ~missing)
        part = values[rows]
        if kind == "n":
            bits[rows] = _number_bits(part.astype(np.float64), precision)
        elif kind == "t":
            aware = any(getattr(v, "tzinfo", None) is not None for v in part)
            bits[rows] = _column_bits(
                pd.Series(pd.to_datetime(part.tolist(), utc=aware)), precision
            )
        else:
            if kind == "o":
                part = np.array([f"{type(v).__name__}:{v!r}" for v in part], dtype=object)
            bits[rows] = pd.util.hash_array(part, categorize=False)
    return bits


def _kind(cls: type) -> str:
    if issubclass(cls, str):
        return "s"
    if issubclass(cls, (numbers.Real, np.bool_)):
        return "n"
    if issubclass(cls, (datetime.date, np.datetime64)):
        return "t"
    return "o"
