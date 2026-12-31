"""ID normalization and ID-to-fold lookup shared by every wrapper.

Fold routing looks prediction IDs up in a dict keyed by training IDs, so a
training ID and the same ID at predict time must compare and hash equal
whatever container, unit or type they arrive in. numpy and pandas do not
provide that for temporal values: ``datetime64[ns]`` becomes an ``int`` in
``tolist()``, ``datetime64[D]`` a ``date``, and neither matches the numpy
scalar. ``id_keys`` is the only place where IDs are turned into dict keys and
``route_ids`` the only place where they are looked up.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable
from itertools import repeat
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.model_selection import KFold

from ._polars import to_numpy

_TEMPORAL_TYPES = (datetime.date, datetime.timedelta, np.datetime64, np.timedelta64)


def as_id_array(ids: Any) -> np.ndarray:
    """1-D array of IDs, without the lossy coercions of ``np.asarray``.

    ``np.asarray`` decodes ``bytes`` mixed with ``str``, turns large Python
    ints into floats and stacks tuples into a 2-D array. Such lists are kept
    as object arrays instead.

    Args:
        ids: Array-like of IDs.

    Returns:
        Array of IDs in their original type.
    """
    ids = to_numpy(ids)
    arr = np.asarray(ids)
    if isinstance(ids, (list, tuple)):
        types = set(map(type, ids))
        lossy = (
            (arr.ndim > 1 and types == {tuple})
            or (arr.dtype.kind in "US" and bytes in types and len(types) > 1)
            or (arr.dtype.kind == "f" and types == {int})
        )
        if lossy:
            arr = np.empty(len(ids), dtype=object)
            arr[:] = ids
    return arr


def id_keys(ids: Any) -> list[Any]:
    """Convert IDs to the dict keys used for routing.

    Equal IDs give equal keys regardless of their container, numpy unit or
    Python type:

    - Dates and datetimes (``datetime64`` of any unit, ``date``,
      ``datetime``, ``Timestamp``) become ``datetime.datetime``; a ``date``
      is midnight of that day. Time-zone-aware values are converted to UTC.
      Values with a sub-microsecond part stay ``pandas.Timestamp``.
    - Durations become ``datetime.timedelta`` (``pandas.Timedelta`` when
      they have a sub-microsecond part).
    - Everything else keeps its Python value (``1 == 1.0 == np.int64(1)``).

    Args:
        ids: 1-D array-like of IDs.

    Returns:
        List of hashable keys, in the order of ``ids``.
    """
    arr = as_id_array(ids)
    if arr.dtype.kind in "mM":
        return _temporal_array_keys(arr)
    keys = arr.tolist()
    if arr.dtype.kind == "O" and any(issubclass(t, _TEMPORAL_TYPES) for t in set(map(type, keys))):
        return [_temporal_key(k) if isinstance(k, _TEMPORAL_TYPES) else k for k in keys]
    return keys


def _temporal_array_keys(arr: np.ndarray) -> list[Any]:
    """Keys of a ``datetime64`` or ``timedelta64`` array."""
    is_datetime = arr.dtype.kind == "M"
    micro = arr.astype("datetime64[us]" if is_datetime else "timedelta64[us]")
    keys = micro.tolist()
    exact = (micro.astype(arr.dtype) == arr) | np.isnat(arr)
    to_pandas: Any = pd.Timestamp if is_datetime else pd.Timedelta
    for i in np.flatnonzero(~exact):
        keys[i] = to_pandas(arr[i])
    if int in set(map(type, keys)):
        raise ValueError("Datetime IDs outside the years 1 to 9999 are not supported")
    return keys


def _temporal_key(value: Any) -> Any:
    """Key of a single temporal value (see ``id_keys``)."""
    if value is pd.NaT:
        return None
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return _temporal_array_keys(np.asarray([value]))[0]
    if isinstance(value, pd.Timedelta):
        return value if value.nanoseconds else value.to_pytimedelta()
    if isinstance(value, datetime.timedelta):
        return value
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.timezone.utc)
        if isinstance(value, pd.Timestamp):
            return value if value.nanosecond else value.to_pydatetime()
        return value
    return datetime.datetime(value.year, value.month, value.day)


def has_duplicate_ids(ids: np.ndarray) -> bool:
    """True if two rows share an ID (compared like the routing keys)."""
    if ids.dtype.kind in "biuf":
        return len(np.unique(ids)) != len(ids)
    if ids.dtype.kind in "US":
        ids = ids.astype(object)  # hashing strings is faster than sorting them
    return len(set(id_keys(ids))) != len(ids)


def unit_codes(ids: Any, groups: Any | None = None) -> np.ndarray:
    """Number the units that must stay together: rows linked by an ID or a group.

    Rows belong to the same unit when they share an ID or a group, directly
    or through other rows. Missing groups link nothing.

    Args:
        ids: 1-D array of IDs.
        groups: 1-D array of groups, or None.

    Returns:
        Integer unit of every row, numbered by first appearance.
    """
    id_codes, _ = pd.factorize(_object_array(id_keys(ids)))
    if groups is None:
        return _renumber(id_codes)
    group_codes, _ = pd.factorize(_object_array(id_keys(groups)))
    n = len(id_codes)
    n_ids = int(id_codes.max(initial=-1)) + 1
    linked = np.flatnonzero((group_codes >= 0) & (id_codes >= 0))
    # Bipartite graph: ID nodes first, then group nodes
    edges = sparse.coo_matrix(
        (np.ones(len(linked)), (id_codes[linked], n_ids + group_codes[linked])),
        shape=(n_ids + n, n_ids + n),
    )
    component = csgraph.connected_components(edges, directed=False)[1]
    units = np.where(id_codes >= 0, component[id_codes], component[n_ids + group_codes])
    return _renumber(units)


def _renumber(codes: np.ndarray) -> np.ndarray:
    """Codes by first appearance; every negative code becomes a unit of its own."""
    missing = codes < 0
    codes = np.where(missing, codes.max(initial=0) + 1 + np.arange(len(codes)), codes)
    return pd.factorize(codes)[0]


def subfold_splits(
    units: np.ndarray, n_splits: int, rng: np.random.RandomState
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Shuffled K-fold splits that keep every unit in one part.

    Args:
        units: Unit of every row (see ``unit_codes``).
        n_splits: Number of parts.
        rng: Random state, only advanced when a split is made.

    Returns:
        ``(train_idx, test_idx)`` pairs of row positions, or None when there
        are fewer units than parts.
    """
    codes, uniques = pd.factorize(units)
    if len(uniques) < n_splits:
        return None
    splits = KFold(n_splits=n_splits, shuffle=True, random_state=rng).split(uniques)
    if len(uniques) == len(units):
        return list(splits)
    return [
        (np.flatnonzero(np.isin(codes, train)), np.flatnonzero(np.isin(codes, test)))
        for train, test in splits
    ]


def split_units(units: Any, splits: Iterable[tuple[np.ndarray, np.ndarray]]) -> set[Any]:
    """IDs or groups that have rows on both sides of some fold.

    Args:
        units: 1-D array with the ID or group of every row.
        splits: ``(train_idx, oos_idx)`` pairs.

    Returns:
        Keys (see ``id_keys``) that some fold both trains on and holds out.
        Missing values never match each other and are ignored.
    """
    codes, uniques = pd.factorize(_object_array(id_keys(units)))
    leaked: set[int] = set()
    for train_idx, oos_idx in splits:
        shared = np.intersect1d(codes[train_idx], codes[oos_idx])
        leaked.update(shared[shared >= 0].tolist())
    return {uniques[code] for code in leaked}


def ids_as_groups(ids: np.ndarray) -> np.ndarray:
    """IDs in a form scikit-learn's group splitters can sort and compare."""
    if ids.dtype.kind != "O":
        return ids
    groups = np.empty(len(ids), dtype=object)
    groups[:] = id_keys(ids)
    return groups


def route_ids(id_to_fold: dict[Any, int], ids: Any) -> np.ndarray:
    """Fold that held each ID out during training.

    Args:
        id_to_fold: Mapping from routing key (see ``id_keys``) to fold.
        ids: 1-D array-like of IDs.

    Returns:
        ``int64`` array with the fold of every ID, ``-1`` for unseen IDs.
    """
    keys = id_keys(ids)
    return np.fromiter(map(id_to_fold.get, keys, repeat(-1)), dtype=np.int64, count=len(keys))


# ----------------------------------------------------------------------
# State written by outofsample <= 1.1.0
# ----------------------------------------------------------------------


def migrate_id_map(mapping: dict[Any, Any], kind: str | None = None) -> dict[Any, Any]:
    """Re-key an ID mapping built by an earlier version with ``id_keys``.

    Up to 1.1.0, ``datetime64[ns]`` IDs were stored as integers (nanoseconds
    since the epoch), other units as ``date`` or ``datetime`` and sub-fold
    maps with numpy scalars. Mappings that are already normalized are
    returned unchanged.

    Args:
        mapping: Dict keyed by ID.
        kind: Recorded ``id_kind`` of the training IDs, which tells integer
            IDs from integer timestamps.

    Returns:
        A mapping with normalized keys.
    """
    types = set(map(type, mapping))
    unit = {"datetime": "datetime64[ns]", "timedelta": "timedelta64[ns]"}.get(kind or "")
    if unit is not None and types == {int}:
        keys = id_keys(np.fromiter(mapping, dtype=np.int64, count=len(mapping)).astype(unit))
    elif any(issubclass(t, _TEMPORAL_TYPES) for t in types):
        keys = id_keys(_object_array(mapping))
    else:
        return mapping
    return dict(zip(keys, mapping.values(), strict=True))


def _object_array(values: Iterable[Any]) -> np.ndarray:
    items = list(values)
    arr = np.empty(len(items), dtype=object)
    arr[:] = items
    return arr


def migrate_fitted_state(estimator: Any) -> None:
    """Normalize the ID mappings of an unpickled or loaded wrapper in place."""
    from ._validation import id_kind

    state = vars(estimator)
    kind = state.get("_id_kind_")
    for name in ("id_to_fold_", "group_to_fold_", "_id_to_subfold_", "_bag_id_to_row_"):
        mapping = state.get(name)
        if not mapping:
            continue
        # The recorded kind describes the IDs, not the groups
        migrated = migrate_id_map(mapping, None if name == "group_to_fold_" else kind)
        state[name] = migrated
        if name == "_id_to_subfold_" and isinstance(next(iter(migrated.values())), (tuple, list)):
            # (fold, sub_fold) pairs
            n_sub = 1 + max(sub for _fold, sub in migrated.values())
            state["_n_sub_"] = n_sub
            state[name] = {key: fold * n_sub + sub for key, (fold, sub) in migrated.items()}
        if name in ("id_to_fold_", "_bag_id_to_row_"):
            state["_id_kind_"] = id_kind(_object_array(migrated))


def migrate_pipeline_state(pipeline: Any) -> None:
    """Restore the time zone that 1.1.0 pipelines dropped after their first step.

    Those pipelines passed time-zone-aware IDs on as naive UTC datetimes, so
    only the first step was fitted on aware IDs.
    """
    steps = [step for _name, step in vars(pipeline).get("transformers_", [])]
    aware = "timezone-aware datetime"
    if not steps or getattr(steps[0], "_id_kind_", None) != aware:
        return
    for step in [*steps[1:], vars(pipeline).get("final_estimator_")]:
        for part in [step, *vars(step).values()] if step is not None else []:
            state = getattr(part, "__dict__", {})
            for name in ("id_to_fold_", "_id_to_subfold_"):
                mapping = state.get(name)
                if mapping and all(
                    isinstance(key, datetime.datetime) and key.tzinfo is None for key in mapping
                ):
                    state[name] = {
                        key.replace(tzinfo=datetime.timezone.utc): value
                        for key, value in mapping.items()
                    }
                    if "_id_kind_" in state:
                        state["_id_kind_"] = aware
