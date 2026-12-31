"""Incremental refresh of fitted OOS wrappers.

``refresh`` adds new rows and IDs to a fitted ``OOSClassifier``,
``OOSRegressor`` or ``OOSTransformer`` without retraining every fold
model, while keeping the out-of-sample guarantee: a row is only ever
routed to a fold model that never trained on its ID (or group).

Two pieces of state recorded at ``fit`` make this possible without
caching the training data:

- A fingerprint (order-independent digest of per-row hashes) of the exact
  training set of every fold model and of the general model. Comparing it
  with the fingerprint of the rows a model *should* be trained on after the
  refresh tells which models are stale, so unchanged models are skipped.
- ``_oos_complete_``: whether every training row was held out exactly once
  without leaking duplicate IDs across folds. Refresh relies on the general
  model having been trained only on rows whose IDs are routed to a fold.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from ._new_rows import averages
from ._parallel import run_tasks
from ._routing import id_keys
from ._rows import predict_rows, record_look_alikes
from ._validation import (
    slice_fit_params,
    training_id_kind,
    validate_target,
)

_MIX = np.uint64(0x9E3779B97F4A7C15)
STRATEGIES = ("append", "assign")


# ----------------------------------------------------------------------
# Fingerprints and deterministic fold assignment
# ----------------------------------------------------------------------


def row_fingerprints(
    X_features: pd.DataFrame,
    ids: np.ndarray,
    groups: np.ndarray | None,
    y: np.ndarray | None,
    fit_params: dict[str, Any],
) -> np.ndarray | None:
    """Hash each training row (features, ID, group, target, per-sample params).

    Uses pandas' keyed (process-independent) row hashing, so fingerprints
    are stable across processes and survive ``save_model``/``load_model``.

    Args:
        X_features: Feature matrix (ID and group columns removed).
        ids: Row IDs.
        groups: Group labels, or None.
        y: Target array (1-D or 2-D), or None for unsupervised transformers.
        fit_params: Fit parameters; per-sample arrays are included.

    Returns:
        ``uint64`` array with one hash per row, or None when some value
        cannot be hashed (every model is then treated as changed).
    """
    n = len(X_features)
    try:
        h = pd.util.hash_pandas_object(X_features, index=False).to_numpy(dtype=np.uint64)
        parts: list[np.ndarray] = [np.asarray(ids)]
        if groups is not None:
            parts.append(np.asarray(groups))
        if y is not None:
            y_arr = np.asarray(y)
            parts.extend([y_arr] if y_arr.ndim == 1 else list(y_arr.T))
        for value in fit_params.values():
            if isinstance(value, (np.ndarray, pd.Series, list, tuple)) and len(value) == n:
                arr = np.asarray(value)
                parts.extend([arr] if arr.ndim == 1 else list(arr.reshape(n, -1).T))
        for part in parts:
            ph = pd.util.hash_array(np.asarray(part).ravel()).astype(np.uint64)
            h = (h * _MIX) ^ ph
        return h
    except Exception:
        return None


def set_digest(hashes: np.ndarray | None, rows: np.ndarray) -> str | None:
    """Order-independent digest of the multiset of row hashes at ``rows``."""
    if hashes is None:
        return None
    selected = np.sort(hashes[rows])
    return hashlib.blake2b(selected.tobytes(), digest_size=16).hexdigest()


def _canonical_key(value: Any) -> str:
    """Encode an ID/group value so equal dict keys encode identically."""
    if isinstance(value, (bool, np.bool_)):
        return f"i:{int(value)}"
    if isinstance(value, (int, np.integer)):
        return f"i:{int(value)}"
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f"i:{int(f)}" if f.is_integer() else f"f:{f!r}"
    if isinstance(value, str):
        return f"s:{value}"
    if isinstance(value, (datetime.datetime, datetime.date, np.datetime64, pd.Timestamp)):
        return f"d:{pd.Timestamp(value).isoformat()}"
    if isinstance(value, (datetime.timedelta, np.timedelta64)):
        return f"t:{pd.Timedelta(value).value}"
    return f"o:{type(value).__name__}:{value!r}"


def stable_uniforms(ids: Any, seed: int) -> np.ndarray:
    """One uniform draw in [0, 1) per ID, the same in every call and process.

    Args:
        ids: 1-D array of IDs.
        seed: Non-negative integer below ``2**63``.

    Returns:
        Array of draws, equal for equal IDs.
    """
    keys = np.array([_canonical_key(key) for key in id_keys(ids)], dtype=object)
    hashes = pd.util.hash_array(keys, hash_key=f"{seed:016x}", categorize=False)
    return (hashes >> np.uint64(11)) * 2.0**-53


def stable_fold(value: Any, n_folds: int) -> int:
    """Deterministic fold for a new ID or group.

    Independent of Python's per-process hash randomization and of
    ``random_state``: the same ID always maps to the same fold for a given
    number of folds, in every process.

    Args:
        value: ID or group value.
        n_folds: Number of folds.

    Returns:
        Fold index in ``[0, n_folds)``.
    """
    digest = hashlib.blake2b(_canonical_key(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n_folds


# ----------------------------------------------------------------------
# State recorded at fit
# ----------------------------------------------------------------------


def group_fold_map(groups: np.ndarray, oos_index: list[np.ndarray]) -> dict[Any, int] | None:
    """Map each group to its held-out fold; None if a group spans folds."""
    mapping: dict[Any, int] = {}
    for fold, idx in enumerate(oos_index):
        for g in id_keys(groups[idx]):
            if mapping.setdefault(g, fold) != fold:
                return None
    return mapping


def record_refresh_state(
    est: Any,
    hashes: np.ndarray | None,
    train_indices: list[np.ndarray],
    n_samples: int,
    groups: np.ndarray | None,
    oos_complete: bool,
) -> None:
    """Store the fingerprints and maps ``refresh`` needs (called by ``fit``)."""
    est._train_digests_ = [set_digest(hashes, idx) for idx in train_indices]
    est._general_digest_ = set_digest(hashes, np.arange(n_samples))
    counts = np.bincount(np.concatenate(est.oos_index_), minlength=n_samples)
    est._oos_complete_ = bool(oos_complete and np.all(counts == 1))
    est.group_to_fold_ = (
        group_fold_map(groups, est.oos_index_)
        if groups is not None and est.group_col is not None
        else None
    )


# ----------------------------------------------------------------------
# refresh
# ----------------------------------------------------------------------


def _assign_folds(
    est: Any,
    id_list: list[Any],
    group_list: list[Any] | None,
    strategy: str,
    n_models: int,
) -> np.ndarray:
    """Fold of every refresh row; a known ID or group keeps its fold.

    The unit of assignment is the group (``group_col``) or the ID, so all
    rows of a unit share a fold. New units go to the new fold
    (``append``) or to ``stable_fold(unit)`` (``assign``).
    """
    id_map: dict[Any, int] = est.id_to_fold_
    if group_list is not None:
        unit_map = est.group_to_fold_
        if unit_map is None:
            raise ValueError(
                "refresh with group_col needs every group in a single fold, but the "
                "fitted folds split some groups. Call fit instead."
            )
        units = group_list
    else:
        unit_map = id_map
        units = id_list

    # Fold implied by known IDs inside each unit (group_col case)
    unit_fold: dict[Any, int] = {}
    for unit, id_ in zip(units, id_list, strict=True):
        fold = unit_map.get(unit)
        id_fold = id_map.get(id_)
        if id_fold is not None and fold is not None and id_fold != fold:
            raise ValueError(
                f"ID {id_!r} is routed to fold {id_fold} but its group {unit!r} to fold "
                f"{fold}; refresh cannot keep both. Call fit instead."
            )
        known = fold if fold is not None else id_fold
        if known is None:
            continue
        if unit_fold.setdefault(unit, known) != known:
            raise ValueError(
                f"Group {unit!r} contains IDs routed to different folds; refresh cannot "
                "keep them together. Call fit instead."
            )

    row_fold = np.empty(len(units), dtype=np.int64)
    for i, unit in enumerate(units):
        fold = unit_fold.get(unit)
        if fold is None:
            fold = n_models if strategy == "append" else stable_fold(unit, n_models)
            unit_fold[unit] = fold
        row_fold[i] = fold

    # An ID seen in several units must still resolve to a single fold
    seen: dict[Any, int] = {}
    for id_, fold in zip(id_list, row_fold.tolist(), strict=True):
        if seen.setdefault(id_, fold) != fold:
            raise ValueError(
                f"ID {id_!r} falls in several groups assigned to different folds. Call fit instead."
            )
    return row_fold


def refresh_impl(
    est: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None,
    strategy: str,
    fit_params: dict[str, Any],
) -> Any:
    """Shared implementation of ``refresh`` (see ``OOSClassifier.refresh``)."""
    check_is_fitted(est)
    # Refreshed on a copy, so that an error (e.g. a failing estimator) leaves
    # the model as it was. Fitted models are replaced, never changed in place
    work = object.__new__(type(est))
    vars(work).update(vars(est))
    for name in ("models_", "id_to_fold_", "group_to_fold_", "_train_digests_"):
        if getattr(est, name, None) is not None:
            setattr(work, name, copy.copy(getattr(est, name)))
    _refresh(work, X, y, ids=ids, strategy=strategy, fit_params=fit_params)
    vars(est).update(vars(work))
    return est


def _refresh(
    est: Any,
    X: Any,
    y: Any,
    *,
    ids: Any | None,
    strategy: str,
    fit_params: dict[str, Any],
) -> None:
    """Refresh ``est`` in place; a failure leaves it half updated."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if hasattr(est, "_time_plan_"):
        raise ValueError(
            "refresh does not support cv=TimeFolds(...): new rows move the time blocks. "
            "Call fit instead."
        )
    if not getattr(est, "_oos_complete_", False):
        raise ValueError(
            "refresh needs a model fitted with outofsample >= 1.1 whose folds held every "
            "training row out exactly once without splitting IDs across folds (models "
            "loaded from older files, or fitted with a partial or leaky custom splitter "
            "under strict=False, cannot be refreshed). Call fit instead."
        )

    average = averages(est)
    if average and strategy == "append":
        raise ValueError(
            "strategy='append' turns the general model into the model of the new fold, but "
            "new_rows='average' has none. Use strategy='assign'."
        )
    rows = predict_rows(est, X, ids)
    X_features, id_array, groups = rows
    if est.group_col is not None and groups is None:
        raise ValueError(f"group_col '{est.group_col}' not found in X.")
    supervised = y is not None
    y_arr = validate_target(y) if supervised else None
    n = len(X_features)
    if y_arr is not None and len(y_arr) != n:
        raise ValueError(f"X and y must have the same length, got {n} and {len(y_arr)}")

    # Same feature schema as fit
    if hasattr(est, "feature_names_in_"):
        if list(X_features.columns) != list(est.feature_names_in_):
            raise ValueError(
                "refresh needs the same feature columns, in the same order, as fit: "
                f"expected {list(est.feature_names_in_)}, got {list(X_features.columns)}"
            )
    elif X_features.shape[1] != est.n_features_in_:
        raise ValueError(
            f"X has {X_features.shape[1]} features, but the model was fitted with "
            f"{est.n_features_in_}"
        )

    training_id_kind(id_array, strict=est.strict)  # refuses mixed or missing IDs

    id_list = id_keys(id_array)
    group_list = id_keys(groups) if groups is not None else None
    n_models = len(est.models_)
    row_fold = _assign_folds(est, id_list, group_list, strategy, n_models)
    new_fold = strategy == "append" and bool(np.any(row_fold == n_models))
    n_total = n_models + int(new_fold)

    hashes = row_fingerprints(X_features, id_array, groups, y_arr, fit_params)
    all_rows = np.arange(n)
    general_digest = set_digest(hashes, all_rows)
    desired = [np.flatnonzero(row_fold != k) for k in range(n_total)]
    desired_digest = [set_digest(hashes, rows) for rows in desired]

    known_ids = est.id_to_fold_.keys()
    n_new_ids = len({i for i in id_list if i not in known_ids})
    if strategy == "assign":
        refit = [
            k
            for k in range(n_models)
            if desired_digest[k] is None or desired_digest[k] != est._train_digests_[k]
        ]
    else:
        refit = []
    general_refit = (
        new_fold or general_digest is None or general_digest != est._general_digest_ or bool(refit)
    )

    est.refresh_info_ = {
        "strategy": strategy,
        "n_rows": n,
        "n_new_ids": n_new_ids,
        "new_fold": n_models if new_fold else None,
        "refit_folds": refit,
        "general_refit": general_refit and not average,
    }
    if not general_refit:
        return  # nothing changed

    for k in refit:
        if len(desired[k]) == 0:
            raise ValueError(f"Fold {k} would have no training rows after the refresh.")

    # Training IDs of the previous general model (it becomes the new fold's model)
    old_oos_ids = getattr(est, "oos_ids_", None)
    old_train_ids = getattr(est, "train_ids_", None)
    old_general_train_ids = np.concatenate(old_oos_ids) if old_oos_ids else None

    if new_fold:
        est.models_.append(est.general_model_)
        est._train_digests_.append(est._general_digest_)

    def fit_model(rows: np.ndarray | None) -> Any:
        X_train, target, params = X_features, y_arr, fit_params
        if rows is not None:
            X_train = X_features.iloc[rows]
            target = None if y_arr is None else y_arr[rows]
            params = slice_fit_params(fit_params, n, rows)
        model = clone(est.estimator)
        if target is None:
            model.fit(X_train, **params)
        else:
            model.fit(X_train, target, **params)
        return model

    tasks = [partial(fit_model, desired[k]) for k in refit]
    if average:
        est.general_model_ = None  # would be outdated
    else:
        tasks.append(partial(fit_model, None))
    models = run_tasks(tasks, getattr(est, "n_jobs", None))
    if not average:
        est.general_model_ = models.pop()
    for k, model in zip(refit, models, strict=True):
        est.models_[k] = model
        est._train_digests_[k] = desired_digest[k]
    est._general_digest_ = general_digest

    # Routing maps: known IDs/groups keep their fold, new ones are added
    est.id_to_fold_.update(zip(id_list, row_fold.tolist(), strict=True))
    if group_list is not None:
        est.group_to_fold_.update(zip(group_list, row_fold.tolist(), strict=True))
    if supervised and hasattr(est, "classes_") and y_arr is not None:
        if y_arr.ndim == 1:
            est.classes_ = np.union1d(est.classes_, y_arr)
        else:
            est.classes_ = [
                np.union1d(old, new) for old, new in zip(est.classes_, y_arr.T, strict=True)
            ]

    # Fold bookkeeping now describes the refresh data
    fold_rows = [np.flatnonzero(row_fold == k) for k in range(n_total)]
    train_ids: list[Any] = []
    for k in range(n_total):
        stored = est._train_digests_[k]
        if stored is not None and stored == desired_digest[k]:
            train_ids.append(id_array[desired[k]])
        elif new_fold and k == n_models:
            train_ids.append(old_general_train_ids)
        elif old_train_ids is not None and k < len(old_train_ids):
            train_ids.append(old_train_ids[k])
        else:
            train_ids.append(None)
    est._row_labels_ = X_features.index.to_numpy()
    est.oos_index_ = fold_rows
    est.oos_ids_ = [id_array[rows] for rows in fold_rows]
    est.train_ids_ = train_ids

    if rows.by_content:
        record_look_alikes(est, rows)
    est._refresh_outputs(X_features, y_arr, fold_rows)


def refresh_unsupported(est: Any) -> None:
    """Raise for composite wrappers, whose state spans several OOS models."""
    raise NotImplementedError(
        f"{type(est).__name__} does not support refresh(): its calibrators, conformal "
        "scores or inner models are fitted on the out-of-sample predictions of all "
        "folds, so adding rows changes them all. Call fit on the full updated data. "
        "refresh() is available on OOSClassifier, OOSRegressor and OOSTransformer."
    )
