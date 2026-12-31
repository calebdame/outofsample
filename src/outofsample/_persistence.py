"""Model persistence — save and load fitted OOS models.

Provides ``save_model`` and ``load_model`` for serializing OOS models
to the local filesystem. Base wrappers (``OOSClassifier``,
``OOSRegressor``, ``OOSTransformer``) are stored as per-fold model files,
a general model, an npz id map, and JSON metadata. Composite wrappers
(``OOSCalibratedClassifier``, ``OOSConformalRegressor``, ``OOSPUClassifier``,
``OOSPipeline``) are stored recursively: each nests its inner OOS model(s)
in subdirectories using the base format, alongside a joblib state file for
the wrapper-specific fitted attributes. Stacking estimators
(``OOSStackingClassifier``, ``OOSStackingRegressor``) store their
parameters and fitted attributes in a single state file next to the
metadata.

Two serializers are supported. ``"joblib"`` (the default) pickles every
object, which can execute arbitrary code when an artifact is loaded.
``"skops"`` writes the same layout with ``skops.io`` instead: nothing is
unpickled, and object types that are not known to be safe must be
explicitly trusted at load time. ID maps, bag data and metadata use npz and
JSON in both formats.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import numbers
import platform
import re
import shutil
import tempfile
import warnings
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from ._removed import migrate_parameters
from ._routing import (
    id_keys,
    migrate_fitted_state,
    migrate_id_map,
    migrate_pipeline_state,
)
from ._rows import fitted_id_kind

# Wrapper-specific fitted attributes persisted for each composite type.
# Inner OOS models are stored recursively in subdirectories, not here.
_CALIBRATED_ATTRS = (
    "classes_",
    "n_features_in_",
    "feature_names_in_",
    "_calibration_mode_",
    "calibrators_",
    "general_calibrator_",
    "_fold_cal_data_",
    "_n_sub_",
    "_id_to_subfold_",
    "_group_to_subfold_",
    "best_calibration_method_",
)
_CONFORMAL_ATTRS = (
    "_mondrian_col_is_feature",
    "n_features_in_",
    "feature_names_in_",
    "quantiles_",
    "general_quantile_",
    "_conformal_mode_",
    "_asymmetric_",
    "_fold_quantile_data_",
    "_id_to_subfold_",
    "_group_to_subfold_",
    "_n_sub_",
    "_subfold_train_pos_",
    "conformal_scores_",
    "_score_fold_indices_",
    "mondrian_bin_edges_",
    "_mondrian_missing_bin_",
    "mondrian_categories_",
    "mondrian_quantiles_",
    "mondrian_general_quantiles_",
    "_row_bins_",
    "raw_abs_residuals_",
)
_PU_ATTRS = (
    "classes_",
    "n_features_in_",
    "feature_names_in_",
    "c_",
    "c_ci_",
    "prior_",
    "prior_ci_",
    "c_estimator_",
    "oos_scores_",
    "pu_validation_",
    "refine_history_",
    "flipped_ids_",
    "_pos_corrected_scores_",
    "_id_kind_",
    "_id_source_",
    "_bag_group_to_row_",
    "_bag_shift_",
)
_CQR_ATTRS = (
    "n_features_in_",
    "feature_names_in_",
    "lower_scores_",
    "upper_scores_",
    "conformal_scores_",
    "_score_fold_indices_",
    "quantiles_",
    "general_quantile_",
    "lower_quantiles_",
    "general_lower_quantile_",
    "upper_quantiles_",
    "general_upper_quantile_",
)
_CONFORMAL_CLASSIFIER_ATTRS = (
    "_own_mass_",
    "_draw_seed_",
    "classes_",
    "n_features_in_",
    "feature_names_in_",
    "conformal_scores_",
    "_score_labels_",
    "_score_fold_indices_",
    "quantiles_",
    "general_quantile_",
)

_THRESHOLD_ATTRS = (
    "classes_",
    "n_features_in_",
    "feature_names_in_",
    "_pos_label_",
    "_response_method_",
    "best_threshold_",
    "best_score_",
    "best_score_interval_",
    "best_threshold_interval_",
    "optimistic_score_",
    "constraint_score_",
    "thresholds_",
    "scores_",
    "n_unscored_",
)
_CONFORMAL_RESIDUAL_PREDICTORS = (
    "residual_predictor_",
    "residual_predictor_upper_",
    "residual_predictor_lower_",
)

SERIALIZERS = ("joblib", "skops")

_PICKLE_WARNING = (
    "A joblib file is a pickle: it cannot be inspected, and loading it can run any code. Load it "
    "without trusted= and format= only if you trust its source."
)

# Types trusted for skops artifacts without being listed by the caller, on
# top of the numpy / scipy / scikit-learn types skops trusts by default.
# Loading them never runs code beyond plain attribute restoration.
_AUTO_TRUSTED_TYPES = frozenset(
    {"datetime.date", "datetime.datetime", "datetime.time", "datetime.timedelta"}
)
_AUTO_TRUSTED_PREFIX = "outofsample."

# Files and directories save_model writes into an artifact directory
_ARTIFACT_NAME = re.compile(
    r"metadata\.json|bag_data\.npz|(id_map|group_map)\.npz"
    r"|(id_map|group_map|cv|random_state|scoring|time_plan|fold_\d+|general_model|state|bags|bag_ids|fold_chains)"
    r"\.(joblib|skops)"
    r"|inner|inner_upper|propensity|final|step_\d+|repeat_\d+|residual_predictor(_upper|_lower)?"
)

# Marker for dicts re-encoded as key/value sequences (skops only supports
# dict keys of type str, int, float, bool or None)
_DICT_MARKER = "__outofsample_dict__"


class _Store:
    """Write and read the per-object files of an artifact with one serializer.

    With ``"joblib"`` objects are pickled to ``<stem>.joblib`` exactly as in
    earlier releases. With ``"skops"`` they are written to ``<stem>.skops``
    with ``skops.io``; ``.joblib`` files are never opened, so a pickle placed
    in a skops artifact is not executed.
    """

    def __init__(self, serializer: str, trusted: Iterable[str] = ()) -> None:
        self.serializer = serializer
        self.trusted = frozenset(trusted)
        self.suffix = f".{serializer}"
        if serializer == "skops":
            _import_skops()

    def path(self, directory: Path, stem: str) -> Path:
        return directory / f"{stem}{self.suffix}"

    def exists(self, directory: Path, stem: str) -> bool:
        return self.path(directory, stem).exists()

    def dump(self, obj: Any, directory: Path, stem: str) -> None:
        """Write ``obj`` to ``<stem>.<serializer>``."""
        if self.serializer == "joblib":
            joblib.dump(obj, self.path(directory, stem))
        else:
            _import_skops().dump(_encode_for_skops(obj), self.path(directory, stem))

    def load(self, directory: Path, stem: str) -> Any:
        path = self.path(directory, stem)
        if self.serializer == "joblib":
            return joblib.load(path)
        sio = _import_skops()
        if not path.exists():
            raise FileNotFoundError(f"Missing skops artifact file: {path}")
        untrusted = sio.get_untrusted_types(file=path)
        missing = [t for t in untrusted if not _is_trusted(t, self.trusted)]
        if missing:
            raise UntrustedTypesError(
                f"{path} contains types that are not trusted: {missing}. "
                f"Pass them in load_model(..., trusted=...) if you trust them."
            )
        return _decode_from_skops(sio.load(path, trusted=untrusted))


def save_model(
    model: Any,
    path: str | Path,
    *,
    name: str | None = None,
    version: str | None = None,
    format: str = "joblib",
) -> Path:
    """Save a fitted OOS model to the local filesystem.

    Artifacts are written to ``path/name/version/``. Supports the base
    wrappers (``OOSClassifier``, ``OOSRegressor``, ``OOSTransformer``) and
    the composite wrappers (``OOSCalibratedClassifier``,
    ``OOSConformalRegressor``, ``OOSConformalQuantileRegressor``,
    ``OOSConformalClassifier``, ``OOSPUClassifier``, ``OOSPipeline``), which
    are stored recursively, and the stacking estimators.

    Args:
        model: A fitted OOS model.
        path: Base directory for saved artifacts.
        name: Sub-directory name. Defaults to the estimator class name
            (e.g., ``"LogisticRegression"``), or ``"OOSPipeline"`` for
            pipelines.
        version: Version sub-directory. Defaults to ``"v1"``.
        format: Serializer for estimators and wrapper state. ``"joblib"``
            (default) pickles them; loading a pickle can execute arbitrary
            code, so only load joblib artifacts from trusted sources.
            ``"skops"`` (requires the ``skops`` package) stores them without
            pickle; ``load_model`` then refuses object types that are not
            known to be safe unless they are passed in ``trusted``.

    Returns:
        Path to the directory where the model was saved.

    Raises:
        TypeError: If the model is not a supported OOS wrapper.
        ValueError: If the model has not been fitted or ``format`` is unknown.
        ImportError: If ``format="skops"`` and skops is not installed.
    """
    from ._pipeline import OOSPipeline

    if format not in SERIALIZERS:
        raise ValueError(f"format must be one of {SERIALIZERS}, got {format!r}")
    store = _Store(format)
    if name is None:
        if isinstance(model, OOSPipeline):
            name = "OOSPipeline"
        elif getattr(model, "estimator", None) is not None:
            name = type(model.estimator).__name__
        else:
            name = type(model).__name__
    if version is None:
        version = "v1"

    save_dir = Path(path) / name / version
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    # Written completely before the previous artifact is touched, so a failed
    # save leaves that one as it was
    with tempfile.TemporaryDirectory(prefix=".saving-", dir=save_dir.parent) as tmp:
        new_dir = Path(tmp) / "new"
        new_dir.mkdir()
        _save_any(model, new_dir, store)
        if save_dir.exists():
            _keep_other_files(save_dir, new_dir)
            old_dir = Path(tmp) / "old"
            save_dir.rename(old_dir)
            try:
                new_dir.rename(save_dir)
            except OSError:
                old_dir.rename(save_dir)
                raise
        else:
            new_dir.rename(save_dir)
    return save_dir


def _keep_other_files(old_dir: Path, new_dir: Path) -> None:
    """Copy files that ``save_model`` did not write (e.g. notes) to the new artifact."""
    for item in old_dir.iterdir():
        if _ARTIFACT_NAME.fullmatch(item.name) or (new_dir / item.name).exists():
            continue
        if item.is_dir():
            shutil.copytree(item, new_dir / item.name, symlinks=True)
        else:
            shutil.copy2(item, new_dir / item.name, follow_symlinks=False)


def load_model(
    path: str | Path,
    *,
    name: str | None = None,
    version: str | None = None,
    trusted: Iterable[str] | None = None,
    format: str | None = None,
) -> Any:
    """Load an OOS model from the local filesystem.

    Reconstructs a fitted model from saved artifacts, dispatching on the
    wrapper type recorded in metadata.json (composites load recursively).
    The loaded model can immediately predict without retraining, but OOS
    predictions from the original ``fit()`` are not available.

    The serializer is read from the artifact's metadata. A file from somebody
    else can say ``joblib``, so demand ``format="skops"`` for such files.

    Warning:
        Artifacts saved with ``format="joblib"`` (the default, and every
        artifact written before the ``format`` option existed) are
        deserialized with ``joblib.load``, which can execute arbitrary code
        embedded in the file. Only load them from trusted sources. Artifacts
        saved with ``format="skops"`` are loaded without pickle: every object
        type outside the skops defaults (numpy, scipy, scikit-learn) and this
        package's own types must be listed in ``trusted``, otherwise loading
        fails before any file is deserialized. Trust a type only if you trust
        its class not to misbehave when its attributes are restored.

    Args:
        path: Base directory containing saved artifacts.
        name: Sub-directory name (e.g., ``"LogisticRegression"``).
        version: Version sub-directory (e.g., ``"v1"``).
        trusted: Fully qualified type names (e.g.
            ``["xgboost.sklearn.XGBClassifier"]``) to accept when loading a
            skops artifact. The error raised for untrusted types lists the
            exact names. With ``trusted``, also an empty list, a joblib
            artifact is refused.
        format: ``"skops"`` or ``"joblib"`` to refuse an artifact of the other
            kind before anything is loaded. None accepts both, but only
            skops with ``trusted``.

    Returns:
        The fitted OOS model.

    Raises:
        FileNotFoundError: If no metadata.json is found.
        ValueError: If multiple models exist and name/version are ambiguous.
        UntrustedTypesError: If a skops artifact contains types that are
            neither trusted by default nor listed in ``trusted``.
        ValueError: If the artifact has another format than demanded.
    """
    if format not in (None, *SERIALIZERS):
        raise ValueError(f"format must be one of {SERIALIZERS} or None, got {format!r}")
    base = _resolve_artifact_dir(path, name, version)
    if isinstance(trusted, str):
        trusted = [trusted]
    serializer = _read_serializer(base)
    demanded = "skops" if format is None and trusted is not None else format
    if demanded not in (None, serializer):
        raise ValueError(
            f"The model at {base} was saved with format={serializer!r}, not {demanded!r}. "
            + (_PICKLE_WARNING if serializer == "joblib" else "")
        )
    store = _Store(serializer, trusted or ())
    if store.serializer == "skops":
        _check_trust(base, store.trusted)
    return _load_any(base, store)


def get_untrusted_types(
    path: str | Path,
    *,
    name: str | None = None,
    version: str | None = None,
) -> list[str]:
    """List the object types a skops artifact needs trusted before loading.

    Lets you review an artifact before calling ``load_model`` without
    deserializing anything. Types that skops trusts by default (numpy,
    scipy, scikit-learn) and this package's own types are not listed.

    Args:
        path: Base directory containing saved artifacts.
        name: Sub-directory name, as for ``load_model``.
        version: Version sub-directory, as for ``load_model``.

    Returns:
        Sorted fully qualified type names to pass as ``trusted`` to
        ``load_model``.

    Raises:
        ValueError: If the artifact was saved with ``format="joblib"``. That is
            a pickle, which cannot be inspected and can run code when loaded.
    """
    base = _resolve_artifact_dir(path, name, version)
    if _read_serializer(base) != "skops":
        raise ValueError(f"The model at {base} was saved with format='joblib'. {_PICKLE_WARNING}")
    return _untrusted_types_in(base)


def _resolve_artifact_dir(path: str | Path, name: str | None, version: str | None) -> Path:
    """Directory holding the root metadata.json of a saved model."""
    base = Path(path)
    if name is not None:
        base = base / name
    if version is not None:
        base = base / version

    if (base / "metadata.json").exists():
        return base
    found = sorted(
        p.parent for p in base.rglob("metadata.json") if not _is_nested_component(p.parent, base)
    )
    if not found:
        raise FileNotFoundError(f"No metadata.json found under {base}")
    if len(found) > 1:
        names = [str(p.relative_to(base)) for p in found]
        raise ValueError(f"Multiple models found under {base}: {names}. Specify name and version.")
    return found[0]


def _is_nested_component(directory: Path, root: Path) -> bool:
    """True if a directory below ``root`` is a component of a composite artifact."""
    parent = directory.parent
    while parent != root and root in parent.parents:
        if (parent / "metadata.json").exists():
            return True
        parent = parent.parent
    return False


# ----------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------


def _save_any(model: Any, save_dir: Path, store: _Store) -> None:
    """Save any supported OOS wrapper into ``save_dir`` (dispatch)."""
    from ._calibration import OOSCalibratedClassifier
    from ._conformal_classifier import OOSConformalClassifier
    from ._cqr import OOSConformalQuantileRegressor
    from ._estimators import _OOSBase
    from ._intervals import OOSConformalRegressor
    from ._pipeline import OOSPipeline
    from ._pu import OOSPUClassifier
    from ._repeated import OOSRepeated
    from ._search import OOSSearch
    from ._stacking import _OOSStackingBase
    from ._threshold import OOSThresholdClassifier

    if isinstance(model, OOSThresholdClassifier):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        _save_threshold(model, save_dir, store)
    elif isinstance(model, (OOSConformalQuantileRegressor, OOSConformalClassifier)):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        if isinstance(model, OOSConformalQuantileRegressor):
            _save_cqr(model, save_dir, store)
        else:
            _save_conformal_classifier(model, save_dir, store)
    elif isinstance(model, _OOSBase):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        _save_base(model, save_dir, store)
    elif isinstance(model, (OOSCalibratedClassifier, OOSConformalRegressor, OOSPUClassifier)):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        if isinstance(model, OOSCalibratedClassifier):
            _save_calibrated(model, save_dir, store)
        elif isinstance(model, OOSConformalRegressor):
            _save_conformal(model, save_dir, store)
        else:
            _save_pu(model, save_dir, store)
    elif isinstance(model, OOSPipeline):
        if not hasattr(model, "final_estimator_"):
            raise ValueError("Cannot save an unfitted model")
        _save_pipeline(model, save_dir, store)
    elif isinstance(model, OOSRepeated):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        _save_repeated(model, save_dir, store)
    elif isinstance(model, OOSSearch):
        if not hasattr(model, "final_estimator_"):
            raise ValueError("Cannot save an unfitted model")
        _save_search(model, save_dir, store)
    elif isinstance(model, _OOSStackingBase):
        if not model.__sklearn_is_fitted__():
            raise ValueError("Cannot save an unfitted model")
        _save_stacking(model, save_dir, store)
    else:
        raise TypeError(f"Unsupported model type for save_model: {type(model).__name__}")


def _load_any(base: Path, store: _Store) -> Any:
    """Load any supported OOS wrapper from ``base`` (dispatch on metadata)."""
    with (base / "metadata.json").open("r") as fh:
        meta = json.load(fh)

    serializer = meta.get("serializer", "joblib")
    if serializer != store.serializer:
        # A component must use the serializer of the artifact root, so a
        # pickle can never be smuggled into a skops artifact
        raise ValueError(
            f"Component {base} uses serializer {serializer!r} but the artifact "
            f"uses {store.serializer!r}; refusing to load a mixed artifact."
        )
    wrapper = meta.get("wrapper")
    if wrapper is None:
        return _load_base(base, meta, store)
    loaders = {
        "OOSCalibratedClassifier": _load_calibrated,
        "OOSConformalRegressor": _load_conformal,
        "OOSConformalQuantileRegressor": _load_cqr,
        "OOSConformalClassifier": _load_conformal_classifier,
        "OOSPUClassifier": _load_pu,
        "OOSPipeline": _load_pipeline,
        "OOSSearch": _load_search,
        "OOSRepeated": _load_repeated,
        "OOSStackingClassifier": _load_stacking,
        "OOSStackingRegressor": _load_stacking,
        "OOSThresholdClassifier": _load_threshold,
    }
    if wrapper not in loaders:
        raise ValueError(f"Unknown wrapper type in metadata: {wrapper!r}")
    return loaders[wrapper](base, store)


def _write_json(path: Path, content: dict[str, Any]) -> None:
    """Write JSON, with numpy scalars as the Python numbers they stand for."""

    def to_python(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"{type(value).__name__} is not JSON serializable")

    path.write_text(json.dumps(content, indent=2, default=to_python))


def _write_wrapper_meta(save_dir: Path, wrapper: str, store: _Store) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "wrapper": wrapper,
        "serializer": store.serializer,
        "environment": _environment_metadata(),
    }
    _write_json(save_dir / "metadata.json", meta)


def _collect_attrs(model: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {n: getattr(model, n) for n in names if hasattr(model, n)}


# ----------------------------------------------------------------------
# Base wrappers (OOSClassifier / OOSRegressor / OOSTransformer)
# ----------------------------------------------------------------------


def _save_base(model: Any, save_dir: Path, store: _Store) -> None:
    """Save a base OOS wrapper into ``save_dir``."""
    save_dir.mkdir(parents=True, exist_ok=True)
    # Generators have no JSON form
    stored_random_state = not isinstance(model.random_state, (int, np.integer, type(None)))
    if stored_random_state:
        store.dump(model.random_state, save_dir, "random_state")

    names_only = not isinstance(model.scoring, dict) or all(
        isinstance(metric, str) for metric in model.scoring.values()
    )
    if not names_only:
        if store.serializer == "joblib":
            store.dump(model.scoring, save_dir, "scoring")
        else:
            warnings.warn(
                "Metric functions in scoring are not saved with format='skops'; the loaded "
                "model uses the default metrics.",
                UserWarning,
                stacklevel=4,
            )

    id_source = getattr(model, "_id_source_", None)
    if id_source and id_source.get("look_alikes"):
        np.savez_compressed(save_dir / "look_alikes.npz", **id_source["look_alikes"])
        id_source = {k: v for k, v in id_source.items() if k != "look_alikes"}

    meta: dict[str, Any] = {
        "scoring": model.scoring if names_only else None,
        "new_rows": model.new_rows,
        "estimator_type": _get_estimator_type(model),
        "id_col": model.id_col,
        "cv": int(model.cv) if isinstance(model.cv, numbers.Integral) else None,
        "random_state": None if stored_random_state else model.random_state,
        "stratified": model.stratified,
        "group_col": model.group_col,
        "strict": model.strict,
        "n_features_in": model.n_features_in_,
        "n_folds": len(model.models_),
        "serializer": store.serializer,
        "id_kind": fitted_id_kind(model) if model.id_to_fold_ else None,
        "id_source": id_source,
        "cv_results": _json_floats(model.cv_results_),
        "environment": _environment_metadata(),
    }
    if hasattr(model, "feature_names_in_"):
        meta["feature_names_in"] = np.asarray(model.feature_names_in_).tolist()
    if hasattr(model, "classes_"):
        if isinstance(model.classes_, list):  # one array per output
            meta["output_classes"] = [c.tolist() for c in model.classes_]
        else:
            meta["classes"] = model.classes_.tolist()
    if hasattr(model, "_oos_complete_"):
        # Fingerprints that let refresh() skip unchanged fold models
        meta["refresh_state"] = {
            "oos_complete": model._oos_complete_,
            "train_digests": list(model._train_digests_),
            "general_digest": model._general_digest_,
        }

    _write_json(save_dir / "metadata.json", meta)

    # ID → fold mapping as compact arrays (JSON would explode for large data)
    folds_arr = np.array(list(model.id_to_fold_.values()), dtype=np.int32)
    packed = _pack_ids(list(model.id_to_fold_.keys()))
    if packed is not None:
        np.savez_compressed(save_dir / "id_map.npz", folds=folds_arr, **packed)
    else:
        # IDs such as tuples or UUIDs have no lossless numpy form; a
        # string fallback would silently stop matching at predict time and
        # route every training row to the general model (in-sample)
        store.dump(dict(model.id_to_fold_), save_dir, "id_map")

    # Group -> fold map (group_col models), needed by refresh()
    group_map = getattr(model, "group_to_fold_", None)
    if group_map is not None:
        g_folds = np.array(list(group_map.values()), dtype=np.int32)
        packed = _pack_ids(list(group_map.keys()), name="groups")
        if packed is not None:
            np.savez_compressed(save_dir / "group_map.npz", folds=g_folds, **packed)
        else:
            store.dump(dict(group_map), save_dir, "group_map")

    if hasattr(model, "_time_plan_"):
        store.dump(model._time_plan_, save_dir, "time_plan")

    # Custom CV splitter
    if not isinstance(model.cv, numbers.Integral):
        store.dump(model.cv, save_dir, "cv")

    # Fold models
    for i, m in enumerate(model.models_):
        store.dump(m, save_dir, f"fold_{i}")

    # General model
    if model.general_model_ is not None:
        store.dump(model.general_model_, save_dir, "general_model")


def _json_floats(results: dict[str, Any]) -> dict[str, Any]:
    """``cv_results_`` with plain Python floats."""

    def plain(scores: dict[str, Any]) -> dict[str, float]:
        return {str(name): float(value) for name, value in scores.items()}

    return {"overall": plain(results["overall"]), "folds": [plain(f) for f in results["folds"]]}


def _load_base(base: Path, meta: dict[str, Any], store: _Store) -> Any:
    """Reconstruct a base OOS wrapper from ``base``."""
    from ._estimators import OOSClassifier, OOSRegressor
    from ._transformer import OOSTransformer

    est_type = meta.get("estimator_type", "classifier")

    # Reconstruct CV
    cv_param = meta.get("cv")
    if cv_param is None and store.exists(base, "cv"):
        cv_param = store.load(base, "cv")
    elif cv_param is None:
        cv_param = 5

    random_state = meta.get("random_state")
    if store.exists(base, "random_state"):
        random_state = store.load(base, "random_state")

    # A fitted model gives the base estimator
    general_model = None
    if store.exists(base, "general_model"):
        general_model = store.load(base, "general_model")
    base_estimator = clone(store.load(base, "fold_0") if general_model is None else general_model)

    if est_type == "transformer":
        obj: Any = OOSTransformer(
            estimator=base_estimator,
            id_col=meta.get("id_col", "id"),
            cv=cv_param,
            random_state=random_state,
            group_col=meta.get("group_col"),
            strict=meta.get("strict", True),
        )
    else:
        cls = OOSClassifier if est_type == "classifier" else OOSRegressor
        obj = cls(
            estimator=base_estimator,
            id_col=meta.get("id_col", "id"),
            cv=cv_param,
            random_state=random_state,
            stratified=meta.get("stratified", False),
            group_col=meta.get("group_col"),
            strict=meta.get("strict", True),
        )

    obj.scoring = meta.get("scoring")
    if store.exists(base, "scoring"):
        obj.scoring = store.load(base, "scoring")

    # Restore fitted state
    obj.general_model_ = general_model
    obj.new_rows = meta.get("new_rows", "global")
    obj.n_features_in_ = meta["n_features_in"]

    if "feature_names_in" in meta:
        obj.feature_names_in_ = np.asarray(meta["feature_names_in"], dtype=object)
    if "classes" in meta:
        obj.classes_ = np.array(meta["classes"])
    if "output_classes" in meta:
        obj.classes_ = [np.array(c) for c in meta["output_classes"]]

    # ID mapping — npz arrays
    id_map_path = base / "id_map.npz"
    if id_map_path.exists():
        with np.load(id_map_path, allow_pickle=False) as data:
            obj.id_to_fold_ = dict(zip(_unpack_ids(data), data["folds"].tolist(), strict=True))
    elif store.exists(base, "id_map"):
        obj.id_to_fold_ = store.load(base, "id_map")
    else:
        # Legacy format (<= 1.0.0): id map inlined in metadata.json
        id_to_fold_raw = meta.get("id_to_fold", {})
        id_type = meta.get("id_type", "int")
        _coerce = int if id_type == "int" else (float if id_type == "float" else str)
        obj.id_to_fold_ = {}
        for k, v in id_to_fold_raw.items():
            try:
                obj.id_to_fold_[_coerce(k)] = int(v)
            except (ValueError, TypeError):
                obj.id_to_fold_[k] = int(v)

    # Kind of the training IDs, used to reject mismatched prediction IDs.
    # Older artifacts do not record it (it is then derived from the keys) or
    # hold keys that are not normalized
    if meta.get("id_kind"):
        obj._id_kind_ = meta["id_kind"]
    if meta.get("id_source"):
        obj._id_source_ = meta["id_source"]
        if (base / "look_alikes.npz").exists():
            with np.load(base / "look_alikes.npz", allow_pickle=False) as data:
                obj._id_source_["look_alikes"] = {
                    "precision": int(data["precision"]),
                    "keys": data["keys"],
                    "chance": float(data["chance"]),
                }
    migrate_fitted_state(obj)

    if store.exists(base, "time_plan"):
        obj._time_plan_ = store.load(base, "time_plan")

    # Fold models
    n_folds = meta.get("n_folds", 0)
    obj.models_ = []
    for i in range(n_folds):
        fold_path = store.path(base, f"fold_{i}")
        if not fold_path.exists():
            raise FileNotFoundError(
                f"Missing fold model file: {fold_path}. Expected {n_folds} fold files."
            )
        obj.models_.append(store.load(base, f"fold_{i}"))

    # refresh() state (absent in files written before refresh support)
    refresh_state = meta.get("refresh_state")
    if refresh_state is not None:
        obj._oos_complete_ = bool(refresh_state["oos_complete"])
        obj._train_digests_ = list(refresh_state["train_digests"])
        obj._general_digest_ = refresh_state["general_digest"]
        obj.group_to_fold_ = None
        if (base / "group_map.npz").exists():
            with np.load(base / "group_map.npz", allow_pickle=False) as data:
                obj.group_to_fold_ = dict(
                    zip(_unpack_ids(data, name="groups"), data["folds"].tolist(), strict=True)
                )
        elif store.exists(base, "group_map"):
            obj.group_to_fold_ = migrate_id_map(store.load(base, "group_map"))

    # OOS tracking not persisted — set to None so accessors fail clearly
    obj.oos_ids_ = None
    obj.oos_index_ = None
    obj.train_ids_ = None
    obj.cv_results_ = meta.get("cv_results") or {
        "overall": {},
        "folds": [{} for _ in range(n_folds)],
    }
    obj.cv_strategy_ = None

    return obj


# ----------------------------------------------------------------------
# Composite wrappers
# ----------------------------------------------------------------------


def _save_calibrated(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSCalibratedClassifier", store)
    _save_base(model.oos_classifier_, save_dir / "inner", store)
    params = {k: v for k, v in model.get_params(deep=False).items() if k != "estimator"}
    state = {"params": params, "attrs": _collect_attrs(model, _CALIBRATED_ATTRS)}
    store.dump(state, save_dir, "state")


def _load_calibrated(base: Path, store: _Store) -> Any:
    from ._calibration import OOSCalibratedClassifier

    state = store.load(base, "state")
    inner = _load_any(base / "inner", store)
    obj = OOSCalibratedClassifier(estimator=inner.estimator, **migrate_parameters(state["params"]))
    obj.oos_classifier_ = inner
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    migrate_fitted_state(obj)
    return obj


def _save_conformal(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSConformalRegressor", store)
    _save_base(model.oos_regressor_, save_dir / "inner", store)
    for attr in _CONFORMAL_RESIDUAL_PREDICTORS:
        if hasattr(model, attr):
            _save_base(getattr(model, attr), save_dir / attr.rstrip("_"), store)
    params = {k: v for k, v in model.get_params(deep=False).items() if k != "estimator"}
    state = {"params": params, "attrs": _collect_attrs(model, _CONFORMAL_ATTRS)}
    store.dump(state, save_dir, "state")


def _load_conformal(base: Path, store: _Store) -> Any:
    from ._intervals import OOSConformalRegressor

    state = store.load(base, "state")
    inner = _load_any(base / "inner", store)
    obj = OOSConformalRegressor(estimator=inner.estimator, **migrate_parameters(state["params"]))
    obj.oos_regressor_ = inner
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    migrate_fitted_state(obj)
    for attr in _CONFORMAL_RESIDUAL_PREDICTORS:
        pred_dir = base / attr.rstrip("_")
        if pred_dir.exists():
            setattr(obj, attr, _load_any(pred_dir, store))
    return obj


def _save_cqr(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSConformalQuantileRegressor", store)
    _save_base(model.lower_regressor_, save_dir / "inner", store)
    _save_base(model.upper_regressor_, save_dir / "inner_upper", store)
    state = {"params": model.get_params(deep=False), "attrs": _collect_attrs(model, _CQR_ATTRS)}
    store.dump(state, save_dir, "state")


def _load_cqr(base: Path, store: _Store) -> Any:
    from ._cqr import OOSConformalQuantileRegressor

    state = store.load(base, "state")
    obj = OOSConformalQuantileRegressor(**state["params"])
    obj.lower_regressor_ = _load_any(base / "inner", store)
    obj.upper_regressor_ = _load_any(base / "inner_upper", store)
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    return obj


def _save_conformal_classifier(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSConformalClassifier", store)
    _save_base(model.oos_classifier_, save_dir / "inner", store)
    params = {k: v for k, v in model.get_params(deep=False).items() if k != "estimator"}
    state = {"params": params, "attrs": _collect_attrs(model, _CONFORMAL_CLASSIFIER_ATTRS)}
    store.dump(state, save_dir, "state")


def _load_conformal_classifier(base: Path, store: _Store) -> Any:
    from ._conformal_classifier import OOSConformalClassifier

    state = store.load(base, "state")
    inner = _load_any(base / "inner", store)
    obj = OOSConformalClassifier(estimator=inner.estimator, **state["params"])
    obj.oos_classifier_ = inner
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    migrate_fitted_state(obj)
    return obj


def _save_threshold(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSThresholdClassifier", store)
    _save_base(model.oos_classifier_, save_dir / "inner", store)
    params = {k: v for k, v in model.get_params(deep=False).items() if k != "estimator"}
    state = {"params": params, "attrs": _collect_attrs(model, _THRESHOLD_ATTRS)}
    store.dump(state, save_dir, "state")


def _load_threshold(base: Path, store: _Store) -> Any:
    from ._threshold import OOSThresholdClassifier

    state = store.load(base, "state")
    inner = _load_any(base / "inner", store)
    obj = OOSThresholdClassifier(estimator=inner.estimator, **state["params"])
    obj.oos_classifier_ = inner
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    return obj


def _save_pu(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSPUClassifier", store)
    params = {k: v for k, v in model.get_params(deep=False).items() if k != "estimator"}
    state = {"params": params, "attrs": _collect_attrs(model, _PU_ATTRS)}
    store.dump(state, save_dir, "state")

    if model.method == "elkan-noto":
        _save_any(model.pu_estimator_, save_dir / "inner", store)
    elif model.method == "weighted":
        _save_any(model.pu_estimator_, save_dir / "inner", store)
        _save_any(model.propensity_estimator_, save_dir / "propensity", store)
    else:
        store.dump(model._bag_models_, save_dir, "bags")
        # Row order of the OOB matrix, keyed by ID
        row_id_list = [
            id_ for id_, _row in sorted(model._bag_id_to_row_.items(), key=lambda kv: kv[1])
        ]
        packed = _pack_ids(row_id_list)
        if packed is not None:
            np.savez_compressed(save_dir / "bag_data.npz", oob=model._bag_oob_, **packed)
        else:
            np.savez_compressed(save_dir / "bag_data.npz", oob=model._bag_oob_)
            store.dump(row_id_list, save_dir, "bag_ids")


def _load_pu(base: Path, store: _Store) -> Any:
    from ._pu import OOSPUClassifier

    state = store.load(base, "state")
    obj = OOSPUClassifier(**state["params"])
    for k, v in state["attrs"].items():
        setattr(obj, k, v)

    if obj.method == "elkan-noto":
        inner = _load_any(base / "inner", store)
        obj.pu_estimator_ = inner
        obj.estimator = inner.estimator
    elif obj.method == "weighted":
        inner = _load_any(base / "inner", store)
        obj.pu_estimator_ = inner
        obj.propensity_estimator_ = _load_any(base / "propensity", store)
        obj.estimator = inner.estimator
    else:
        models = store.load(base, "bags")
        obj.pu_estimator_ = models
        obj._bag_models_ = models
        obj.estimator = clone(models[0])
        with np.load(base / "bag_data.npz", allow_pickle=False) as data:
            obj._bag_oob_ = data["oob"]
            row_ids = _unpack_ids(data) if "ids" in data else store.load(base, "bag_ids")
        obj._bag_id_to_row_ = {id_: i for i, id_ in enumerate(row_ids)}
        migrate_fitted_state(obj)
    return obj


_PIPELINE_PARAMS = (
    "id_col",
    "cv",
    "random_state",
    "group_col",
    "stratified",
    "scoring",
    "strict",
    "n_jobs",
    "new_rows",
)


def _save_pipeline(model: Any, save_dir: Path, store: _Store) -> None:
    if "transformers_" in vars(model):
        raise ValueError(
            "This pipeline was loaded from a file written by outofsample 1.1.0 or earlier. "
            "It can predict but not be saved again. Fit it again, or keep the old file."
        )
    _write_wrapper_meta(save_dir, "OOSPipeline", store)
    state = {
        "params": {name: getattr(model, name) for name in _PIPELINE_PARAMS},
        "steps": [[name, clone(step)] for name, step in model.steps],
        "attrs": _collect_attrs(model, ("_id_kind_", "_id_source_")),
    }
    store.dump(state, save_dir, "state")
    _save_any(model.final_estimator_, save_dir / "final", store)


def _load_pipeline(base: Path, store: _Store) -> Any:
    from ._pipeline import OOSPipeline

    state = store.load(base, "state")
    params = {name: state["params"][name] for name in _PIPELINE_PARAMS if name in state["params"]}
    final = _load_any(base / "final", store)
    if "steps" in state:
        obj = OOSPipeline(steps=[(name, step) for name, step in state["steps"]], **params)
        obj.final_estimator_ = final
        for k, v in state["attrs"].items():
            setattr(obj, k, v)
        return obj

    # Written by outofsample <= 1.1.0 (see _legacy_pipeline)
    transformers = [
        (name, _load_any(base / f"step_{i:02d}", store))
        for i, name in enumerate(state["step_names"])
    ]
    steps = [(name, t.estimator) for name, t in transformers]
    obj = OOSPipeline(steps=[*steps, (state["final_name"], final)], **params)
    obj.transformers_ = transformers
    obj.final_estimator_ = final
    obj.nested_from_ = state.get("nested_from")
    obj.fold_chains_ = store.load(base, "fold_chains") if store.exists(base, "fold_chains") else []
    migrate_pipeline_state(obj)
    return obj


def _save_repeated(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSRepeated", store)
    params = model.get_params(deep=False)
    params["estimator"] = clone(params["estimator"])
    names = ("_id_kind_", "_id_source_", "_new_rows_in_fit_", "_cv_results_")
    state = {"params": params, "attrs": _collect_attrs(model, names)}
    store.dump(state, save_dir, "state")
    for i, repeat in enumerate(model.repeats_):
        _save_any(repeat, save_dir / f"repeat_{i:03d}", store)


def _load_repeated(base: Path, store: _Store) -> Any:
    from ._repeated import OOSRepeated

    state = store.load(base, "state")
    obj = OOSRepeated(**state["params"])
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    obj.repeats_ = [_load_any(path, store) for path in sorted(base.glob("repeat_*"))]
    return obj


_SEARCH_ATTRS = (
    "_id_kind_",
    "_id_source_",
    "best_params_",
    "fold_params_",
    "honest_score_",
    "honest_scores_",
    "optimistic_score_",
)


def _save_search(model: Any, save_dir: Path, store: _Store) -> None:
    _write_wrapper_meta(save_dir, "OOSSearch", store)
    params = model.get_params(deep=False)
    params["estimator"] = clone(params["estimator"])
    store.dump({"params": params, "attrs": _collect_attrs(model, _SEARCH_ATTRS)}, save_dir, "state")
    _save_any(model.final_estimator_, save_dir / "final", store)


def _load_search(base: Path, store: _Store) -> Any:
    from ._search import OOSSearch

    state = store.load(base, "state")
    obj = OOSSearch(**state["params"])
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    obj.final_estimator_ = _load_any(base / "final", store)
    return obj


def _save_stacking(model: Any, save_dir: Path, store: _Store) -> None:
    # Fold/general base models, meta-models and the ID map are all fitted
    # attributes of the estimator itself
    _write_wrapper_meta(save_dir, type(model).__name__, store)
    # last_routing_ describes a prediction call, not the fitted model
    attrs = {k: v for k, v in vars(model).items() if k.endswith("_") and k != "last_routing_"}
    labels = attrs.get("_row_labels_")
    if store.serializer == "skops" and labels is not None and labels.dtype == object:
        plain = (str, int, float, datetime.date)
        if not all(isinstance(v, plain) and not isinstance(v, pd.Timestamp) for v in labels):
            # skops cannot store such an index (time zones, tuples) without extra
            # trusted types; the OOS predictions are useless without it
            attrs = {k: v for k, v in attrs.items() if k not in ("_row_labels_", "_oos_preds_")}
    state = {"params": model.get_params(deep=False), "attrs": attrs}
    store.dump(state, save_dir, "state")


def _load_stacking(base: Path, store: _Store) -> Any:
    from ._stacking import OOSStackingClassifier, OOSStackingRegressor

    wrapper = json.loads((base / "metadata.json").read_text())["wrapper"]
    cls = OOSStackingClassifier if wrapper == "OOSStackingClassifier" else OOSStackingRegressor
    state = store.load(base, "state")
    obj = cls(**state["params"])
    for k, v in state["attrs"].items():
        setattr(obj, k, v)
    migrate_fitted_state(obj)
    return obj


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


class UntrustedTypesError(ValueError):
    """A skops artifact contains object types that were not trusted."""


def _import_skops() -> Any:
    try:
        import skops.io as sio
    except ImportError as err:
        raise ImportError(
            "The 'skops' serializer requires the skops package: pip install 'outofsample[skops]'"
        ) from err
    return sio


def _read_serializer(base: Path) -> str:
    """Serializer recorded in an artifact's root metadata (joblib if absent)."""
    with (base / "metadata.json").open("r") as fh:
        serializer = json.load(fh).get("serializer", "joblib")
    if serializer not in SERIALIZERS:
        raise ValueError(f"Unknown serializer in metadata: {serializer!r}")
    return serializer


def _untrusted_types_in(base: Path) -> list[str]:
    """Types in a skops artifact that need explicit trust (sorted, unique)."""
    sio = _import_skops()
    found: set[str] = set()
    for path in sorted(base.rglob("*.skops")):
        found.update(sio.get_untrusted_types(file=path))
    return sorted(t for t in found if not _is_trusted(t, frozenset()))


def _is_trusted(type_name: str, trusted: frozenset[str]) -> bool:
    return (
        type_name in trusted
        or type_name in _AUTO_TRUSTED_TYPES
        or type_name.startswith(_AUTO_TRUSTED_PREFIX)
    )


def _check_trust(base: Path, trusted: frozenset[str]) -> None:
    """Refuse a skops artifact holding types outside the trusted set."""
    missing = [t for t in _untrusted_types_in(base) if t not in trusted]
    if missing:
        raise UntrustedTypesError(
            f"The skops artifact at {base} contains types that are not trusted: "
            f"{missing}. Inspect them and, if you trust them, load with "
            f"load_model(..., trusted={missing!r})."
        )


def _encode_for_skops(obj: Any) -> Any:
    """Rewrite dicts with non-string keys into a form skops can store.

    skops only supports dict keys of a few scalar types; wrapper state uses
    ID-keyed dicts (IDs may be numpy scalars, datetimes, tuples). Such dicts
    become ``{marker: {"keys": ..., "values": ...}}``; numeric and string
    keys and numeric values are packed into numpy arrays (fast for large
    maps).
    """
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj) and _DICT_MARKER not in obj:
            return {k: _encode_for_skops(v) for k, v in obj.items()}
        keys = list(obj.keys())
        values = list(obj.values())
        packed = _pack_ids(keys, name="keys")
        if packed is None:
            packed = {"keys": [_encode_for_skops(k) for k in keys]}
        packed_values: Any
        if values and (
            all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values)
            or all(isinstance(v, (float, np.floating)) for v in values)
        ):
            packed_values = np.asarray(values)
        else:
            packed_values = [_encode_for_skops(v) for v in values]
        return {_DICT_MARKER: {**packed, "values": packed_values}}
    if isinstance(obj, list):
        return [_encode_for_skops(v) for v in obj]
    if isinstance(obj, tuple) and type(obj) is tuple:
        return tuple(_encode_for_skops(v) for v in obj)
    return obj


def _decode_from_skops(obj: Any) -> Any:
    """Inverse of ``_encode_for_skops``."""
    if isinstance(obj, dict):
        if set(obj) == {_DICT_MARKER}:
            packed = obj[_DICT_MARKER]
            keys = packed["keys"]
            values = packed["values"]
            if isinstance(keys, np.ndarray):
                keys = _unpack_ids(packed, name="keys")
            else:
                keys = _decode_from_skops(keys)
            if isinstance(values, np.ndarray):
                values = values.tolist()
            else:
                values = [_decode_from_skops(v) for v in values]
            return dict(zip(keys, values, strict=True))
        return {k: _decode_from_skops(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_from_skops(v) for v in obj]
    if isinstance(obj, tuple) and type(obj) is tuple:
        return tuple(_decode_from_skops(v) for v in obj)
    return obj


def _pack_ids(ids: list[Any], *, name: str = "ids") -> dict[str, Any] | None:
    """Pack routing keys into pickle-free numpy arrays, or None if that would lose them.

    Numeric, boolean, string and temporal keys are restored exactly by
    ``_unpack_ids``. Time-zone-aware datetimes are stored in UTC with an
    extra ``<name>_utc`` marker. Anything else — tuples, UUIDs, mixed types
    that numpy would coerce to strings — returns None so the caller can
    fall back to the artifact's serializer.
    """
    types = set(map(type, ids))
    if types and types <= {datetime.datetime, pd.Timestamp}:
        aware = {v.tzinfo is not None for v in ids}
        if len(aware) == 1:
            # Without unit conversion pandas would reject dates outside the ns range
            unit = "ns" if pd.Timestamp in types else "us"
            values = [v.replace(tzinfo=None) for v in ids]
            packed = _temporal_array(values, f"datetime64[{unit}]")
            if packed is None:
                return None
            return {name: packed, **({f"{name}_utc": np.array(True)} if aware == {True} else {})}
        return None
    if types and types <= {datetime.timedelta, pd.Timedelta}:
        unit = "ns" if pd.Timedelta in types else "us"
        packed = _temporal_array(ids, f"timedelta64[{unit}]")
        return None if packed is None else {name: packed}
    arr = np.array(ids)
    if arr.ndim != 1:
        return None
    if arr.dtype.kind in "biuf":
        return {name: arr}
    if arr.dtype.kind == "U" and all(isinstance(id_, str) for id_ in ids):
        return {name: arr}
    return None


def _temporal_array(values: list[Any], dtype: str) -> np.ndarray | None:
    """Pack Python/pandas temporal values into a numpy array if that is exact."""
    to_numpy = "to_datetime64" if "datetime" in dtype else "to_timedelta64"
    arr = np.array(
        [getattr(v, to_numpy)() if hasattr(v, to_numpy) else v for v in values], dtype=dtype
    )
    return arr if id_keys(arr) == values else None


def _unpack_ids(packed: Any, *, name: str = "ids") -> list[Any]:
    """Inverse of ``_pack_ids``; ``packed`` is a dict or an open npz file."""
    keys = id_keys(packed[name])
    if f"{name}_utc" in packed:
        keys = [k.replace(tzinfo=datetime.timezone.utc) for k in keys]
    return keys


def _get_estimator_type(model: Any) -> str:
    """Get estimator type, compatible across sklearn versions."""
    from ._transformer import OOSTransformer

    if isinstance(model, OOSTransformer):
        return "transformer"
    if hasattr(model, "_estimator_type"):
        return model._estimator_type
    if hasattr(model, "__sklearn_tags__"):
        return model.__sklearn_tags__().estimator_type
    return "classifier"


_RELEVANT_PACKAGES = frozenset(
    {
        "scikit-learn",
        "numpy",
        "pandas",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "outofsample",
    }
)


def _environment_metadata() -> dict[str, Any]:
    """Capture Python and relevant package version info."""
    packages = {}
    for name in sorted(_RELEVANT_PACKAGES):
        with contextlib.suppress(metadata.PackageNotFoundError):
            packages[name] = metadata.version(name)
    return {
        "python_version": platform.python_version(),
        "packages": packages,
    }
