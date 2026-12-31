"""Tests for the pickle-free skops persistence format."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import test_persistence as base_tests
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from outofsample import (
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    UntrustedTypesError,
    get_untrusted_types,
    load_model,
    save_model,
)
from outofsample import _persistence as persistence

pytest.importorskip("skops")


@pytest.fixture
def skops_save(monkeypatch):
    """Make the shared persistence tests save with format="skops"."""

    def _save(*args, **kwargs):
        kwargs.setdefault("format", "skops")
        return save_model(*args, **kwargs)

    def _load(path, **kwargs):
        # Fidelity tests: trust whatever the artifact needs (trust handling
        # is tested separately), e.g. sklearn's Tree in tree-based models
        assert get_untrusted_types(path, **kwargs) == _expected_untrusted(path, **kwargs)
        return load_model(path, trusted=get_untrusted_types(path, **kwargs), **kwargs)

    monkeypatch.setattr(base_tests, "save_model", _save)
    monkeypatch.setattr(base_tests, "load_model", _load)


def _expected_untrusted(path, **kwargs):
    # Only scikit-learn's Cython tree structure (default residual predictor
    # and tree test models) needs explicit trust in the shared tests
    found = get_untrusted_types(path, **kwargs)
    assert set(found) <= {"sklearn.tree._tree.Tree"}, found
    return found


@pytest.fixture
def no_pickle_loads(monkeypatch):
    """Fail the test if anything is unpickled while loading."""

    def _refuse(*args, **kwargs):
        raise AssertionError("pickle-based loading used for a skops artifact")

    monkeypatch.setattr(persistence.joblib, "load", _refuse)
    monkeypatch.setattr(pickle, "load", _refuse)
    monkeypatch.setattr(pickle, "loads", _refuse)


# Every composite wrapper, ID type and group_col roundtrip, re-run in skops format
@pytest.mark.usefixtures("skops_save", "no_pickle_loads")
class TestCompositeSkops(base_tests.TestCompositePersistence):
    pass


@pytest.mark.usefixtures("skops_save", "no_pickle_loads")
class TestIdTypesSkops(base_tests.TestIdTypesRoundtrip):
    def test_switching_id_storage_removes_stale_map(self, tmp_path):
        pytest.skip("checks joblib file names; covered by test_resave_switches_serializer")


@pytest.mark.usefixtures("skops_save", "no_pickle_loads")
class TestGroupColSkops(base_tests.TestGroupColRoundtrip):
    pass


def _fitted(binary_clf_small, **kwargs):
    X, y = binary_clf_small
    kwargs.setdefault("cv", 3)
    model = OOSClassifier(LogisticRegression(), id_col="id", random_state=0, **kwargs)
    return model.fit(X, y), X


class TestSkopsFormat:
    def test_files_and_metadata(self, tmp_path, binary_clf_small):
        model, _X = _fitted(binary_clf_small)
        save_dir = save_model(model, tmp_path, format="skops")
        meta = json.loads((save_dir / "metadata.json").read_text())
        assert meta["serializer"] == "skops"
        assert not list(save_dir.rglob("*.joblib"))
        assert (save_dir / "general_model.skops").exists()
        assert (save_dir / "fold_0.skops").exists()

    def test_default_stays_joblib(self, tmp_path, binary_clf_small):
        model, _X = _fitted(binary_clf_small)
        save_dir = save_model(model, tmp_path)
        assert json.loads((save_dir / "metadata.json").read_text())["serializer"] == "joblib"
        assert (save_dir / "general_model.joblib").exists()
        assert not list(save_dir.rglob("*.skops"))

    def test_unknown_format_raises(self, tmp_path, binary_clf_small):
        model, _X = _fitted(binary_clf_small)
        with pytest.raises(ValueError, match="format must be one of"):
            save_model(model, tmp_path, format="pickle")

    def test_untrusted_type_refused_then_trusted(self, tmp_path, binary_clf_small):
        model, X = _fitted(binary_clf_small, cv=KFold(3, shuffle=True, random_state=0))
        save_model(model, tmp_path, format="skops")
        needed = get_untrusted_types(tmp_path)
        assert needed == ["sklearn.model_selection._split.KFold"]
        with pytest.raises(UntrustedTypesError, match="KFold"):
            load_model(tmp_path)
        loaded = load_model(tmp_path, trusted=needed)
        np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
        # A single type name is accepted as well
        load_model(tmp_path, trusted=needed[0])

    def test_untrusted_check_runs_before_any_deserialization(
        self, tmp_path, binary_clf_small, monkeypatch
    ):
        model, _X = _fitted(binary_clf_small, cv=KFold(3, shuffle=True, random_state=0))
        save_model(model, tmp_path, format="skops")
        import skops.io as sio

        def _refuse(*args, **kwargs):
            raise AssertionError("deserialized before the trust check")

        monkeypatch.setattr(sio, "load", _refuse)
        with pytest.raises(UntrustedTypesError):
            load_model(tmp_path)

    def test_package_and_datetime_types_trusted_by_default(self, tmp_path):
        # Datetime IDs are stored as datetime objects in skops state
        ids = np.datetime64("2020-01-01") + np.arange(60).astype("timedelta64[D]")
        X, y = base_tests._frame_with(ids)
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=3).fit(X, y)
        save_model(model, tmp_path, format="skops")
        assert get_untrusted_types(tmp_path) == []
        assert load_model(tmp_path).id_to_fold_ == model.id_to_fold_

    def test_joblib_is_refused_on_the_safe_path(self, tmp_path, binary_clf_small, no_pickle_loads):
        """The file says which serializer it needs, so the caller must be able to refuse."""
        model, _X = _fitted(binary_clf_small)
        save_model(model, tmp_path)
        with pytest.raises(ValueError, match="cannot be inspected"):
            get_untrusted_types(tmp_path)
        for kwargs in ({"trusted": []}, {"trusted": ["a.B"]}, {"format": "skops"}):
            with pytest.raises(ValueError, match="can run any code"):
                load_model(tmp_path, **kwargs)
        with pytest.raises(ValueError, match="format must be one of"):
            load_model(tmp_path, format="pickle")

    def test_demanded_format(self, tmp_path, binary_clf_small):
        model, X = _fitted(binary_clf_small)
        for fmt, other in (("joblib", "skops"), ("skops", "joblib")):
            save_model(model, tmp_path / fmt, format=fmt)
            loaded = load_model(tmp_path / fmt, format=fmt)
            np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
            with pytest.raises(ValueError, match=f"format='{fmt}', not '{other}'"):
                load_model(tmp_path / fmt, format=other)

    def test_planted_pickle_is_never_loaded(self, tmp_path, binary_clf_small, no_pickle_loads):
        model, X = _fitted(binary_clf_small)
        save_dir = save_model(model, tmp_path, format="skops")
        # A pickle dropped next to the skops files must be ignored
        (save_dir / "general_model.joblib").write_bytes(pickle.dumps({"evil": True}))
        (save_dir / "fold_0.joblib").write_bytes(pickle.dumps({"evil": True}))
        loaded = load_model(tmp_path)
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))

    def test_mixed_component_refused(self, tmp_path, binary_clf_data, no_pickle_loads):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        model = OOSCalibratedClassifier(LogisticRegression(), id_col="id", cv=3).fit(X, y)
        save_dir = save_model(model, tmp_path, format="skops")
        # Replace the inner component with a joblib-format one
        save_model(model.oos_classifier_, save_dir, name="inner", version=".")
        with pytest.raises(ValueError, match="mixed artifact"):
            load_model(tmp_path, name=save_dir.parent.name, version="v1")

    def test_resave_switches_serializer(self, tmp_path, binary_clf_small):
        model, X = _fitted(binary_clf_small)
        save_dir = save_model(model, tmp_path, format="joblib")
        save_model(model, tmp_path, format="skops")
        assert not list(save_dir.rglob("*.joblib"))
        np.testing.assert_array_equal(load_model(tmp_path).predict(X), model.predict(X))
        save_model(model, tmp_path, format="joblib")
        assert not list(save_dir.rglob("*.skops"))
        np.testing.assert_array_equal(load_model(tmp_path).predict(X), model.predict(X))

    @pytest.mark.parametrize("fmt", ["joblib", "skops"])
    def test_tuple_ids_roundtrip(self, tmp_path, fmt):
        # Tuple IDs have no numpy form (skops: stored as a key/value
        # sequence); their ID kind must survive so predict accepts them
        ids = np.empty(60, dtype=object)
        ids[:] = [(i // 10, i % 10) for i in range(60)]
        X, y = base_tests._frame_with(ids)
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=3).fit(X, y)
        save_model(model, tmp_path, format=fmt)
        loaded = load_model(tmp_path)
        assert loaded.id_to_fold_ == model.id_to_fold_
        np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


class TestEncoding:
    @pytest.mark.parametrize(
        "obj",
        [
            {1: 0, 2: 1},
            {np.int64(3): 2},
            {"a": {1.5: 0.25, 2.5: 1.0}},
            {("x", 1): [1, 2], ("y", 2): None},
            [{1: "a"}, ({2: 3},)],
            {"plain": np.arange(3)},
            {},
        ],
    )
    def test_encode_decode_roundtrip(self, obj):
        decoded = persistence._decode_from_skops(persistence._encode_for_skops(obj))
        assert repr(decoded) == repr(_native(obj))

    def test_mixed_int_float_values_keep_types(self):
        obj = {1: 1, 2: 2.5}
        decoded = persistence._decode_from_skops(persistence._encode_for_skops(obj))
        assert [type(v) for v in decoded.values()] == [int, float]


def _native(obj):
    """Expected decode result: numpy scalar keys/values become Python scalars."""
    if isinstance(obj, dict):
        return {_scalar(k): _native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_native(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_native(v) for v in obj)
    return obj


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


class TestThirdPartyModels:
    """skops stores boosting libraries' models, but their types need trust."""

    @pytest.mark.extras
    @pytest.mark.parametrize(
        ("module", "factory"),
        [
            ("xgboost", lambda m: m.XGBClassifier(n_estimators=5, max_depth=2)),
            ("lightgbm", lambda m: m.LGBMClassifier(n_estimators=5, verbose=-1)),
            ("catboost", lambda m: m.CatBoostClassifier(iterations=5, verbose=0)),
        ],
    )
    def test_boosting_roundtrip_requires_trust(self, tmp_path, binary_clf_data, module, factory):
        lib = pytest.importorskip(module)
        X, y = binary_clf_data
        model = OOSClassifier(factory(lib), id_col="id", cv=3, random_state=0).fit(X, y)
        save_model(model, tmp_path, format="skops")
        needed = get_untrusted_types(tmp_path)
        assert needed
        with pytest.raises(UntrustedTypesError):
            load_model(tmp_path)
        loaded = load_model(tmp_path, trusted=needed)
        np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))


class TestConformalWrappersSkops:
    """CQR and conformal prediction sets roundtrip without pickle."""

    def test_cqr_roundtrip(self, tmp_path, no_pickle_loads):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 4, 300)
        y = np.sin(x) + rng.normal(0, 0.1 + x)
        X = pd.DataFrame({"id": np.arange(300), "x": x})
        model = OOSConformalQuantileRegressor(
            GradientBoostingRegressor(n_estimators=20, max_depth=2, random_state=0),
            symmetric=False,
            cv=3,
            random_state=0,
        ).fit(X, y)
        save_model(model, tmp_path, format="skops")
        needed = get_untrusted_types(tmp_path)
        assert set(needed) <= {"sklearn.tree._tree.Tree"}
        loaded = load_model(tmp_path, trusted=needed)
        np.testing.assert_allclose(loaded.predict_interval(X), model.predict_interval(X))
        np.testing.assert_allclose(
            loaded.predict_interval(X, alpha=0.2), model.predict_interval(X, alpha=0.2)
        )

    def test_conformal_classifier_roundtrip(self, tmp_path, no_pickle_loads):
        Xa, y = make_classification(
            400, 6, n_informative=4, n_classes=3, n_clusters_per_class=1, random_state=0
        )
        X = pd.DataFrame(Xa, columns=[f"f{i}" for i in range(6)])
        X.insert(0, "id", np.arange(400))
        model = OOSConformalClassifier(
            LogisticRegression(max_iter=500),
            method="raps",
            randomized=True,
            mondrian="class",
            cv=3,
            random_state=0,
        ).fit(X, y)
        save_model(model, tmp_path, format="skops")
        assert get_untrusted_types(tmp_path) == []
        loaded = load_model(tmp_path)
        np.testing.assert_array_equal(loaded.predict_set(X), model.predict_set(X))
        np.testing.assert_array_equal(
            loaded.predict_set(X, alpha=0.3), model.predict_set(X, alpha=0.3)
        )


def test_missing_skops_raises_clear_import_error(tmp_path, binary_clf_small, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_skops(name, *args, **kwargs):
        if name.startswith("skops"):
            raise ImportError("No module named 'skops'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_skops)
    model, _X = _fitted(binary_clf_small)
    with pytest.raises(ImportError, match=r"outofsample\[skops\]"):
        save_model(model, tmp_path, format="skops")


def test_artifacts_without_serializer_field_load_as_joblib(tmp_path, binary_clf_data):
    """Artifacts written before the format option (no serializer/id_kind keys)."""
    from sklearn.preprocessing import StandardScaler

    from outofsample import OOSCalibratedClassifier, OOSPipeline

    X, y = binary_clf_data
    pipe = OOSPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", OOSCalibratedClassifier(LogisticRegression())),
        ],
        id_col="id",
        cv=3,
        random_state=0,
    ).fit(X, y)
    save_dir = save_model(pipe, tmp_path)
    for meta_path in save_dir.rglob("metadata.json"):
        meta = json.loads(meta_path.read_text())
        meta.pop("serializer", None)
        meta.pop("id_kind", None)
        meta_path.write_text(json.dumps(meta))
    loaded = load_model(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(X), pipe.predict_proba(X))
