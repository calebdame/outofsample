"""Tests for save_model / load_model."""

import uuid

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from outofsample import OOSClassifier, load_model, save_model


class TestLocalPersistence:
    def test_save_and_load_roundtrip(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        preds_before = model.predict(X)

        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")

        preds_after = loaded.predict(X)
        np.testing.assert_array_equal(preds_before, preds_after)

    def test_loaded_model_has_metadata(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")

        assert loaded.n_features_in_ == 2
        assert hasattr(loaded, "feature_names_in_")
        np.testing.assert_array_equal(loaded.feature_names_in_, ["feat1", "feat2"])
        assert hasattr(loaded, "classes_")
        np.testing.assert_array_equal(loaded.classes_, [0, 1])
        assert loaded.id_col == "id"

    def test_loaded_model_preserves_id_mapping(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")

        assert loaded.id_to_fold_ == model.id_to_fold_

    def test_default_name_version(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_dir = save_model(model, tmp_path)
        assert save_dir.exists()
        assert (save_dir / "metadata.json").exists()

    def test_save_unfitted_raises(self, tmp_path):
        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises(ValueError, match="unfitted"):
            save_model(model, tmp_path)

    def test_predict_proba_after_load(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        probs_before = model.predict_proba(X)

        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")
        probs_after = loaded.predict_proba(X)

        np.testing.assert_array_almost_equal(probs_before, probs_after)

    def test_oos_predictions_not_persisted(self, tmp_path, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        # Available after fit
        hp = model.get_oos_predictions()
        assert hp is not None

        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")
        # Not available after load
        with pytest.raises(ValueError, match="only available"):
            loaded.get_oos_predictions()

    def test_save_regressor(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression

        from outofsample import OOSRegressor

        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")
        assert isinstance(loaded, OOSRegressor)
        np.testing.assert_array_almost_equal(model.predict(X), loaded.predict(X))

    def test_custom_cv_persistence(self, tmp_path, binary_clf_small):
        from sklearn.model_selection import KFold

        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=KFold(n_splits=2, shuffle=True, random_state=0),
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")
        np.testing.assert_array_equal(model.predict(X), loaded.predict(X))


class TestIdMapStorage:
    """Regression tests: the id->fold map is persisted as compact npz arrays,
    not inlined into metadata.json (which explodes for large datasets)."""

    def test_id_map_not_in_metadata_json(self, tmp_path, binary_clf_small):
        import json

        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_dir = save_model(model, tmp_path, name="LR", version="v1")

        with (save_dir / "metadata.json").open() as fh:
            meta = json.load(fh)
        assert "id_to_fold" not in meta
        assert (save_dir / "id_map.npz").exists()

        loaded = load_model(tmp_path, name="LR", version="v1")
        assert loaded.id_to_fold_ == model.id_to_fold_

    def test_string_id_roundtrip(self, tmp_path):
        import pandas as pd

        rng = np.random.RandomState(0)
        n = 30
        X = pd.DataFrame(
            {
                "id": [f"cust_{i}" for i in range(n)],
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = (X["feat1"] > 0).astype(int).values
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_model(model, tmp_path, name="LR", version="v1")
        loaded = load_model(tmp_path, name="LR", version="v1")

        assert loaded.id_to_fold_ == model.id_to_fold_
        np.testing.assert_array_equal(model.predict(X), loaded.predict(X))

    def test_legacy_json_id_map_still_loads(self, tmp_path, binary_clf_small):
        """Artifacts saved by <= 1.0.0 inlined the id map in metadata.json."""
        import json

        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        save_dir = save_model(model, tmp_path, name="LR", version="v1")

        # Rewrite the artifact into the legacy format
        (save_dir / "id_map.npz").unlink()
        with (save_dir / "metadata.json").open() as fh:
            meta = json.load(fh)
        meta["id_to_fold"] = {str(k): int(v) for k, v in model.id_to_fold_.items()}
        meta["id_type"] = "int"
        with (save_dir / "metadata.json").open("w") as fh:
            json.dump(meta, fh)

        loaded = load_model(tmp_path, name="LR", version="v1")
        assert loaded.id_to_fold_ == model.id_to_fold_
        np.testing.assert_array_equal(model.predict(X), loaded.predict(X))


class TestCompositePersistence:
    """save_model/load_model for calibrated, conformal, PU, and pipeline models."""

    def test_calibrated_roundtrip(self, tmp_path, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="cal", version="v1")
        loaded = load_model(tmp_path, name="cal", version="v1")
        assert isinstance(loaded, OOSCalibratedClassifier)
        np.testing.assert_array_almost_equal(model.predict_proba(X), loaded.predict_proba(X))
        np.testing.assert_array_equal(model.predict(X), loaded.predict(X))

    def test_calibrated_cv_mode_roundtrip(self, tmp_path, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_cv=2,
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="cal", version="v1")
        loaded = load_model(tmp_path, name="cal", version="v1")
        np.testing.assert_array_almost_equal(model.predict_proba(X), loaded.predict_proba(X))

    def test_conformal_roundtrip_with_multi_alpha(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression

        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(), id_col="id", cv=3, random_state=0, alpha=0.1, normalize=True
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="conf", version="v1")
        loaded = load_model(tmp_path, name="conf", version="v1")
        assert isinstance(loaded, OOSConformalRegressor)
        np.testing.assert_array_almost_equal(model.predict_interval(X), loaded.predict_interval(X))
        # Multi-alpha must survive persistence (stored nonconformity scores)
        np.testing.assert_array_almost_equal(
            model.predict_interval(X, alpha=0.05), loaded.predict_interval(X, alpha=0.05)
        )

    def test_pipeline_roundtrip(self, tmp_path, binary_clf_data):
        from sklearn.preprocessing import StandardScaler

        from outofsample import OOSPipeline

        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        save_model(pipe, tmp_path, name="pipe", version="v1")
        loaded = load_model(tmp_path, name="pipe", version="v1")
        np.testing.assert_array_equal(pipe.predict(X), loaded.predict(X))
        np.testing.assert_array_almost_equal(pipe.predict_proba(X), loaded.predict_proba(X))

    def test_pipeline_conformal_final_roundtrip(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler

        from outofsample import OOSConformalRegressor, OOSPipeline

        X, y = regression_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", OOSConformalRegressor(LinearRegression(), alpha=0.1)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        save_model(pipe, tmp_path, name="pipe", version="v1")
        loaded = load_model(tmp_path, name="pipe", version="v1")
        np.testing.assert_array_almost_equal(pipe.predict_interval(X), loaded.predict_interval(X))

    def test_pu_elkan_noto_roundtrip(self, tmp_path):
        import pandas as pd

        from outofsample import OOSPUClassifier

        rng = np.random.RandomState(0)
        n = 400
        y_true = (rng.uniform(size=n) < 0.4).astype(int)
        X = pd.DataFrame(rng.randn(n, 3) + y_true[:, None] * 1.5, columns=["a", "b", "c"])
        X.insert(0, "id", np.arange(n))
        s = np.where((y_true == 1) & (rng.uniform(size=n) < 0.6), 1, 0)

        model = OOSPUClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0, n_bootstrap=50
        )
        model.fit(X, s)
        save_model(model, tmp_path, name="pu", version="v1")
        loaded = load_model(tmp_path, name="pu", version="v1")
        assert isinstance(loaded, OOSPUClassifier)
        assert loaded.c_ == model.c_
        assert loaded.c_ci_ == model.c_ci_
        assert loaded.prior_ == model.prior_
        np.testing.assert_array_almost_equal(model.predict_proba(X), loaded.predict_proba(X))
        np.testing.assert_array_almost_equal(
            model.predict_uncertainty(X), loaded.predict_uncertainty(X)
        )

    def test_pu_bagging_roundtrip(self, tmp_path):
        import pandas as pd

        from outofsample import OOSPUClassifier

        rng = np.random.RandomState(1)
        n = 400
        y_true = (rng.uniform(size=n) < 0.4).astype(int)
        X = pd.DataFrame(rng.randn(n, 3) + y_true[:, None] * 1.5, columns=["a", "b", "c"])
        X.insert(0, "id", np.arange(n))
        s = np.where((y_true == 1) & (rng.uniform(size=n) < 0.6), 1, 0)

        model = OOSPUClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            method="bagging",
            n_bags=6,
            random_state=0,
            n_bootstrap=50,
        )
        model.fit(X, s)
        save_model(model, tmp_path, name="pu", version="v1")
        loaded = load_model(tmp_path, name="pu", version="v1")
        np.testing.assert_array_almost_equal(model.predict_proba(X), loaded.predict_proba(X))
        np.testing.assert_array_almost_equal(
            model.predict_uncertainty(X), loaded.predict_uncertainty(X)
        )

    def test_unfitted_composite_raises(self, tmp_path):
        from outofsample import OOSCalibratedClassifier

        model = OOSCalibratedClassifier(LogisticRegression(), id_col="id")
        with pytest.raises(ValueError, match="unfitted"):
            save_model(model, tmp_path)

    def test_mondrian_roundtrip_with_multi_alpha(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression

        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=3,
            random_state=0,
            alpha=0.1,
            mondrian="feat1",
            mondrian_bins=3,
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="mond", version="v1")
        loaded = load_model(tmp_path, name="mond", version="v1")
        np.testing.assert_array_almost_equal(model.predict_interval(X), loaded.predict_interval(X))
        np.testing.assert_array_almost_equal(
            model.predict_interval(X, alpha=0.05), loaded.predict_interval(X, alpha=0.05)
        )

    def test_cv_plus_roundtrip(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression

        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="id",
            cv=3,
            random_state=0,
            alpha=0.1,
            interval_method="cv_plus",
        )
        model.fit(X, y)
        save_model(model, tmp_path, name="cvp", version="v1")
        loaded = load_model(tmp_path, name="cvp", version="v1")
        np.testing.assert_array_almost_equal(model.predict_interval(X), loaded.predict_interval(X))
        np.testing.assert_array_almost_equal(
            model.predict_interval(X, alpha=0.3), loaded.predict_interval(X, alpha=0.3)
        )

    def test_pu_weighted_roundtrip(self, tmp_path):
        import pandas as pd

        from outofsample import OOSPUClassifier

        rng = np.random.RandomState(2)
        n = 400
        y_true = (rng.uniform(size=n) < 0.4).astype(int)
        X = pd.DataFrame(rng.randn(n, 3) + y_true[:, None] * 1.5, columns=["a", "b", "c"])
        X.insert(0, "id", np.arange(n))
        s = np.where((y_true == 1) & (rng.uniform(size=n) < 0.6), 1, 0)

        model = OOSPUClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            method="weighted",
            cv=3,
            random_state=0,
            n_bootstrap=50,
        )
        model.fit(X, s)
        save_model(model, tmp_path, name="puw", version="v1")
        loaded = load_model(tmp_path, name="puw", version="v1")
        np.testing.assert_array_almost_equal(model.predict_proba(X), loaded.predict_proba(X))
        np.testing.assert_array_equal(model.predict_set(X), loaded.predict_set(X))
        assert hasattr(loaded, "propensity_estimator_")

    def test_pu_predict_set_and_venn_abers_roundtrip(self, tmp_path):
        import pandas as pd

        from outofsample import OOSPUClassifier

        rng = np.random.RandomState(3)
        n = 400
        y_true = (rng.uniform(size=n) < 0.4).astype(int)
        X = pd.DataFrame(rng.randn(n, 3) + y_true[:, None] * 1.5, columns=["a", "b", "c"])
        X.insert(0, "id", np.arange(n))
        s = np.where((y_true == 1) & (rng.uniform(size=n) < 0.6), 1, 0)

        model = OOSPUClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="venn-abers",
            n_bootstrap=50,
        )
        model.fit(X, s)
        save_model(model, tmp_path, name="puva", version="v1")
        loaded = load_model(tmp_path, name="puva", version="v1")
        np.testing.assert_array_equal(
            model.predict_set(X, alpha=0.2), loaded.predict_set(X, alpha=0.2)
        )
        np.testing.assert_array_almost_equal(
            model.predict_proba_interval(X), loaded.predict_proba_interval(X)
        )


def _frame_with(id_values, seed=0):
    import pandas as pd

    rng = np.random.RandomState(seed)
    n = len(id_values)
    X = pd.DataFrame({"id": id_values, "feat1": rng.randn(n), "feat2": rng.randn(n)})
    y = (X["feat1"] + 0.3 * rng.randn(n) > 0).astype(int).to_numpy()
    return X, y


class TestIdTypesRoundtrip:
    """Loaded models must route training IDs to the same fold models.

    If the ID map loses its key type, every training row silently falls
    back to the general model, i.e. in-sample predictions.
    """

    @pytest.mark.parametrize(
        "make_ids",
        [
            pytest.param(lambda n: np.arange(n), id="int"),
            pytest.param(lambda n: np.arange(n) + 0.5, id="float"),
            pytest.param(lambda n: np.array([f"u{i}" for i in range(n)]), id="str"),
            pytest.param(lambda n: np.array([f"u{i}" for i in range(n)], dtype=object), id="obj"),
            pytest.param(
                lambda n: np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]"),
                id="datetime",
            ),
        ],
    )
    def test_id_routing_survives_roundtrip(self, tmp_path, make_ids):
        from sklearn.tree import DecisionTreeClassifier

        X, y = _frame_with(make_ids(60))
        model = OOSClassifier(DecisionTreeClassifier(random_state=0), id_col="id", cv=3)
        model.fit(X, y)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        assert loaded.id_to_fold_ == model.id_to_fold_
        np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))

    def test_pu_bagging_datetime_ids_roundtrip(self, tmp_path):
        from outofsample import OOSPUClassifier

        ids = np.datetime64("2020-01-01") + np.arange(80).astype("timedelta64[D]")
        X, y = _frame_with(ids)
        s = y * (np.random.RandomState(0).rand(len(y)) < 0.6)
        model = OOSPUClassifier(
            LogisticRegression(), method="bagging", n_bags=5, id_col="id", random_state=0
        )
        model.fit(X, s)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))

    def test_switching_id_storage_removes_stale_map(self, tmp_path):
        """Re-saving to the same path must not leave the other id-map format behind."""
        uuids = np.array([uuid.UUID(int=i) for i in range(30)], dtype=object)
        X_uuid, y_uuid = _frame_with(uuids)
        X_int, y_int = _frame_with(np.arange(30))
        m_uuid = OOSClassifier(LogisticRegression(), id_col="id", cv=3).fit(X_uuid, y_uuid)
        m_int = OOSClassifier(LogisticRegression(), id_col="id", cv=3).fit(X_int, y_int)
        save_dir = save_model(m_int, tmp_path, name="m")
        save_model(m_uuid, tmp_path, name="m")
        assert not (save_dir / "id_map.npz").exists()
        assert load_model(tmp_path, name="m", version="v1").id_to_fold_ == m_uuid.id_to_fold_
        save_model(m_int, tmp_path, name="m")
        assert not (save_dir / "id_map.joblib").exists()
        assert load_model(tmp_path, name="m", version="v1").id_to_fold_ == m_int.id_to_fold_


class TestGroupColRoundtrip:
    def _grouped(self):
        import pandas as pd

        rng = np.random.RandomState(0)
        n = 60
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
                "grp": np.repeat([f"g{i}" for i in range(n // 5)], 5),
            }
        )
        return X, rng

    def test_classifier_group_col_roundtrip(self, tmp_path):
        X, _rng = self._grouped()
        y = (X["feat1"] > 0).astype(int).to_numpy()
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=3, group_col="grp")
        model.fit(X, y)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        assert loaded.group_col == "grp"
        np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))

    def test_pipeline_group_col_roundtrip(self, tmp_path):
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler

        from outofsample import OOSPipeline

        X, rng = self._grouped()
        y = X["feat1"].to_numpy() + 0.1 * rng.randn(len(X))
        pipe = OOSPipeline(
            steps=[("scaler", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            group_col="grp",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        save_model(pipe, tmp_path)
        loaded = load_model(tmp_path)
        np.testing.assert_allclose(loaded.predict(X), pipe.predict(X))

    def test_conformal_resave_drops_stale_residual_predictor(self, tmp_path, regression_data):
        from sklearn.linear_model import LinearRegression

        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, normalize=True)
        model.fit(X, y)
        save_model(model, tmp_path, name="c")
        model.set_params(normalize=False).fit(X, y)
        save_model(model, tmp_path, name="c")
        loaded = load_model(tmp_path, name="c", version="v1")
        assert not hasattr(loaded, "residual_predictor_")
        np.testing.assert_allclose(loaded.predict_interval(X), model.predict_interval(X))


def test_strict_flag_roundtrip(tmp_path, binary_clf_small):
    X, y = binary_clf_small
    model = OOSClassifier(LogisticRegression(), id_col="id", cv=3, strict=False).fit(X, y)
    save_model(model, tmp_path)
    assert load_model(tmp_path).strict is False
