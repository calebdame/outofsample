"""Tests for OOSTransformer."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from outofsample._transformer import OOSTransformer


class TestBasicTransformer:
    def test_fit_transform(self, binary_clf_data):
        X, y = binary_clf_data
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=5, random_state=0)
        X_oos = oos.fit_transform(X, y)
        assert X_oos.shape == (len(X), 2)  # 2 feature columns (id removed)

    def test_transform_after_fit(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        X_t = oos.transform(X)
        assert X_t.shape == (len(X), 2)

    def test_unseen_ids_use_general(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        X_t = oos.transform(X_new)
        assert X_t.shape == (len(X), 2)

    def test_unsupervised_transformer(self, binary_clf_data):
        X, _y = binary_clf_data
        oos = OOSTransformer(PCA(n_components=1), id_col="id", cv=3, random_state=0)
        X_oos = oos.fit_transform(X)  # y=None
        assert X_oos.shape == (len(X), 1)

    def test_id_to_fold_populated(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        assert len(oos.id_to_fold_) == len(X)

    def test_models_list_populated(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        assert len(oos.models_) == 3
        assert oos.general_model_ is not None


class TestFeatureNames:
    def test_feature_names_tracked(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        np.testing.assert_array_equal(oos.feature_names_in_, ["feat1", "feat2"])

    def test_n_features_in(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        oos.fit(X, y)
        assert oos.n_features_in_ == 2


class TestNoneIdCol:
    def test_none_id_col(self, binary_clf_small):
        X, y = binary_clf_small
        X_noid = X.drop(columns=["id"])
        oos = OOSTransformer(StandardScaler(), id_col=None, cv=3, random_state=0)
        X_oos = oos.fit_transform(X_noid, y)
        assert X_oos.shape == (len(X), 2)


class TestOOSTransformsAreDifferent:
    def test_oos_transforms_differ_from_general(self, binary_clf_data):
        """OOS transforms should differ from just fitting on all data."""
        X, y = binary_clf_data
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        X_oos = oos.fit_transform(X, y)

        # Compare with standard (non-OOS) transform
        scaler = StandardScaler()
        X_features = X.drop(columns=["id"]).values
        X_standard = scaler.fit_transform(X_features)

        # They should NOT be identical (different fold models)
        assert not np.allclose(X_oos, X_standard)


class TestFitTransformCaching:
    def test_fit_transform_returns_cached_result(self, binary_clf_data):
        """fit_transform should return the cached OOS transforms, not re-compute."""
        X, y = binary_clf_data
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=5, random_state=0)
        X_ft = oos.fit_transform(X, y)
        # The cached result should be the same object as _oos_transforms_
        assert X_ft is oos._oos_transforms_
        # And it should differ from calling transform (which re-dispatches)
        X_t = oos.transform(X)
        # Both should have same shape
        assert X_ft.shape == X_t.shape


class TestPipelineIntegration:
    def test_oos_transformer_in_sklearn_pipeline(self, binary_clf_data):
        """OOSTransformer should work as a step in an sklearn Pipeline."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        X, y = binary_clf_data
        pipe = Pipeline(
            [
                ("scaler", OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)
        assert set(np.unique(preds)) <= {0, 1}


class TestSparseTransformer:
    """Regression tests: transformers with sparse output (e.g. OneHotEncoder
    with default sparse_output=True) must not crash fit or transform."""

    @staticmethod
    def _cat_data():
        rng = np.random.RandomState(0)
        n = 60
        return pd.DataFrame(
            {
                "id": np.arange(n),
                "cat": rng.choice(["a", "b", "c"], n),
            }
        )

    def test_onehot_sparse_fit_transform(self):
        from sklearn.preprocessing import OneHotEncoder

        X = self._cat_data()
        t = OOSTransformer(OneHotEncoder(handle_unknown="ignore"), id_col="id", cv=3)
        out = t.fit_transform(X)
        assert out.shape == (len(X), 3)
        assert np.allclose(np.asarray(out).sum(axis=1), 1.0)

    def test_onehot_sparse_transform(self):
        from sklearn.preprocessing import OneHotEncoder

        X = self._cat_data()
        t = OOSTransformer(OneHotEncoder(handle_unknown="ignore"), id_col="id", cv=3)
        t.fit(X)
        out = t.transform(X)
        assert out.shape == (len(X), 3)
        assert np.allclose(np.asarray(out).sum(axis=1), 1.0)


class TestTransformerSampleWeight:
    def test_fit_transform_with_sample_weight(self, binary_clf_small):
        X, y = binary_clf_small
        t = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0)
        out = t.fit_transform(X, y, sample_weight=np.ones(len(X)))
        assert out.shape == (len(X), 2)


def _grouped_frame(n=60, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {
            "id": np.arange(n),
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
            "grp": np.repeat([f"g{i}" for i in range(n // 5)], 5),
        }
    )
    y = (X["feat1"] > 0).astype(int).to_numpy()
    return X, y


class TestGroupCol:
    def test_transform_drops_group_col(self):
        """transform() must strip group_col exactly like fit() does."""
        X, y = _grouped_frame()
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0, group_col="grp")
        X_fit = oos.fit_transform(X, y)
        X_t = oos.transform(X)
        assert X_t.shape == (len(X), 2)
        # Training rows are routed to their held-out fold: same as fit output
        np.testing.assert_allclose(X_t, X_fit)

    def test_group_col_keeps_groups_in_one_fold(self):
        X, y = _grouped_frame()
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0, group_col="grp")
        oos.fit(X, y)
        folds = pd.Series(oos.id_to_fold_).reindex(X["id"]).to_numpy()
        assert (pd.Series(folds).groupby(X["grp"].to_numpy()).nunique() == 1).all()

    def test_missing_group_col_raises(self):
        X, y = _grouped_frame()
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, group_col="nope")
        with np.testing.assert_raises(ValueError):
            oos.fit(X, y)


class TestVerbose:
    def test_verbose_progress_bar(self, binary_clf_small):
        X, y = binary_clf_small
        oos = OOSTransformer(StandardScaler(), id_col="id", cv=3, random_state=0, verbose=1)
        assert oos.fit_transform(X, y).shape == (len(X), 2)
