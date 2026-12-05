"""Tests for SHAP compatibility."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from outofsample import OOSClassifier, SHAPWrapper


class TestSHAPWrapper:
    def test_wrapper_creation(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        assert sw.model is model.general_model_
        assert sw.n_folds == 3

    def test_fold_model(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        for i in range(3):
            assert sw.fold_model(i) is model.models_[i]

    def test_feature_names(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        assert sw.feature_names == ["feat1", "feat2"]

    def test_predict_delegates(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"])
        preds = sw.predict(X_features)
        expected = model.general_model_.predict(X_features)
        np.testing.assert_array_equal(preds, expected)

    def test_predict_proba_delegates(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"])
        probs = sw.predict_proba(X_features)
        expected = model.general_model_.predict_proba(X_features)
        np.testing.assert_array_equal(probs, expected)

    def test_unfitted_raises(self):
        from sklearn.linear_model import LogisticRegression

        model = OOSClassifier(LogisticRegression(), id_col="id")
        with pytest.raises((ValueError, AttributeError)):
            SHAPWrapper(model)

    def test_shap_tree_explainer(self, binary_clf_small):
        shap = pytest.importorskip("shap")
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        explainer = shap.TreeExplainer(sw.model)
        X_features = X.drop(columns=["id"])
        shap_values = explainer.shap_values(X_features)
        assert shap_values is not None

    def test_fold_aware_shap_values(self, binary_clf_small):
        """SHAP values use fold models for training IDs, general model for unseen."""
        pytest.importorskip("shap")
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"]).values
        ids = X["id"].values
        sv = sw.shap_values(X_features, ids, explainer_type="tree")
        if isinstance(sv, list):
            assert sv[0].shape[0] == len(X_features)
        else:
            assert sv.shape[0] == len(X_features)
            # n_features dimension should match
            assert sv.shape[1] == X_features.shape[1]

    def test_fold_aware_shap_xgboost(self, binary_clf_small):
        """XGBoost produces 2D ndarray SHAP values."""
        pytest.importorskip("shap")
        xgb = pytest.importorskip("xgboost")
        X, y = binary_clf_small
        model = OOSClassifier(
            xgb.XGBClassifier(n_estimators=10, random_state=0, verbosity=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"]).values
        ids = X["id"].values
        sv = sw.shap_values(X_features, ids, explainer_type="tree")
        sv_arr = np.asarray(sv) if isinstance(sv, list) else sv
        assert sv_arr.shape[0] == len(X_features)
        assert sv_arr.shape[1] == X_features.shape[1]

    @pytest.mark.filterwarnings("ignore:LightGBM binary classifier:UserWarning")
    def test_fold_aware_shap_lightgbm(self, binary_clf_small):
        """LightGBM produces 2D ndarray SHAP values."""
        pytest.importorskip("shap")
        lgb = pytest.importorskip("lightgbm")
        X, y = binary_clf_small
        model = OOSClassifier(
            lgb.LGBMClassifier(n_estimators=10, random_state=0, verbosity=-1),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"]).values
        ids = X["id"].values
        sv = sw.shap_values(X_features, ids, explainer_type="tree")
        sv_arr = np.asarray(sv) if isinstance(sv, list) else sv
        assert sv_arr.shape[0] == len(X_features)
        assert sv_arr.shape[1] == X_features.shape[1]

    def test_fold_aware_shap_catboost(self, binary_clf_small):
        """CatBoost produces 2D ndarray SHAP values."""
        pytest.importorskip("shap")
        cb = pytest.importorskip("catboost")
        X, y = binary_clf_small
        model = OOSClassifier(
            cb.CatBoostClassifier(iterations=10, verbose=False),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"]).values
        ids = X["id"].values
        sv = sw.shap_values(X_features, ids, explainer_type="tree")
        sv_arr = np.asarray(sv) if isinstance(sv, list) else sv
        assert sv_arr.shape[0] == len(X_features)
        assert sv_arr.shape[1] == X_features.shape[1]

    def test_fold_aware_shap_with_unseen_ids(self, binary_clf_small):
        """Unseen IDs should use the general model for SHAP."""
        pytest.importorskip("shap")
        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        sw = SHAPWrapper(model)
        X_features = X.drop(columns=["id"]).values[:5]
        unseen_ids = np.arange(9000, 9005)  # IDs not in training
        sv = sw.shap_values(X_features, unseen_ids, explainer_type="tree")
        if isinstance(sv, list):
            assert sv[0].shape[0] == len(X_features)
        else:
            assert sv.shape[0] == len(X_features)
