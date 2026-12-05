"""Tests for OOSClassifier."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from outofsample import OOSClassifier, OOSModel


class TestBasicClassification:
    def test_fit_predict(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=5, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(X)
        assert set(np.unique(preds)) <= {0, 1}

    def test_predict_proba(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_fold_id_mapping(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=5, random_state=0)
        model.fit(X, y)
        for fold_idx, ids in enumerate(model.oos_ids_):
            for _id in ids:
                assert model.id_to_fold_[_id] == fold_idx

    def test_unseen_ids_use_general_model(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=5, random_state=0)
        model.fit(X, y)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 10000
        preds = model.predict(X_new)
        assert len(preds) == len(X_new)

    def test_classes_attribute(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert hasattr(model, "classes_")
        np.testing.assert_array_equal(model.classes_, np.array([0, 1]))

    def test_score_method(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        score = model.score(X, y)
        assert 0 <= score <= 1

    def test_decision_function(self, binary_clf_small):
        from sklearn.svm import SVC

        X, y = binary_clf_small
        model = OOSClassifier(SVC(kernel="linear"), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        df = model.decision_function(X)
        assert isinstance(df, np.ndarray)
        assert len(df) == len(X)


class TestInputFormats:
    def test_numpy_array_with_int_id_col(self, binary_clf_small):
        X, y = binary_clf_small
        X_np = X.values
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=0, cv=3, random_state=0)
        model.fit(X_np, y)
        preds = model.predict(X_np)
        assert len(preds) == len(y)

    def test_explicit_ids_argument(self, binary_clf_small):
        X, y = binary_clf_small
        ids = X["id"].values.copy()
        X_noid = X.drop(columns=["id"])
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=None, cv=3, random_state=0)
        model.fit(X_noid, y, ids=ids)
        preds = model.predict(X_noid, ids=ids)
        assert len(preds) == len(X)

    def test_none_id_col_uses_index(self, binary_clf_small):
        X, y = binary_clf_small
        X_noid = X.drop(columns=["id"])
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=None, cv=3, random_state=0)
        model.fit(X_noid, y)
        preds = model.predict(X_noid)
        assert len(preds) == len(X)

    def test_list_input(self, binary_clf_small):
        X, y = binary_clf_small
        X_list = X.values.tolist()
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=0, cv=3, random_state=0)
        model.fit(X_list, y)
        preds = model.predict(X_list)
        assert len(preds) == len(y)


class TestCVOptions:
    def test_custom_cv_splitter(self, binary_clf_data):
        X, y = binary_clf_data
        splitter = KFold(n_splits=4, shuffle=True, random_state=0)
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=splitter)
        model.fit(X, y)
        assert len(model.models_) == 4

    def test_stratified_flag(self, binary_clf_data):
        from sklearn.model_selection import StratifiedKFold

        X, y = binary_clf_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=4,
            random_state=0,
            stratified=True,
        )
        model.fit(X, y)
        assert isinstance(model.cv_strategy_, StratifiedKFold)

    def test_duplicate_ids_force_groupkfold(self, duplicate_id_data):
        from sklearn.model_selection import GroupKFold

        X, y = duplicate_id_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=4,
            stratified=True,
        )
        with pytest.warns(UserWarning, match="Duplicate IDs"):
            model.fit(X, y)
        assert isinstance(model.cv_strategy_, GroupKFold)
        # Each unique ID should appear in exactly one OOS fold
        for uid in np.unique(X["id"]):
            folds = [i for i, ids in enumerate(model.oos_ids_) if uid in ids]
            assert len(folds) == 1


class TestMulticlass:
    def test_multiclass_predict_proba(self, multiclass_data):
        X, y = multiclass_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 3)


class TestModelCompatibility:
    def test_random_forest(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)
        # Feature importances passthrough
        assert hasattr(model, "feature_importances_")
        np.testing.assert_array_equal(
            model.feature_importances_, model.general_model_.feature_importances_
        )

    def test_xgboost(self, binary_clf_data):
        xgb = pytest.importorskip("xgboost")
        X, y = binary_clf_data
        est = xgb.XGBClassifier(n_estimators=10, random_state=0, verbosity=0)
        model = OOSClassifier(est, id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert len(model.predict(X)) == len(X)

    def test_lightgbm(self, binary_clf_data):
        lgb = pytest.importorskip("lightgbm")
        X, y = binary_clf_data
        est = lgb.LGBMClassifier(n_estimators=10, random_state=0, verbosity=-1)
        model = OOSClassifier(est, id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert len(model.predict(X)) == len(X)

    def test_catboost(self, binary_clf_data):
        cb = pytest.importorskip("catboost")
        X, y = binary_clf_data
        est = cb.CatBoostClassifier(iterations=10, verbose=False)
        model = OOSClassifier(est, id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert len(model.predict(X)) == len(X)


class TestOOSPredictions:
    def test_get_oos_predictions(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        hp = model.get_oos_predictions()
        assert "ids" in hp
        assert "predictions" in hp
        assert "fold_indices" in hp
        assert len(hp["ids"]) == len(X)
        assert len(hp["predictions"]) == len(X)

    def test_get_oos_predictions_includes_probabilities(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        hp = model.get_oos_predictions()
        assert "probabilities" in hp
        assert hp["probabilities"].shape == (len(X), 2)


class TestVerbose:
    def test_verbose_with_tqdm(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=2,
            random_state=0,
            verbose=1,
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)


class TestFoldInfo:
    def test_get_fold_info(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        fold_model, oos_ids, oos_idx = model.get_fold_info(0)
        assert fold_model is model.models_[0]
        assert len(oos_ids) > 0
        assert len(oos_idx) > 0

    def test_get_fold_info_out_of_range(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        with pytest.raises(IndexError, match="out of range"):
            model.get_fold_info(99)


class TestCoefIntercept:
    def test_intercept_passthrough(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        np.testing.assert_array_equal(model.intercept_, model.general_model_.intercept_)

    def test_coef_passthrough(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        np.testing.assert_array_equal(model.coef_, model.general_model_.coef_)


class TestGetFeatureNamesOutWithNumpy:
    def test_numpy_input_gets_generated_feature_names(self, binary_clf_small):
        X, y = binary_clf_small
        X_np = X.values
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col=0, cv=3, random_state=0)
        model.fit(X_np, y)
        # No feature_names_in_ for numpy input; sklearn-style generated names
        assert not hasattr(model, "feature_names_in_")
        names = model.get_feature_names_out()
        np.testing.assert_array_equal(names, ["x0", "x1"])  # id_col removed


class TestDecisionFunctionMissing:
    def test_decision_function_not_available(self, binary_clf_small):
        from sklearn.ensemble import RandomForestClassifier

        X, y = binary_clf_small
        model = OOSClassifier(
            RandomForestClassifier(n_estimators=10, random_state=0),
            id_col="id",
            cv=3,
            random_state=0,
        )
        model.fit(X, y)
        with pytest.raises(AttributeError, match="does not implement decision_function"):
            model.decision_function(X)


class TestXYLengthMismatch:
    def test_fit_xy_mismatch(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3)
        with pytest.raises(ValueError, match="same length"):
            model.fit(X, y[:5])


class TestSmallDataset:
    def test_fit_with_10_rows_cv2(self):
        rng = np.random.RandomState(42)
        n = 10
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = (X["feat1"] > 0).astype(int).values
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=2, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == n
        assert len(model.models_) == 2


class TestFeatureImportancesError:
    def test_feature_importances_on_non_tree_raises(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        with pytest.raises(AttributeError):
            _ = model.feature_importances_


class TestFactory:
    def test_oos_model_classifier(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSModel(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        assert isinstance(model, OOSClassifier)
        model.fit(X, y)
        assert len(model.predict(X)) == len(X)


class TestRareClassFolds:
    """Regression tests: fold models that never saw a rare class must not
    crash fit metrics or misalign predict_proba columns."""

    @staticmethod
    def _rare_class_data():
        rng = np.random.RandomState(0)
        n = 90
        X = pd.DataFrame(
            {
                "id": np.arange(n),
                "grp": np.repeat(np.arange(9), 10),
                "feat1": rng.randn(n),
                "feat2": rng.randn(n),
            }
        )
        y = np.zeros(n, dtype=int)
        y[X["feat1"].to_numpy() > 0] = 1
        # Class 2 exists only in group 0, so 2 of 3 group folds never see it
        y[(X["grp"] == 0).to_numpy()] = 2
        return X, y

    def test_fit_succeeds_with_fold_missing_class(self):
        from sklearn.tree import DecisionTreeClassifier

        X, y = self._rare_class_data()
        model = OOSClassifier(
            DecisionTreeClassifier(random_state=0),
            id_col="id",
            group_col="grp",
            cv=3,
            stratified=False,
        )
        model.fit(X, y)
        assert any(len(m.classes_) < 3 for m in model.models_), (
            "fixture must produce at least one fold model missing a class"
        )

    def test_predict_proba_aligned_to_classes(self):
        from sklearn.tree import DecisionTreeClassifier

        X, y = self._rare_class_data()
        model = OOSClassifier(
            DecisionTreeClassifier(random_state=0),
            id_col="id",
            group_col="grp",
            cv=3,
            stratified=False,
        )
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 3)
        assert np.allclose(probs.sum(axis=1), 1.0)
        # Rows routed to a fold model that never saw class 2 must have
        # exactly zero probability in the class-2 column (not shifted columns).
        for fold, fold_model in enumerate(model.models_):
            if 2 in fold_model.classes_:
                continue
            fold_rows = np.array([model.id_to_fold_.get(i) == fold for i in X["id"]])
            assert np.all(probs[fold_rows, 2] == 0.0)

    def test_oos_probabilities_aligned(self):
        from sklearn.tree import DecisionTreeClassifier

        X, y = self._rare_class_data()
        model = OOSClassifier(
            DecisionTreeClassifier(random_state=0),
            id_col="id",
            group_col="grp",
            cv=3,
            stratified=False,
        )
        model.fit(X, y)
        oos = model.get_oos_predictions()
        assert oos["probabilities"].shape == (len(X), 3)


class TestSampleWeightFitParam:
    """Regression tests: array-like fit params of length n_samples must be
    sliced per fold rather than passed verbatim."""

    def test_fit_with_full_length_sample_weight(self, binary_clf_data):
        X, y = binary_clf_data
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y, sample_weight=np.ones(len(X)))
        assert len(model.predict(X)) == len(X)

    def test_sample_weight_influences_predictions(self, binary_clf_data):
        X, y = binary_clf_data
        weighted = OOSClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        weighted.fit(X, y, sample_weight=np.where(y == 1, 100.0, 1.0))
        unweighted = OOSClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        unweighted.fit(X, y)
        assert weighted.predict_proba(X)[:, 1].mean() > unweighted.predict_proba(X)[:, 1].mean()

    def test_pandas_series_sample_weight(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y, sample_weight=pd.Series(np.ones(len(X))))
        assert len(model.predict(X)) == len(X)
