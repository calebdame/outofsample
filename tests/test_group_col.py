"""Tests for group_col parameter."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    OOSTransformer,
)


@pytest.fixture
def panel_data():
    """Panel dataset: 100 customers, each with 5 observations."""
    rng = np.random.RandomState(42)
    n_customers = 100
    obs_per_customer = 5
    n = n_customers * obs_per_customer

    customer_ids = np.repeat(np.arange(n_customers), obs_per_customer)
    row_ids = np.arange(n)

    X = pd.DataFrame(
        {
            "row_id": row_ids,
            "customer_id": customer_ids,
            "feat1": rng.randn(n),
            "feat2": rng.randn(n),
        }
    )
    y_clf = (X["feat1"] + 0.5 * rng.randn(n) > 0).astype(int)
    y_reg = X["feat1"] * 2 + X["feat2"] + rng.randn(n) * 0.5
    return X, y_clf, y_reg


class TestGroupColClassifier:
    def test_group_col_keeps_groups_together(self, panel_data):
        X, y_clf, _ = panel_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            random_state=0,
            group_col="customer_id",
        )
        model.fit(X, y_clf)

        # All rows for a given customer should be in the same fold
        for cust_id in range(10):
            rows = X[X["customer_id"] == cust_id]["row_id"].values
            folds = {model.id_to_fold_[rid] for rid in rows}
            assert len(folds) == 1, f"Customer {cust_id} split across folds: {folds}"

    def test_group_col_with_stratification(self, panel_data):
        from sklearn.model_selection import StratifiedGroupKFold

        X, y_clf, _ = panel_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            random_state=0,
            stratified=True,
            group_col="customer_id",
        )
        model.fit(X, y_clf)
        assert isinstance(model.cv_strategy_, StratifiedGroupKFold)

    def test_group_col_predictions_work(self, panel_data):
        X, y_clf, _ = panel_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            random_state=0,
            group_col="customer_id",
        )
        model.fit(X, y_clf)
        preds = model.predict(X)
        assert len(preds) == len(X)

    def test_group_col_not_in_features(self, panel_data):
        """group_col should be removed from features before training."""
        X, y_clf, _ = panel_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            random_state=0,
            group_col="customer_id",
        )
        model.fit(X, y_clf)
        # Features should be feat1 + feat2 only (row_id removed as id_col, customer_id as group_col)
        assert model.n_features_in_ == 2


class TestGroupColRegressor:
    def test_group_col_regression(self, panel_data):
        X, _, y_reg = panel_data
        model = OOSRegressor(
            LinearRegression(),
            id_col="row_id",
            cv=5,
            random_state=0,
            group_col="customer_id",
        )
        model.fit(X, y_reg)
        preds = model.predict(X)
        assert len(preds) == len(X)


class TestGroupColConformal:
    def test_conformal_with_group_col(self, panel_data):
        X, _, y_reg = panel_data
        model = OOSConformalRegressor(
            LinearRegression(),
            id_col="row_id",
            cv=5,
            random_state=0,
            alpha=0.1,
            group_col="customer_id",
        )
        model.fit(X, y_reg)
        intervals = model.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        cov = model.coverage(X, y_reg)
        assert cov >= 0.80


class TestGroupColMissing:
    def test_missing_group_col_raises(self, panel_data):
        X, y_clf, _ = panel_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            group_col="nonexistent",
        )
        with pytest.raises(ValueError, match="group_col"):
            model.fit(X, y_clf)


class TestSmallFoldWarning:
    def test_warns_on_small_folds(self):
        """With very uneven groups, some folds may be tiny."""
        rng = np.random.RandomState(42)
        # 1 huge group + 9 tiny groups
        group_sizes = [200] + [5] * 9
        groups = np.concatenate([np.full(s, i) for i, s in enumerate(group_sizes)])
        n = len(groups)
        X = pd.DataFrame(
            {
                "row_id": np.arange(n),
                "group": groups,
                "feat1": rng.randn(n),
            }
        )
        y = rng.randint(0, 2, n)
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="row_id",
            cv=5,
            group_col="group",
        )
        with pytest.warns(UserWarning, match="fewer than"):
            model.fit(X, y)


class TestGroupRandomState:
    """Regression tests: random_state must control group-aware splits
    (previously silently ignored on the GroupKFold/StratifiedGroupKFold paths)."""

    @staticmethod
    def _sklearn_supports_groupkfold_shuffle():
        import inspect

        from sklearn.model_selection import GroupKFold

        return "shuffle" in inspect.signature(GroupKFold.__init__).parameters

    def test_groupkfold_respects_random_state(self, panel_data):
        if not self._sklearn_supports_groupkfold_shuffle():
            pytest.skip("sklearn < 1.6: GroupKFold has no shuffle support")
        X, y_clf, _y_reg = panel_data

        def fit(seed):
            m = OOSClassifier(
                LogisticRegression(max_iter=1000),
                id_col="row_id",
                group_col="customer_id",
                cv=4,
                random_state=seed,
                stratified=False,
            )
            m.fit(X, y_clf)
            return m.id_to_fold_

        assert fit(0) == fit(0), "same seed must give identical group splits"
        assert fit(0) != fit(1), "different seeds must give different group splits"

    def test_stratified_groupkfold_respects_random_state(self, panel_data):
        X, y_clf, _y_reg = panel_data

        def fit(seed):
            m = OOSClassifier(
                LogisticRegression(max_iter=1000),
                id_col="row_id",
                group_col="customer_id",
                cv=4,
                random_state=seed,
                stratified=True,
            )
            m.fit(X, y_clf)
            return m.id_to_fold_

        assert fit(0) == fit(0), "same seed must give identical group splits"
        assert fit(0) != fit(1), "different seeds must give different group splits"


class TestCustomSplitterIgnoringGroups:
    @staticmethod
    def _data():
        """Four near copies per group on a noise target."""
        rng = np.random.RandomState(0)
        X = pd.DataFrame(np.repeat(rng.randn(60, 4), 4, axis=0), columns=list("abcd"))
        X += 1e-3 * rng.randn(*X.shape)
        X["id"] = np.arange(240)
        X["grp"] = np.repeat([f"g{i}" for i in range(60)], 4)
        return X, np.repeat(rng.randint(0, 2, 60), 4)

    @staticmethod
    def _wrappers():
        tree = DecisionTreeClassifier(random_state=0)
        tree_reg = DecisionTreeRegressor(random_state=0)
        return {
            "classifier": lambda **k: OOSClassifier(tree, **k),
            "transformer": lambda **k: OOSTransformer(StandardScaler(), **k),
            "calibrated": lambda **k: OOSCalibratedClassifier(tree, **k),
            "conformal": lambda **k: OOSConformalRegressor(tree_reg, **k),
            "cqr": lambda **k: OOSConformalQuantileRegressor(
                lower_estimator=tree_reg, upper_estimator=tree_reg, **k
            ),
            "stacking": lambda **k: OOSStackingClassifier([("t", tree)], **k),
            "pu": lambda **k: OOSPUClassifier(tree, **k),
            "pipeline": lambda **k: OOSPipeline([("s", StandardScaler()), ("t", tree)], **k),
        }

    @pytest.mark.parametrize(
        "name",
        [
            "classifier",
            "transformer",
            "calibrated",
            "conformal",
            "cqr",
            "stacking",
            "pu",
            "pipeline",
        ],
    )
    def test_raises_or_warns(self, name):
        X, y = self._data()
        make = self._wrappers()[name]
        cv = KFold(5, shuffle=True, random_state=0)
        with pytest.raises(ValueError, match="splitter ignores the groups"):
            make(cv=cv, group_col="grp").fit(X, y)
        with pytest.warns(UserWarning, match="splitter ignores the groups"):
            make(cv=cv, group_col="grp", strict=False).fit(X, y)

    def test_group_aware_splitter_is_accepted(self):
        X, y = self._data()
        for name, make in self._wrappers().items():
            model = make(cv=GroupKFold(5), group_col="grp").fit(X, y)
            if name == "classifier":
                assert model.score(X, y) < 0.7

    def test_number_of_split_groups(self):
        X, y = self._data()
        # Rows 0-119 and 120-239: only the group in the middle is split
        test_fold = np.r_[np.zeros(122, dtype=int), np.ones(118, dtype=int)]
        with pytest.raises(ValueError, match=r"^1 groups of group_col"):
            OOSClassifier(
                DecisionTreeClassifier(), cv=PredefinedSplit(test_fold), group_col="grp"
            ).fit(X, y)
