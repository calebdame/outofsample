"""Tests for OOSPipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from outofsample import OOSPipeline


class TestBasicPipeline:
    def test_single_step(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[("clf", LogisticRegression(max_iter=1000))],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)

    def test_transform_then_classify(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)
        assert set(np.unique(preds)) <= {0, 1}

    def test_predict_proba(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)
        assert probs.shape == (len(X), 2)

    def test_score(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        score = pipe.score(X, y)
        assert 0 <= score <= 1

    def test_cv_results(self, binary_clf_data):
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy"],
        )
        pipe.fit(X, y)
        assert "overall" in pipe.cv_results_
        assert "accuracy" in pipe.cv_results_["overall"]


class TestRegression:
    def test_regression_pipeline(self, regression_data):
        X, y = regression_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", LinearRegression()),
            ],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)


class TestMultipleTransformers:
    def test_two_transformers(self, binary_clf_data):
        from sklearn.decomposition import PCA

        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=2)),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(X)


class TestCalibratedInPipeline:
    def test_calibrated_classifier_as_final_step(self, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", OOSCalibratedClassifier(LogisticRegression(max_iter=1000))),
            ],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)
        assert probs.shape == (len(X), 2)
        preds = pipe.predict(X)
        assert len(preds) == len(X)


class TestConformalInPipeline:
    def test_conformal_regressor_as_final_step(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", OOSConformalRegressor(LinearRegression(), alpha=0.1, normalize=True)),
            ],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)
        intervals = pipe.predict_interval(X)
        assert intervals.shape == (len(X), 2)
        cov = pipe.coverage(X, y)
        assert cov >= 0.80
        preds = pipe.predict(X)
        assert len(preds) == len(X)


class TestCompositeCvResults:
    """Regression tests: cv_results_ must be reachable when the final step
    is a calibrated or conformal wrapper."""

    def test_calibrated_final_step_cv_results(self, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", OOSCalibratedClassifier(LogisticRegression(max_iter=1000))),
            ],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        assert "overall" in pipe.cv_results_

    def test_conformal_final_step_cv_results(self, regression_data):
        from outofsample import OOSConformalRegressor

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
        assert "overall" in pipe.cv_results_

    def test_calibrated_direct_cv_results(self, binary_clf_data):
        from outofsample import OOSCalibratedClassifier

        X, y = binary_clf_data
        model = OOSCalibratedClassifier(
            LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0
        )
        model.fit(X, y)
        assert "overall" in model.cv_results_
        assert len(model.cv_results_["folds"]) == 3

    def test_conformal_direct_cv_results(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        model = OOSConformalRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        assert "overall" in model.cv_results_


class TestFoldConsistency:
    def test_pipeline_folds_match_across_steps(self, binary_clf_data):
        """All steps in OOSPipeline should use identical fold assignments."""
        X, y = binary_clf_data
        pipe = OOSPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ],
            id_col="id",
            cv=5,
            random_state=0,
        )
        pipe.fit(X, y)

        t_folds = pipe.transformers_[0][1].id_to_fold_
        e_folds = pipe.final_estimator_.id_to_fold_

        for id_val in t_folds:
            assert t_folds[id_val] == e_folds[id_val], (
                f"ID {id_val}: transformer fold {t_folds[id_val]} "
                f"!= estimator fold {e_folds[id_val]}"
            )


class TestPipelineGroupCol:
    def test_predict_with_group_col(self):
        """Transformer steps must drop group_col at predict time as well."""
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
        y = X["feat1"].to_numpy() * 2 + rng.randn(n) * 0.1
        pipe = OOSPipeline(
            steps=[("scaler", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            group_col="grp",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert preds.shape == (n,)
        assert np.all(np.isfinite(preds))


class TestPipelineStepObjects:
    def test_final_wrapper_step_not_mutated(self, regression_data):
        from outofsample import OOSConformalRegressor

        X, y = regression_data
        final = OOSConformalRegressor(LinearRegression(), alpha=0.2, cv=7, id_col="other")
        before = {k: v for k, v in final.get_params(deep=False).items() if k != "estimator"}
        pipe = OOSPipeline(steps=[("scaler", StandardScaler()), ("reg", final)], id_col="id", cv=3)
        pipe.fit(X, y)
        after = {k: v for k, v in final.get_params(deep=False).items() if k != "estimator"}
        assert after == before
        assert not hasattr(final, "oos_regressor_")
        assert pipe.final_estimator_ is not final
        assert pipe.final_estimator_.alpha == 0.2
        assert len(pipe.final_estimator_.oos_regressor_.models_) == 3

    def test_refit_reuses_clean_step(self, regression_data):
        X, y = regression_data
        pipe = OOSPipeline(
            steps=[("scaler", StandardScaler()), ("reg", LinearRegression())],
            id_col="id",
            cv=3,
            random_state=0,
        )
        first = pipe.fit(X, y).predict(X)
        np.testing.assert_allclose(pipe.fit(X, y).predict(X), first)


def _categorical_frame(n=120, seed=0):
    import pandas as pd

    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n), "city": rng.choice(list("abcdef"), n)})
    y = (X["city"].isin(["a", "b"]) ^ (rng.rand(n) < 0.2)).astype(int).to_numpy()
    return X, y


class TestSupervisedTransformerSteps:
    def test_target_encoder_step_raises_without_nesting(self):
        pytest.importorskip("sklearn", minversion="1.3")
        from sklearn.preprocessing import TargetEncoder

        X, y = _categorical_frame()
        pipe = OOSPipeline(
            steps=[("te", TargetEncoder()), ("clf", LogisticRegression())],
            id_col="id",
            cv=3,
            nested=False,
        )
        with np.testing.assert_raises_regex(ValueError, "fitted on the target"):
            pipe.fit(X, y)

    def test_target_encoder_step_warns_without_nesting_when_not_strict(self):
        import pytest

        pytest.importorskip("sklearn", minversion="1.3")
        from sklearn.preprocessing import TargetEncoder

        X, y = _categorical_frame()
        pipe = OOSPipeline(
            steps=[("te", TargetEncoder()), ("clf", LogisticRegression())],
            id_col="id",
            cv=3,
            strict=False,
            nested=False,
        )
        with pytest.warns(UserWarning, match="fitted on the target"):
            pipe.fit(X, y)

    def test_supervised_preprocessing_inside_final_step(self):
        """The recommended alternative: each fold model refits the encoder."""
        from sklearn.pipeline import make_pipeline

        pytest.importorskip("sklearn", minversion="1.3")
        from sklearn.preprocessing import TargetEncoder

        X, y = _categorical_frame()
        pipe = OOSPipeline(
            steps=[("clf", make_pipeline(TargetEncoder(), LogisticRegression()))],
            id_col="id",
            cv=3,
            random_state=0,
        )
        pipe.fit(X, y)
        assert pipe.predict_proba(X).shape == (len(X), 2)

    def test_unsupervised_steps_pass(self):
        from outofsample._convenience import _requires_target

        assert not _requires_target(StandardScaler())

        class _NeedsY:
            def fit(self, X, y):
                return self

        assert _requires_target(_NeedsY())


class TestPositionalIdColumn:
    @staticmethod
    def _data(as_frame, position):
        rng = np.random.RandomState(0)
        X = rng.randn(300, 3)
        y = (X[:, 0] > 0).astype(int)
        X = np.insert(X, position, rng.permutation(300), axis=1)
        return (pd.DataFrame(X, columns=list("wxyz")) if as_frame else X), y

    @pytest.mark.parametrize("nested", ["auto", True])
    @pytest.mark.parametrize("position", [0, 2])
    @pytest.mark.parametrize("as_frame", [True, False], ids=["frame", "array"])
    def test_every_step_uses_the_id_column(self, as_frame, position, nested):
        X, y = self._data(as_frame, position)
        steps = [
            ("a", StandardScaler()),
            ("b", StandardScaler()),
            ("tree", DecisionTreeClassifier(random_state=0)),
        ]
        pipe = OOSPipeline(steps, id_col=position, random_state=0, nested=nested).fit(X, y)
        ids = np.asarray(X)[:, position]
        for fitted in [t for _name, t in pipe.transformers_] + [pipe.final_estimator_]:
            assert set(fitted.id_to_fold_) == set(ids)
            assert fitted.n_features_in_ == 3
        order = np.random.RandomState(1).permutation(300)
        shuffled = X.iloc[order] if as_frame else X[order]
        np.testing.assert_array_equal(pipe.predict(shuffled), pipe.predict(X)[order])
        assert pipe.last_routing_["n_general"] == 0
        assert (pipe.predict(X) == y).mean() > 0.95

    def test_pipeline_saved_by_an_earlier_version_is_refused(self):
        X, y = self._data(False, 0)
        steps = [("a", StandardScaler()), ("tree", DecisionTreeClassifier())]
        pipe = OOSPipeline(steps, id_col=0).fit(X, y)
        del pipe._id_source_
        with pytest.raises(ValueError, match="Fit it again"):
            pipe.predict(X)
