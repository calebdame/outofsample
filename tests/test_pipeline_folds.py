"""OOSPipeline fits every step inside each fold."""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import PredefinedSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSPUClassifier,
    OOSRegressor,
    OOSStackingClassifier,
    load_model,
    save_model,
)

K = {"cv": 4, "random_state": 0}


def _one_hot():
    name = "sparse_output"
    if name not in inspect.signature(OneHotEncoder).parameters:
        name = "sparse"  # scikit-learn 1.2 accepts both
    return OneHotEncoder(handle_unknown="ignore", **{name: False})


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(400, 12), columns=[f"f{i}" for i in range(12)])
    X["id"] = np.arange(400)
    signal = X[["f0", "f1", "f2"]].sum(axis=1).to_numpy()
    return X, (signal + 0.3 * rng.randn(400) > 0).astype(int), signal + 0.3 * rng.randn(400)


STEPS = [
    ("scale", StandardScaler()),
    ("pca", PCA(random_state=0)),
    ("lr", LogisticRegression()),
]


class TestSameAsScikitLearnPipeline:
    """The features of all folds and of the general model line up."""

    def test_plain_estimator(self, data):
        X, y, _ = data
        pipe = OOSPipeline(STEPS, **K).fit(X, y)
        expected = OOSClassifier(Pipeline(STEPS), **K).fit(X, y)
        both = pd.concat([X, X.assign(id=X["id"] + 1000)])
        np.testing.assert_allclose(pipe.predict_proba(both), expected.predict_proba(both))
        assert pipe.cv_results_ == expected.cv_results_
        # An isotropic PCA has arbitrary axes, which differ between folds
        assert pipe.score(X, y) > 0.9
        assert pipe.score(X.assign(id=X["id"] + 1000), y) > 0.9

    @pytest.mark.parametrize("wrapper", [OOSCalibratedClassifier, OOSConformalClassifier])
    def test_classification_wrappers(self, data, wrapper):
        X, y, _ = data
        pipe = OOSPipeline([*STEPS[:-1], ("w", wrapper(LogisticRegression()))], **K)
        expected = wrapper(Pipeline(STEPS), **K).fit(X, y)
        pipe.fit(X, y)
        np.testing.assert_allclose(pipe.predict_proba(X), expected.predict_proba(X))

    @pytest.mark.parametrize("method", ["elkan-noto", "bagging"])
    def test_pu(self, data, method):
        X, y, _ = data
        s = np.where(X["id"] % 2, y, 0)
        kwargs = {"method": method, "n_bags": 8}
        pipe = OOSPipeline(
            [*STEPS[:-1], ("pu", OOSPUClassifier(LogisticRegression(), **kwargs))], **K
        ).fit(X, s)
        expected = OOSPUClassifier(Pipeline(STEPS), **kwargs, **K).fit(X, s)
        np.testing.assert_allclose(pipe.predict_proba(X), expected.predict_proba(X))

    def test_weighted_pu(self, data):
        """Stage 2 passes sample weights, which an sklearn Pipeline cannot route."""
        X, y, _ = data
        final = OOSPUClassifier(LogisticRegression(), method="weighted")
        pipe = OOSPipeline([*STEPS[:-1], ("pu", final)], **K).fit(X, np.where(X["id"] % 2, y, 0))
        assert roc_auc_score(y, pipe.predict_proba(X)[:, 1]) > 0.9
        assert pipe.last_routing_["n_general"] == 0

    def test_stacking(self, data):
        X, y, _ = data
        base = [("lr", LogisticRegression()), ("knn", KNeighborsClassifier())]
        pipe = OOSPipeline([*STEPS[:-1], ("st", OOSStackingClassifier(base))], **K).fit(X, y)
        chains = [(name, Pipeline([*STEPS[:-1], (name, est)])) for name, est in base]
        expected = OOSStackingClassifier(chains, **K).fit(X, y)
        np.testing.assert_allclose(pipe.predict_proba(X), expected.predict_proba(X))
        with pytest.raises(ValueError, match="passthrough"):
            pipe.set_params(st__passthrough=True).fit(X, y)

    @pytest.mark.parametrize("normalize", [False, True])
    def test_conformal(self, data, normalize):
        X, _, y = data
        steps = [("scale", StandardScaler()), ("pca", PCA(random_state=0))]
        kwargs = {"normalize": normalize}
        final = OOSConformalRegressor(LinearRegression(), **kwargs)
        pipe = OOSPipeline([*steps, ("cf", final)], **K).fit(X, y)
        if normalize:
            trees = ExtraTreesRegressor(50, max_depth=8, random_state=0)
            kwargs["normalize_estimator"] = Pipeline([*steps, ("cf", trees)])
        expected = OOSConformalRegressor(
            Pipeline([*steps, ("cf", LinearRegression())]), **kwargs, **K
        ).fit(X, y)
        np.testing.assert_allclose(pipe.predict_interval(X), expected.predict_interval(X))
        assert pipe.coverage(X, y) >= 0.88

    def test_cqr(self, data):
        X, _, y = data
        final = OOSConformalQuantileRegressor(QuantileRegressor(alpha=0, solver="highs"), alpha=0.2)
        pipe = OOSPipeline([("scale", StandardScaler()), ("cqr", final)], **K).fit(X, y)
        assert 0.75 < pipe.coverage(X, y) < 0.88
        lower = pipe.final_estimator_.lower_regressor_.models_[0][-1]
        assert lower.quantile == pytest.approx(0.1)


def test_categories_missing_from_a_fold():
    """One-hot columns of the folds used to mean different categories."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"id": np.arange(300), "c": rng.choice(list("xyz"), 300)})
    X.loc[:2, "c"] = ["rare0", "rare1", "rare2"]
    y = (X["c"] == "x").astype(int).to_numpy()
    fold = np.where(np.arange(300) < 3, np.arange(300), np.arange(300) % 3)
    pipe = OOSPipeline(
        [("onehot", _one_hot()), ("lr", LogisticRegression())], cv=PredefinedSplit(fold)
    ).fit(X, y)
    assert (pipe.predict(X) == y)[3:].all()
    assert (pipe.predict(X.assign(id=X["id"] + 1000)) == y)[3:].all()


def test_string_output_between_steps():
    from sklearn.impute import SimpleImputer

    rng = np.random.RandomState(0)
    X = pd.DataFrame({"id": np.arange(200), "c": rng.choice(["x", "y", "z", np.nan], 200)})
    X["c"] = X["c"].astype(object).where(X["c"] != "nan", np.nan)
    y = (X["c"] == "x").astype(int).to_numpy()
    steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", _one_hot()),
        ("lr", LogisticRegression()),
    ]
    assert OOSPipeline(steps, **K).fit(X, y).score(X, y) == 1.0


class MeanEncoder(TransformerMixin, BaseEstimator):
    """Target-mean encoder without cross-fitting."""

    def fit(self, X, y):
        column = np.asarray(X)[:, 0]
        self.means_ = pd.Series(np.asarray(y)).groupby(column).mean().to_dict()
        self.prior_ = float(np.mean(y))
        return self

    def transform(self, X):
        return np.array([[self.means_.get(v, self.prior_)] for v in np.asarray(X)[:, 0]])


def _target_encoder():
    pytest.importorskip("sklearn", minversion="1.3")
    from sklearn.preprocessing import TargetEncoder

    if inspect.signature(TargetEncoder).parameters["random_state"].default == "deprecated":
        return TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return TargetEncoder(random_state=0)


ENCODERS = {
    "own_encoder": MeanEncoder,
    "target_encoder": _target_encoder,
    "in_pipeline": lambda: make_pipeline(_target_encoder(), StandardScaler()),
    "in_column_transformer": lambda: ColumnTransformer(
        [("te", _target_encoder(), ["cat"]), ("num", StandardScaler(), ["x"])]
    ),
}


class TestStepsThatUseTheTarget:
    """Noise target, high-cardinality category: an honest AUC is 0.5."""

    @pytest.mark.parametrize(
        ("encoder", "final"),
        [
            ("own_encoder", "plain"),
            ("target_encoder", "calibrated"),
            ("in_pipeline", "plain"),
            ("in_column_transformer", "calibrated"),
        ],
    )
    def test_noise_at_chance(self, encoder, final):
        aucs = []
        for seed in range(8):
            rng = np.random.RandomState(seed)
            X = pd.DataFrame(
                {"id": np.arange(600), "cat": rng.randint(0, 150, 600), "x": rng.randn(600)}
            )
            y = rng.permutation(np.arange(600) % 2)
            last = LogisticRegression()
            if final == "calibrated":
                last = OOSCalibratedClassifier(last)
            pipe = OOSPipeline(
                [("enc", ENCODERS[encoder]()), ("clf", last)], cv=4, random_state=seed
            ).fit(X, y)
            aucs.append(roc_auc_score(y, pipe.predict_proba(X)[:, 1]))
        assert np.mean(aucs) < 0.52

    def test_encoder_cross_fits_the_training_features(self):
        """``TargetEncoder.fit_transform`` is not ``fit().transform()``."""
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"id": np.arange(400), "cat": rng.randint(0, 80, 400)})
        y = rng.permutation(np.arange(400) % 2)
        steps = [("enc", _target_encoder()), ("lr", LogisticRegression())]
        pipe = OOSPipeline(steps, **K).fit(X, y)
        expected = OOSClassifier(Pipeline(steps), **K).fit(X, y)
        np.testing.assert_allclose(pipe.predict_proba(X), expected.predict_proba(X))

    def test_feature_selection(self):
        """Selecting on all rows first gives an AUC far above 0.5 here."""
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(100, 2000)).rename(columns=str)
        X["id"] = np.arange(100)
        y = np.arange(100) % 2
        steps = [("select", SelectKBest(f_classif, k=10)), ("lr", LogisticRegression())]
        auc = roc_auc_score(y, OOSPipeline(steps, **K).fit(X, y).predict_proba(X)[:, 1])
        assert auc < 0.6


# ----------------------------------------------------------------------
# Lineage: which training rows influenced a prediction
# ----------------------------------------------------------------------


class RecordingScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.rows_ = frozenset(np.asarray(X)[:, 0].astype(int).tolist())
        return self

    def transform(self, X):
        return np.asarray(X)


class RecordingRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.rows_ = frozenset(np.asarray(X)[:, 0].astype(int).tolist())
        return self

    def predict(self, X):
        return np.zeros(len(X))


@pytest.mark.parametrize("layout", ["unique", "duplicate_ids", "group_col"])
def test_no_step_saw_the_fold_it_scores(layout):
    X = pd.DataFrame({"row": np.arange(90), "id": np.arange(90)})
    kwargs = {}
    unit = np.arange(90) if layout == "unique" else np.arange(90) // 3
    if layout == "duplicate_ids":
        X["id"] = unit
    elif layout == "group_col":
        X["grp"] = unit
        kwargs["group_col"] = "grp"
    steps = [("a", RecordingScaler()), ("b", RecordingScaler()), ("reg", RecordingRegressor())]
    pipe = OOSPipeline(steps, cv=3, random_state=0, **kwargs)
    with pytest.warns() if layout == "duplicate_ids" else pytest.MonkeyPatch.context():
        pipe.fit(X, np.random.RandomState(0).randn(90))
    final = pipe.final_estimator_
    for model, held_out in zip(final.models_, final.oos_index_, strict=True):
        for _name, step in model.steps:
            assert not set(unit[held_out]) & {unit[row] for row in step.rows_}
            assert len(step.rows_) == 90 - len(held_out)
    assert all(len(step.rows_) == 90 for _name, step in final.general_model_.steps)


class TestDetails:
    def test_sample_weight_reaches_the_last_step(self, data):
        X, y, _ = data
        weight = np.where(y == 1, 10.0, 1.0)
        steps = [("scale", StandardScaler()), ("lr", LogisticRegression())]
        weighted = OOSPipeline(steps, **K).fit(X, y, sample_weight=weight).predict_proba(X)
        plain = OOSPipeline(steps, **K).fit(X, y).predict_proba(X)
        assert weighted[:, 1].mean() > plain[:, 1].mean() + 0.02

    def test_attributes_of_the_last_step(self, data):
        X, y, _ = data
        steps = [("scale", StandardScaler()), ("rf", RandomForestClassifier(5, random_state=0))]
        pipe = OOSPipeline(steps, **K).fit(X, y)
        assert len(pipe.final_estimator_.feature_importances_) == 12
        pipe = OOSPipeline([steps[0], ("lr", LogisticRegression())], **K).fit(X, y)
        assert pipe.final_estimator_.coef_.shape == (1, 12)

    def test_passthrough_step_and_untouched_objects(self, data):
        X, y, _ = data
        scaler, lr = StandardScaler(), LogisticRegression()
        pipe = OOSPipeline([("none", "passthrough"), ("s", scaler), ("lr", lr)], **K).fit(X, y)
        assert pipe.score(X, y) > 0.9
        assert not hasattr(scaler, "mean_") and not hasattr(lr, "coef_")

    def test_mondrian_by_a_column_that_a_step_encodes(self, tmp_path):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"x": rng.randn(1000), "region": rng.choice(["a", "b"], 1000)})
        X["id"] = np.arange(1000)
        noise = np.where(X["region"] == "a", 0.2, 2.0)
        y = X["x"].to_numpy() + 3 * (X["region"] == "b") + noise * rng.randn(1000)
        encode = ColumnTransformer([("oh", _one_hot(), ["region"])], remainder="passthrough")
        final = OOSConformalRegressor(LinearRegression(), mondrian="region")
        pipe = OOSPipeline([("encode", encode), ("cf", final)], **K).fit(X, y)
        width = pipe.interval_width(X)
        assert width[X["region"] == "b"].mean() > 5 * width[X["region"] == "a"].mean()
        save_model(pipe, tmp_path)
        np.testing.assert_allclose(load_model(tmp_path).interval_width(X), width)

    @pytest.mark.parametrize("fmt", ["joblib", "skops"])
    def test_save_and_load(self, data, fmt, tmp_path):
        if fmt == "skops":
            pytest.importorskip("skops")
        X, y, _ = data
        steps = [
            ("scale", StandardScaler()),
            ("cal", OOSCalibratedClassifier(LogisticRegression())),
        ]
        pipe = OOSPipeline(steps, **K).fit(X, y)
        path = save_model(pipe, tmp_path, format=fmt)
        if fmt == "skops":
            assert not list(path.rglob("*.joblib"))
        loaded = load_model(tmp_path)
        np.testing.assert_allclose(loaded.predict_proba(X), pipe.predict_proba(X))
        assert [name for name, _step in loaded.steps] == ["scale", "cal"]
        # The loaded pipeline can be fitted again
        np.testing.assert_allclose(loaded.fit(X, y).predict_proba(X), pipe.predict_proba(X))

    def test_regression(self, data):
        X, _, y = data
        steps = [("scale", StandardScaler()), ("lr", LinearRegression())]
        pipe = OOSPipeline(steps, **K).fit(X, y)
        expected = OOSRegressor(LinearRegression(), **K).fit(X, y)
        np.testing.assert_allclose(pipe.predict(X), expected.predict(X))
