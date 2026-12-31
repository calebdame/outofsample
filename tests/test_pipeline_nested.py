"""Nested cross-fitting of target-dependent OOSPipeline steps."""

import warnings
from inspect import signature

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import PredefinedSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from outofsample import (
    OOSCalibratedClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSPipeline,
    load_model,
    save_model,
)


def _target_encoder(**kwargs):
    pytest.importorskip("sklearn", minversion="1.3")
    from sklearn.preprocessing import TargetEncoder

    return TargetEncoder(**kwargs)


class MeanEncoder(TransformerMixin, BaseEstimator):
    """Unsmoothed target-mean encoder; passes the category code through (scaled)."""

    def fit(self, X, y):
        X = np.asarray(X)
        self.means_ = pd.Series(y).groupby(X[:, 0]).mean().to_dict()
        self.prior_ = float(np.mean(y))
        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.array([[1000.0 * v, self.means_.get(v, self.prior_)] for v in X[:, 0]])


def _three_per_category(n_cat=300, seed=0):
    """Categories with one row in each of three predefined folds, pure-noise target."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(3 * n_cat), "cat": np.repeat(np.arange(n_cat), 3)})
    y = rng.randint(0, 2, len(X))
    return X, y, PredefinedSplit(np.tile([0, 1, 2], n_cat))


# ----------------------------------------------------------------------
# Lineage tracking: every output row carries a token naming the set of
# training rows whose targets influenced it
# ----------------------------------------------------------------------

_REGISTRY: list[frozenset] = [frozenset()]
_TOKENS: dict[frozenset, int] = {frozenset(): 0}
_FOLD_OF_ROW: dict[int, int] = {}


def _token(lineage: frozenset) -> float:
    if lineage not in _TOKENS:
        _TOKENS[lineage] = len(_REGISTRY)
        _REGISTRY.append(lineage)
    return float(_TOKENS[lineage])


def _lineage(X, rows=None) -> frozenset:
    """Rows seen directly plus the lineage carried by the input tokens."""
    X = np.asarray(X)
    seen = set(X[:, 0].astype(int).tolist())
    for token in np.unique(X[:, 1]).astype(int):
        seen |= _REGISTRY[token]
    return frozenset(seen)


class LineageTransformer(TransformerMixin, BaseEstimator):
    """Target-dependent step whose output records what influenced it."""

    def fit(self, X, y):
        self.lineage_ = _lineage(X)
        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.array(
            [[row, _token(self.lineage_ | _REGISTRY[int(tok)])] for row, tok in X[:, :2]]
        )


class LineageRegressor(RegressorMixin, BaseEstimator):
    """Predicts 1.0 when anything on the row's path saw its own fold's targets."""

    def fit(self, X, y):
        self.lineage_ = _lineage(X)
        return self

    def predict(self, X):
        X = np.asarray(X)
        out = np.zeros(len(X))
        if not _FOLD_OF_ROW:
            return out
        for i, (row, tok) in enumerate(X[:, :2]):
            fold = _FOLD_OF_ROW[int(row)]
            path = self.lineage_ | _REGISTRY[int(tok)]
            out[i] = float(any(_FOLD_OF_ROW[r] == fold for r in path))
        return out


def _lineage_frame(layout, n=90, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"id": np.arange(n), "row": np.arange(n), "token": np.zeros(n)})
    kwargs = {}
    if layout == "duplicate_ids":
        X["id"] = np.arange(n) // 3
    elif layout == "group_col":
        X["grp"] = np.arange(n) // 3
        kwargs["group_col"] = "grp"
    return X, rng.randn(n), kwargs


@pytest.mark.parametrize("layout", ["unique", "duplicate_ids", "group_col"])
def test_no_model_on_a_rows_path_saw_its_folds_targets(layout):
    X, y, kwargs = _lineage_frame(layout)
    steps = [
        ("a", LineageTransformer()),
        ("b", LineageTransformer()),
        ("reg", LineageRegressor()),
    ]
    results = {}
    for nested in ("auto", False):
        pipe = OOSPipeline(
            steps, id_col="id", cv=3, random_state=0, strict=False, nested=nested, **kwargs
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pipe.fit(X, y)
        id_to_fold = pipe.final_estimator_.id_to_fold_
        _FOLD_OF_ROW.clear()
        _FOLD_OF_ROW.update({r: id_to_fold[i] for r, i in zip(X["row"], X["id"], strict=True)})
        try:
            results[nested] = pipe.predict(X)
            if nested == "auto":
                # The final fold models themselves never saw their fold
                for fold, model in enumerate(pipe.final_estimator_.models_):
                    assert all(_FOLD_OF_ROW[r] != fold for r in model.lineage_)
                # Inner chains: no fold-k chain transformer is influenced by fold k
                for fold, chain in enumerate(pipe.fold_chains_):
                    for step in chain:
                        assert all(_FOLD_OF_ROW[r] != fold for r in step.lineage_)
        finally:
            _FOLD_OF_ROW.clear()
    assert results["auto"].sum() == 0
    # The check is sensitive: plain chaining leaks through chained features
    assert results[False].sum() > 0


class TestNestedLeakage:
    def test_second_order_leak_removed(self):
        X, y, cv = _three_per_category()
        scores = {}
        for nested in ("auto", False):
            pipe = OOSPipeline(
                [("enc", MeanEncoder()), ("clf", KNeighborsClassifier(1))],
                id_col="id",
                cv=cv,
                strict=False,
                nested=nested,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                pipe.fit(X, y)
            scores[nested] = accuracy_score(y, pipe.predict(X))
        # Pure-noise target: the nested pipeline is at chance, plain chaining is not
        assert abs(scores["auto"] - 0.5) < 0.06
        assert scores[False] > 0.7

    def test_target_encoder_nested_by_default(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"id": np.arange(300), "city": rng.choice(list("abcdefgh"), 300)})
        y = rng.randint(0, 2, 300)
        pipe = OOSPipeline(
            [("te", _target_encoder()), ("clf", LogisticRegression())],
            id_col="id",
            cv=3,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pipe.fit(X, y)
            proba = pipe.predict_proba(X)
        assert pipe.nested_from_ == 0
        assert len(pipe.fold_chains_) == 3
        assert proba.shape == (300, 2)


class TestNestedPrediction:
    def _fit(self, steps, X, y, **kwargs):
        pipe = OOSPipeline(steps, id_col="id", cv=3, random_state=0, **kwargs)
        return pipe.fit(X, y)

    def test_training_rows_match_fit_time_oos(self):
        X, y, _cv = _three_per_category(n_cat=60)
        X["noise"] = np.random.RandomState(1).randn(len(X))
        pipe = self._fit(
            [("scale", StandardScaler()), ("enc", MeanEncoder()), ("clf", LogisticRegression())],
            X,
            y,
        )
        # The unsupervised prefix step is not nested
        assert pipe.nested_from_ == 1
        oos = pipe.final_estimator_.get_oos_predictions()
        order = np.argsort(oos["ids"])
        np.testing.assert_allclose(
            pipe.predict_proba(X)[:, 1], oos["probabilities"][order][:, 1], atol=1e-12
        )

    def test_unseen_ids_use_general_chain(self):
        X, y, _cv = _three_per_category(n_cat=60)
        pipe = self._fit([("enc", MeanEncoder()), ("clf", LogisticRegression())], X, y)
        new = X.assign(id=X["id"] + 10_000)
        features = pipe.transformers_[0][1].general_model_.transform(new[["cat"]])
        expected = pipe.final_estimator_.general_model_.predict_proba(
            pd.DataFrame(features, columns=["enc_0", "enc_1"])
        )
        np.testing.assert_allclose(pipe.predict_proba(new), expected)

    def test_mixed_seen_and_unseen_rows(self):
        X, y, _cv = _three_per_category(n_cat=60)
        pipe = self._fit([("enc", MeanEncoder()), ("clf", LogisticRegression())], X, y)
        new = X.assign(id=X["id"] + 10_000)
        both = pd.concat([X.iloc[::2], new.iloc[1::2]]).sample(frac=1, random_state=0)
        expected = pd.Series(
            np.concatenate([pipe.predict(X.iloc[::2]), pipe.predict(new.iloc[1::2])]),
            index=np.concatenate([X.index[::2], new.index[1::2]]),
        )
        np.testing.assert_array_equal(pipe.predict(both), expected.loc[both.index].to_numpy())

    def test_ndarray_input(self):
        X, y, _cv = _three_per_category(n_cat=60)
        arr = X[["cat"]].to_numpy()
        pipe = OOSPipeline(
            [("enc", MeanEncoder()), ("clf", LogisticRegression())], id_col=None, cv=3
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pipe.fit(arr, y)
            preds = pipe.predict(arr)
        oos = pipe.final_estimator_.get_oos_predictions()
        np.testing.assert_array_equal(preds, oos["predictions"][np.argsort(oos["ids"])])

    def test_select_k_best_needs_nested_true(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(120, 6), columns=[f"f{i}" for i in range(6)])
        X.insert(0, "id", np.arange(120))
        y = rng.randint(0, 2, 120)
        steps = [("kbest", SelectKBest(f_classif, k=2)), ("clf", LogisticRegression())]
        auto = self._fit(steps, X, y)
        if signature(SelectKBest.fit).parameters["y"].default is None:
            assert auto.nested_from_ is None and auto.fold_chains_ == []
        else:  # y is a required argument in older scikit-learn versions
            assert auto.nested_from_ == 0
        forced = self._fit(steps, X, y, nested=True)
        assert forced.nested_from_ == 0 and len(forced.fold_chains_) == 3
        assert forced.predict(X).shape == (120,)

    def test_regression_pipeline(self):
        X, _y, _cv = _three_per_category(n_cat=60)
        y = np.random.RandomState(0).randn(len(X))
        pipe = self._fit([("enc", MeanEncoder()), ("reg", LinearRegression())], X, y)
        assert pipe.predict(X).shape == (len(X),)
        assert np.isfinite(pipe.score(X, y))


class TestNestingUnavailable:
    @pytest.mark.parametrize(
        "final",
        [
            lambda: OOSCalibratedClassifier(LogisticRegression()),
            lambda: OOSConformalClassifier(LogisticRegression()),
            lambda: OOSConformalQuantileRegressor(
                LinearRegression(),
                lower_estimator=LinearRegression(),
                upper_estimator=LinearRegression(),
            ),
        ],
        ids=["calibrated", "sets", "cqr"],
    )
    def test_composite_final_raises_under_strict(self, final):
        X, y, _cv = _three_per_category(n_cat=60)
        steps = [("enc", MeanEncoder()), ("clf", final())]
        with pytest.raises(ValueError, match="nesting is not supported"):
            OOSPipeline(steps, id_col="id", cv=3).fit(X, y)
        with pytest.warns(UserWarning, match="nesting is not supported"):
            OOSPipeline(steps, id_col="id", cv=3, strict=False).fit(X, y)
        with pytest.raises(ValueError, match="nested=True is not supported"):
            OOSPipeline(steps, id_col="id", cv=3, nested=True).fit(X, y)

    def test_partial_splitter_cannot_nest(self):
        from sklearn.model_selection import ShuffleSplit

        X, y, _cv = _three_per_category(n_cat=60)
        steps = [("enc", MeanEncoder()), ("clf", LogisticRegression())]
        cv = ShuffleSplit(n_splits=2, test_size=0.3, random_state=0)
        with pytest.raises(ValueError, match="nested=True is not supported"):
            OOSPipeline(steps, id_col="id", cv=cv, nested=True).fit(X, y)

    def test_invalid_nested_value(self):
        X, y, _cv = _three_per_category(n_cat=20)
        with pytest.raises(ValueError, match="nested must be"):
            OOSPipeline([("clf", LogisticRegression())], nested="yes").fit(X, y)


class TestNestedPersistence:
    def test_roundtrip(self, tmp_path):
        X, y, _cv = _three_per_category(n_cat=60)
        pipe = OOSPipeline(
            [("enc", MeanEncoder()), ("clf", LogisticRegression())], id_col="id", cv=3
        ).fit(X, y)
        save_model(pipe, tmp_path, name="p", version="v1")
        loaded = load_model(tmp_path, name="p", version="v1")
        assert loaded.nested_from_ == 0 and len(loaded.fold_chains_) == 3
        new = X.assign(id=X["id"] + 10_000)
        for data in (X, new):
            np.testing.assert_allclose(loaded.predict_proba(data), pipe.predict_proba(data))

    def test_skops_roundtrip(self, tmp_path):
        pytest.importorskip("skops")
        X, y, _cv = _three_per_category(n_cat=60)
        pipe = OOSPipeline(
            [("enc", _target_encoder(random_state=0)), ("clf", LogisticRegression())],
            id_col="id",
            cv=3,
        ).fit(X, y)
        path = save_model(pipe, tmp_path, name="p", format="skops")
        assert not list(path.rglob("*.joblib"))
        loaded = load_model(tmp_path, name="p", version="v1")
        assert loaded.nested_from_ == 0 and len(loaded.fold_chains_) == 3
        new = X.assign(id=X["id"] + 10_000)
        for data in (X, new):
            np.testing.assert_allclose(loaded.predict_proba(data), pipe.predict_proba(data))

    def test_legacy_artifact_without_nesting_state(self, tmp_path):
        X, y, _cv = _three_per_category(n_cat=60)
        pipe = OOSPipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression())], id_col="id", cv=3
        ).fit(X, y)
        save_model(pipe, tmp_path, name="p", version="v1")
        # Simulate an artifact written before nested cross-fitting existed
        state_path = next(tmp_path.rglob("state.joblib"))
        state = joblib.load(state_path)
        state["params"].pop("nested")
        state.pop("nested_from", None)
        joblib.dump(state, state_path)
        for path in tmp_path.rglob("fold_chains.joblib"):
            path.unlink()
        loaded = load_model(tmp_path, name="p", version="v1")
        np.testing.assert_allclose(loaded.predict_proba(X), pipe.predict_proba(X))
