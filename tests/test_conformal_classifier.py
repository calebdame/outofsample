"""Tests for OOSConformalClassifier (conformal prediction sets)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from outofsample import OOSConformalClassifier, OOSPipeline, load_model, save_model
from outofsample._conformal_classifier import class_scores
from outofsample._refresh import stable_uniforms


def _data(n=4000, seed=0):
    X, y = make_classification(
        n,
        8,
        n_informative=5,
        n_classes=4,
        n_clusters_per_class=1,
        flip_y=0.1,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["id"] = np.arange(n)
    half = n // 2
    train, test = df.iloc[:half], df.iloc[half:].assign(id=lambda d: d["id"] + 10**6)
    return train, y[:half], test, y[half:]


def _lr():
    return LogisticRegression(max_iter=500)


@pytest.fixture(scope="module")
def data():
    return _data()


class TestScores:
    def test_lac(self):
        p = np.array([[0.7, 0.2, 0.1]])
        np.testing.assert_allclose(class_scores(p, "lac"), [[0.3, 0.8, 0.9]])

    def test_aps_cumulative_mass(self):
        p = np.array([[0.2, 0.5, 0.3]])
        np.testing.assert_allclose(class_scores(p, "aps"), [[0.8, 0.0, 0.5]])

    def test_aps_randomized(self):
        p = np.array([[0.2, 0.5, 0.3]])
        np.testing.assert_allclose(class_scores(p, "aps", np.array([0.5])), [[0.9, 0.25, 0.65]])

    def test_raps_penalty(self):
        p = np.array([[0.2, 0.5, 0.3]])
        scores = class_scores(p, "raps", lam=0.1, k_reg=1)
        np.testing.assert_allclose(scores, [[1.0, 0.0, 0.6]])

    def test_ties_broken_by_column(self):
        p = np.array([[0.5, 0.5]])
        np.testing.assert_allclose(class_scores(p, "aps"), [[0.0, 0.5]])


class TestCoverage:
    @pytest.mark.parametrize(
        ("method", "randomized"),
        [("lac", False), ("aps", False), ("aps", True), ("raps", False), ("raps", True)],
    )
    def test_marginal_coverage(self, data, method, randomized):
        train, y_train, test, y_test = data
        model = OOSConformalClassifier(
            _lr(), method=method, randomized=randomized, lam=0.1, alpha=0.1, random_state=0
        ).fit(train, y_train)
        assert 0.87 <= model.coverage(test, y_test) <= 0.95  # new data
        assert 0.87 <= model.coverage(train, y_train) <= 0.95  # training rows (OOS)

    def test_any_alpha_at_predict_time(self, data):
        train, y_train, test, y_test = data
        model = OOSConformalClassifier(_lr(), alpha=0.1, random_state=0).fit(train, y_train)
        assert 0.77 <= model.coverage(test, y_test, alpha=0.2) <= 0.9
        assert model.set_size(test, alpha=0.2).mean() < model.set_size(test).mean()

    def test_raps_shrinks_large_sets(self, data):
        train, y_train, test, _ = data
        aps = OOSConformalClassifier(_lr(), method="aps", randomized=True, random_state=0)
        raps = OOSConformalClassifier(
            _lr(), method="raps", randomized=True, lam=0.5, k_reg=1, random_state=0
        )
        sizes_aps = aps.fit(train, y_train).set_size(test)
        sizes_raps = raps.fit(train, y_train).set_size(test)
        # The rank penalty trims the tail of large sets (not necessarily the mean)
        assert sizes_raps.max() <= sizes_aps.max()
        assert (sizes_raps >= 3).mean() < (sizes_aps >= 3).mean()

    def test_mondrian_class_conditional(self):
        # Imbalanced classes: marginal coverage can hide a starved class
        X, y = make_classification(
            5000,
            6,
            n_informative=4,
            n_classes=3,
            weights=[0.7, 0.2, 0.1],
            flip_y=0.15,
            random_state=1,
        )
        df = pd.DataFrame(X)
        df["id"] = np.arange(5000)
        train, test = df.iloc[:2500], df.iloc[2500:].assign(id=lambda d: d["id"] + 10**6)
        y_train, y_test = y[:2500], y[2500:]
        model = OOSConformalClassifier(_lr(), mondrian="class", random_state=0)
        sets = model.fit(train, y_train).predict_set(test)
        for c in range(3):
            assert sets[y_test == c, c].mean() >= 0.84  # standard deviation 0.02
        assert model.quantiles_.shape == (5, 3)


class TestRouting:
    def test_training_rows_use_cross_fold_threshold(self, data):
        train, y_train, _, _ = data
        model = OOSConformalClassifier(_lr(), method="lac", random_state=0).fit(train, y_train)
        fold0 = model.oos_classifier_.oos_index_[0]
        rows = train.iloc[fold0]
        probs = model.oos_classifier_.models_[0].predict_proba(rows.drop(columns="id"))
        expected = (1 - probs) <= model.quantiles_[0]
        expected[~expected.any(axis=1), probs[~expected.any(axis=1)].argmax(axis=1)] = True
        np.testing.assert_array_equal(model.predict_set(rows), expected)
        # The fold-0 threshold excludes fold-0 scores
        others = model.conformal_scores_[model._score_fold_indices_ != 0]
        n = len(others)
        k = int(np.ceil((n + 1) * 0.9))
        assert model.quantiles_[0] == pytest.approx(np.sort(others)[k - 1])

    def test_unseen_rows_use_general_threshold(self, data):
        train, y_train, test, _ = data
        model = OOSConformalClassifier(_lr(), method="lac", allow_empty=True, random_state=0).fit(
            train, y_train
        )
        probs = model.oos_classifier_.general_model_.predict_proba(test.drop(columns="id"))
        np.testing.assert_array_equal(
            model.predict_set(test), (1 - probs) <= model.general_quantile_
        )

    def test_nonempty_sets_by_default(self, data):
        train, y_train, test, _ = data
        model = OOSConformalClassifier(_lr(), method="lac", alpha=0.4, random_state=0)
        assert model.fit(train, y_train).set_size(test).min() >= 1

    def test_return_labels_and_string_classes(self, data):
        train, y_train, test, _ = data
        labels = np.array(["a", "b", "c", "d"])[y_train]
        model = OOSConformalClassifier(_lr(), random_state=0).fit(train, labels)
        sets = model.predict_set(test.head(4), return_labels=True)
        mask = model.predict_set(test.head(4))
        for row, m in zip(sets, mask, strict=True):
            np.testing.assert_array_equal(row, model.classes_[m])
        assert model.coverage(train, labels) > 0.85

    def test_randomized_is_reproducible(self, data):
        train, y_train, test, _ = data
        model = OOSConformalClassifier(_lr(), randomized=True, random_state=3).fit(train, y_train)
        np.testing.assert_array_equal(model.predict_set(test), model.predict_set(test))


class TestConfidentModel:
    """A forest gives most rows a probability of exactly 1.0."""

    @staticmethod
    def _fit(separation=6, **kwargs):
        rng = np.random.RandomState(0)
        y = rng.randint(0, 12, 1500)
        X = pd.DataFrame(rng.randn(1500, 6), columns=list("abcdef"))
        X["a"] += separation * (y % 4)
        X["b"] += separation * (y // 4)
        X["id"] = np.arange(1500)
        forest = RandomForestClassifier(50, max_features=None, random_state=0)
        model = OOSConformalClassifier(forest, random_state=0, **kwargs).fit(X[:900], y[:900])
        return model, X[900:], y[900:]

    @pytest.mark.parametrize("randomized", [False, True])
    @pytest.mark.parametrize("method", ["aps", "raps"])
    def test_sets_are_small(self, method, randomized):
        model, X, y = self._fit(method=method, randomized=randomized)
        assert np.mean(model.oos_classifier_.predict_proba(X).max(axis=1) == 1) > 0.3
        assert model.set_size(X).mean() < 1.3
        assert model.coverage(X, y) > 0.9

    def test_sets_grow_with_the_coverage(self):
        model, X, _y = self._fit(separation=2)
        sizes = [model.set_size(X, alpha=a).mean() for a in (0.2, 0.05, 0.01)]
        assert sizes == sorted(sizes) and sizes[-1] > sizes[0]

    def test_model_saved_with_the_old_scores(self):
        """1.1.0 stored calibration scores that include the label's own mass."""
        model, X, _y = self._fit()
        del model._own_mass_, model._draw_seed_
        probs = model.predict_proba(X)
        expected = class_scores(probs, "aps", 1.0) <= model.general_quantile_
        expected[~expected.any(axis=1), :] = False
        sets = model.predict_set(X)
        np.testing.assert_array_equal(sets[expected.any(axis=1)], expected[expected.any(axis=1)])


class TestRandomDraws:
    """The draw of a row is a function of its ID and the seed."""

    def test_one_by_one_equals_batch(self, data, tmp_path):
        train, y_train, test, _ = data
        model = OOSConformalClassifier(_lr(), randomized=True, random_state=3).fit(train, y_train)
        batch = model.predict_set(test[:50])
        single = np.vstack([model.predict_set(test[i : i + 1]) for i in range(50)])
        np.testing.assert_array_equal(single, batch)
        order = np.random.RandomState(0).permutation(50)
        np.testing.assert_array_equal(model.predict_set(test[:50].iloc[order]), batch[order])
        save_model(model, tmp_path)
        np.testing.assert_array_equal(load_model(tmp_path).predict_set(test[:50]), batch)

    def test_coverage_of_rows_scored_alone(self, data):
        train, y_train, test, y_test = data
        for seed in range(5):
            model = OOSConformalClassifier(_lr(), randomized=True, random_state=seed)
            model.fit(train, y_train)
            single = [
                model.coverage(test[i : i + 1], y_test[i : i + 1]) for i in range(0, len(test), 3)
            ]
            assert 0.84 < np.mean(single) < 0.97

    @pytest.mark.parametrize("random_state", [None, np.random.RandomState(0), np.int64(4)])
    def test_random_state_types(self, data, random_state):
        train, y_train, test, _ = data
        kwargs = {"randomized": True, "random_state": random_state}
        model = OOSConformalClassifier(_lr(), **kwargs).fit(train, y_train)
        np.testing.assert_array_equal(model.predict_set(test), model.predict_set(test))
        if random_state is None:
            other = OOSConformalClassifier(_lr(), **kwargs).fit(train, y_train)
            assert other._draw_seed_ != model._draw_seed_

    @pytest.mark.parametrize(
        "ids",
        [
            np.arange(20_000),
            np.array([f"r{i}" for i in range(20_000)], dtype=object),
            pd.date_range("2000", periods=20_000, freq="h"),
        ],
        ids=["int", "str", "datetime"],
    )
    def test_draws_are_uniform_and_independent(self, ids):
        u, v = stable_uniforms(ids, 0), stable_uniforms(ids, 1)
        assert stats.kstest(u, "uniform").pvalue > 0.001
        assert abs(np.corrcoef(u, v)[0, 1]) < 0.03
        assert abs(np.corrcoef(u[1:], u[:-1])[0, 1]) < 0.03
        assert u.min() >= 0 and u.max() < 1

    def test_draws_are_stable_across_versions(self):
        """Pinned: a stored model must give the same sets in every environment."""
        np.testing.assert_allclose(
            stable_uniforms(np.array([1, 2]), 7),
            [0.2362090445178051, 0.35222845242170286],
            rtol=0,
            atol=1e-15,
        )


class TestValidation:
    @pytest.mark.parametrize(
        "params",
        [
            {"method": "bogus"},
            {"alpha": 0},
            {"alpha": True},
            {"mondrian": "feature"},
            {"lam": -1},
            {"k_reg": 1.5},
            {"method": "lac", "randomized": True},
        ],
    )
    def test_invalid_params(self, data, params):
        train, y_train, _, _ = data
        with pytest.raises(ValueError):
            OOSConformalClassifier(_lr(), **params).fit(train, y_train)

    def test_requires_predict_proba(self, data):
        train, y_train, _, _ = data
        with pytest.raises(ValueError, match="predict_proba"):
            OOSConformalClassifier(SVC(), cv=2).fit(train.head(200), y_train[:200])

    def test_small_class_is_always_included(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"id": np.arange(300), "f": rng.normal(size=300)})
        y = np.zeros(300, dtype=int)
        y[:4] = 1
        model = OOSConformalClassifier(_lr(), mondrian="class", cv=2, random_state=0)
        with pytest.warns(UserWarning, match="always included"):
            model.fit(X, y)
        assert model.predict_set(X)[:, 1].all()


class TestIntegration:
    def test_persistence_roundtrip(self, tmp_path, data):
        train, y_train, test, _ = data
        model = OOSConformalClassifier(
            _lr(), method="raps", randomized=True, mondrian="class", random_state=0
        ).fit(train, y_train)
        save_model(model, tmp_path)
        loaded = load_model(tmp_path)
        both = pd.concat([train.head(100), test.head(100)])
        np.testing.assert_array_equal(loaded.predict_set(both), model.predict_set(both))
        np.testing.assert_array_equal(
            loaded.predict_set(both, alpha=0.3), model.predict_set(both, alpha=0.3)
        )

    def test_pipeline_final_step(self, data):
        train, y_train, test, y_test = data
        pipe = OOSPipeline(
            [("scale", StandardScaler()), ("sets", OOSConformalClassifier(_lr()))],
            cv=4,
            random_state=0,
        ).fit(train, y_train)
        assert pipe.predict_set(test).shape == (len(test), 4)
        assert pipe.set_size(test).min() >= 1
        assert 0.85 <= pipe.coverage(test, y_test) <= 0.97
