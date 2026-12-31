"""``id_col=None``: rows are recognized by their content."""

import io
import warnings
from functools import cache

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from test_noise_matrix import WRAPPERS, noise_data

from outofsample import (
    OOSClassifier,
    OOSPipeline,
    OOSRegressor,
    OOSTransformer,
    load_model,
    routing_report,
    save_model,
)
from outofsample._fingerprint import content_ids


def _fit(wrapper, X, y, **kwargs):
    make, score = WRAPPERS[wrapper]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return make(id_col=None, cv=5, random_state=0, **kwargs).fit(X, y), score


def _frame(seed=0):
    X, y = noise_data("int", grouped=False, seed=seed)
    return X.drop(columns="id"), y


def _model(X, y, **kwargs):
    return OOSClassifier(
        DecisionTreeClassifier(random_state=0), id_col=None, random_state=0, **kwargs
    ).fit(X, y)


@pytest.mark.parametrize("container", ["frame", "array"])
@pytest.mark.parametrize("wrapper", WRAPPERS)
class TestEveryWrapper:
    @staticmethod
    @cache
    def _fitted(wrapper, container):
        """Data, a way to take rows of it, and a model that the tests do not change."""
        X, y = _frame()

        def take(data, rows):
            return data[rows] if container == "array" else data.iloc[rows]

        X = X.to_numpy() if container == "array" else X
        return X, y, take, *_fit(wrapper, X, y)

    def test_reordered_rows_and_subsets(self, wrapper, container):
        X, y, take, model, score = self._fitted(wrapper, container)
        full = score(model, X)
        assert roc_auc_score(y, full) < 0.65
        order = np.random.RandomState(1).permutation(240)
        np.testing.assert_allclose(score(model, take(X, order)), full[order])
        assert model.last_routing_["n_general"] == 0
        np.testing.assert_allclose(score(model, take(X, slice(100, None))), full[100:])
        assert routing_report(model, take(X, slice(100, None)))["n_general"] == 0
        if container == "frame":
            shuffled = X.iloc[order].reset_index(drop=True)
            np.testing.assert_allclose(score(model, shuffled), full[order])

    def test_other_rows_are_new(self, wrapper, container):
        """New people with the same index and the same number of rows."""
        _X, _y, take, model, score = self._fitted(wrapper, container)
        new = _frame(seed=1)[0]
        new = new.to_numpy() if container == "array" else new
        for rows in (slice(None), slice(50), slice(1)):
            score(model, take(new, rows))
            assert model.last_routing_["n_seen"] == 0

    def test_saved_model(self, wrapper, container, tmp_path):
        fmt = "pickle" if container == "array" else "joblib"
        X, _y, take, model, score = self._fitted(wrapper, container)
        if fmt == "pickle":
            joblib.dump(model, tmp_path / "m")
            loaded = joblib.load(tmp_path / "m")
        else:
            save_model(model, tmp_path)
            loaded = load_model(tmp_path)
        backwards = take(X, slice(None, None, -1))
        np.testing.assert_allclose(score(loaded, backwards), score(model, X)[::-1])
        assert loaded.last_routing_["n_general"] == 0


class TestScikitLearnTools:
    """These fit on some rows and score others, as arrays."""

    @pytest.mark.parametrize("container", [np.asarray, pd.DataFrame])
    def test_same_as_the_plain_estimator(self, container):
        X, _y = _frame()
        y = (X["a"] + 0.5 * X["b"] > 0).astype(int).to_numpy()
        X = container(X)
        plain, wrapped = LogisticRegression(), OOSClassifier(LogisticRegression(), id_col=None)
        np.testing.assert_allclose(cross_val_score(wrapped, X, y), cross_val_score(plain, X, y))
        np.testing.assert_array_equal(
            cross_val_predict(wrapped, X, y), cross_val_predict(plain, X, y)
        )
        grid = {"estimator__fit_intercept": [True, False]}
        search = GridSearchCV(wrapped, grid, cv=3, error_score="raise").fit(X, y)
        expected = GridSearchCV(plain, {"fit_intercept": [True, False]}, cv=3).fit(X, y)
        assert search.best_score_ == pytest.approx(expected.best_score_)


class TestIdenticalRows:
    @staticmethod
    def _data():
        """150 rows of which 50 occur twice, half of these with other targets."""
        rng = np.random.RandomState(0)
        X = rng.randn(100, 3)
        X = np.vstack([X, X[:50]])
        y = rng.permutation(np.arange(100) % 2)
        return X, np.r_[y, y[:25], 1 - y[25:50]]

    def test_copies_share_a_fold(self):
        X, y = self._data()
        with pytest.warns(UserWarning, match="50 of 150 rows repeat the features"):
            model = _model(X, y)
        assert len(model.id_to_fold_) == 100
        fold = np.empty(150, dtype=int)
        for k, rows in enumerate(model.oos_index_):
            fold[rows] = k
        np.testing.assert_array_equal(fold[:50], fold[100:])
        assert isinstance(model.cv_strategy_, StratifiedKFold)
        probs = model.predict_proba(X)
        np.testing.assert_array_equal(probs[:50], probs[100:])
        np.testing.assert_array_equal(
            probs[np.concatenate(model.oos_index_)], np.vstack(model._oos_raw_probs_)
        )

    def test_custom_splitter_that_separates_copies(self):
        X, y = self._data()
        with pytest.raises(ValueError, match="identical rows"):
            _model(X, y, cv=KFold(5))

    def test_too_few_different_rows(self):
        X = np.tile([[0.0], [1.0], [2.0]], (30, 1))
        with (
            pytest.warns(UserWarning, match="repeat the features"),
            pytest.raises(ValueError, match="only 3 different rows, too few for 5 folds"),
        ):
            _model(X, np.arange(90) % 2)

    def test_explicit_ids_tell_them_apart(self):
        X, y = self._data()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = OOSClassifier(LogisticRegression(), id_col=None)
            model.fit(X, y, ids=np.arange(150))
        model.predict(X, ids=np.arange(150))
        assert model.last_routing_["n_seen"] == 150
        with pytest.raises(ValueError, match="fitted with explicit ids, but none were passed"):
            model.predict(X)

    def test_groups_are_part_of_the_content(self):
        X, y = self._data()
        frame = pd.DataFrame(X, columns=list("abc")).assign(grp=np.arange(150) // 3)
        model = _model(frame, y, group_col="grp")
        assert len(model.id_to_fold_) == 150
        model.predict(frame.iloc[::-1])
        assert model.last_routing_["n_seen"] == 150


class TestFingerprint:
    @staticmethod
    def _mixed(n=5000):
        rng = np.random.RandomState(0)
        return pd.DataFrame(
            {
                "wide": rng.randn(n) * 10.0 ** rng.randint(-8, 8, n),
                "x": np.where(rng.uniform(size=n) < 0.1, np.nan, rng.randn(n)),
                "count": rng.randint(-5, 10**6, n),
                "flag": rng.uniform(size=n) > 0.5,
                "name": rng.choice(["a", "bb", None], n),
                "day": pd.date_range("2020", periods=n, freq="h"),
            }
        )

    @staticmethod
    def _ids(frame):
        return content_ids([frame.iloc[:, j] for j in range(frame.shape[1])], len(frame))

    def test_equal_in_every_container(self):
        X = self._mixed()
        expected = self._ids(X)
        assert len(np.unique(expected)) == len(X)
        text = io.StringIO(X.to_csv(index=False))
        variants = {
            "csv": pd.read_csv(text, parse_dates=["day"]),
            "float32": X.astype({"wide": "float32", "x": "float32"}),
            "object array": pd.DataFrame(X.to_numpy()),
            "category": X.astype({"name": "category"}),
            "nullable": X.convert_dtypes(),
            "int as float": X.astype({"count": float}),
            "other names": X.set_axis(range(6), axis=1),
            "lists": pd.DataFrame(X.to_numpy().tolist()),
        }
        for name, frame in variants.items():
            np.testing.assert_array_equal(self._ids(frame), expected, err_msg=name)

    def test_any_change_is_another_row(self):
        X = self._mixed(200)
        expected = self._ids(X)
        changes = {
            "wide": X["wide"] * (1 + 1e-5),
            "x": X["x"].fillna(0) + 1,
            "count": X["count"] + 1,
            "flag": ~X["flag"],
            "name": X["name"].fillna("") + "c",
            "day": X["day"] + pd.Timedelta(seconds=1),
        }
        for name, column in changes.items():
            assert not np.isin(self._ids(X.assign(**{name: column})), expected).any(), name
        swapped = X[["x", "wide", "count", "flag", "name", "day"]]
        assert not np.isin(self._ids(swapped), expected).any()

    def test_values_that_look_alike(self):
        def one(value):
            return int(content_ids([pd.Series([value])], 1)[0])

        assert one(5) == one(5.0) == one(np.float32(5)) == one(4.99999999999)
        assert one(0.0) == one(-0.0)
        assert one("5") != one(5)
        assert one(None) == one(np.nan)
        assert one(2**60) != one(2**60 + 1)

    def test_pinned_value(self):
        """Saved models rely on it: the fingerprint must never change."""
        ids = content_ids([pd.Series([1.5, 2.0]), pd.Series(["a", None])], 2)
        assert ids.tolist() == [277061782323928986, -3756355195377702209]


def test_labelled_index_is_ignored_and_can_be_passed():
    X, y = _frame()
    X.index = [f"row{i}" for i in range(240)]
    model = OOSClassifier(LogisticRegression(), id_col=None, random_state=0)
    model.fit(X, y, ids=X.index)
    changed = X.assign(a=X["a"] + 1)
    model.predict(changed, ids=changed.index)
    assert model.last_routing_["n_seen"] == 240


def test_refresh_adds_rows():
    X, y = _frame()
    for data in (X, X.to_numpy()):
        take = data.iloc if isinstance(data, pd.DataFrame) else data
        model = OOSRegressor(LinearRegression(), id_col=None, random_state=0)
        model.fit(take[:200], y[:200])
        order = np.r_[200:240, 0:200]  # new rows first
        model.refresh(take[order], y[order])
        assert model.refresh_info_["n_new_ids"] == 40
        model.predict(data)
        assert model.last_routing_["n_general"] == 0


def test_pipeline_and_transformer():
    X, y = _frame()
    steps = [("a", StandardScaler()), ("b", StandardScaler()), ("c", LogisticRegression())]
    model = OOSPipeline(steps, id_col=None, random_state=0).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X.iloc[::-1]), model.predict_proba(X)[::-1])
    model = OOSTransformer(StandardScaler(), id_col=None, random_state=0)
    out = model.fit_transform(X)
    np.testing.assert_allclose(model.transform(X.iloc[::-1]), out[::-1])


class TestRoundedCopies:
    """A rounded training row counts as new and gets an in-sample score."""

    @staticmethod
    def _export(X, **kwargs):
        return pd.read_csv(io.StringIO(X.to_csv(index=False, **kwargs)))

    @pytest.mark.parametrize("fmt", ["%.8g", "%.6f", "%.4f"])
    def test_warning(self, fmt, tmp_path):
        X, y = _frame()
        rounded = self._export(X, float_format=fmt)
        save_model(_model(X, y), tmp_path)
        pipe = OOSPipeline([("m", LogisticRegression())], id_col=None).fit(X, y)
        for model in (_model(X, y), load_model(tmp_path), pipe):
            with pytest.warns(UserWarning, match=r"of 240 rows are nearly equal to training rows"):
                model.predict(rounded)
        with pytest.warns(UserWarning, match="1 of 1 rows"):
            model.predict(rounded[:1] if fmt != "%.8g" else (X[:1] * (1 + 2e-7)))

    def test_no_warning_for_new_rows_or_exact_copies(self):
        X, y = _frame()
        rng = np.random.RandomState(1)
        # One decimal column in 1 or 6 dimensions, coarse values, and only integers
        frames = {
            "decimals": lambda n: pd.DataFrame(rng.randn(n, 6)),
            "one_decimal": lambda n: pd.DataFrame({"u": rng.uniform(size=n)}),
            "mixed": lambda n: pd.DataFrame({"u": rng.uniform(size=n), "k": rng.randint(0, 3, n)}),
            "prices": lambda n: pd.DataFrame(rng.randint(0, 9999, (n, 2)) / 100),
            "integers": lambda n: pd.DataFrame(rng.randint(0, 50, (n, 3))),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", message=".* rows repeat the features")
            warnings.filterwarnings("ignore", message=".*valid feature names")
            model = _model(X, y)
            for copy in (X, self._export(X), X.astype(np.float32), X.to_numpy()):
                model.predict(copy)
                assert model.last_routing_["n_general"] == 0
            for make in frames.values():
                train = make(2000)
                model = OOSRegressor(LinearRegression(), id_col=None).fit(train, rng.randn(2000))
                for n in (1, 1, 1, 300, 20_000):
                    model.predict(make(n))


class TestModelsOfTheFirstRelease:
    """1.1.0 stored positions; nothing tells whether other rows are known."""

    @staticmethod
    def _old_model(strict=True):
        X, y = _frame()
        model = OOSClassifier(LogisticRegression(), id_col=None, random_state=0, strict=strict)
        model.fit(X, y, ids=np.arange(240))
        del model._id_source_
        return model, X

    def test_same_number_of_rows(self):
        model, X = self._old_model()
        model.predict(X)
        assert model.last_routing_["n_seen"] == 240

    def test_another_number_of_rows(self):
        model, X = self._old_model()
        with pytest.raises(ValueError, match="Fit the model again"):
            model.predict(X[:100])
        model, X = self._old_model(strict=False)
        with pytest.warns(UserWarning, match="by their position only"):
            model.predict(X[:100])
