"""``n_jobs`` gives the same models as fitting one after the other."""

import inspect
import pickle
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

import outofsample
from outofsample import (
    OOSCalibratedClassifier,
    OOSClassifier,
    OOSConformalClassifier,
    OOSConformalQuantileRegressor,
    OOSConformalRegressor,
    OOSPipeline,
    OOSRegressor,
    OOSStackingClassifier,
    OOSTransformer,
    predict_oos,
)
from outofsample._parallel import run_tasks

_FOREST = RandomForestRegressor(8, random_state=0)
MODELS = {
    "classifier": (OOSClassifier(HistGradientBoostingClassifier(max_iter=5)), "predict_proba"),
    "regressor": (OOSRegressor(_FOREST), "predict"),
    "transformer": (OOSTransformer(StandardScaler()), "transform"),
    "calibrated": (OOSCalibratedClassifier(LogisticRegression()), "predict_proba"),
    "sets": (OOSConformalClassifier(LogisticRegression()), "predict_set"),
    "conformal": (OOSConformalRegressor(Ridge(), normalize=True), "predict_interval"),
    "cqr": (
        OOSConformalQuantileRegressor(lower_estimator=Ridge(), upper_estimator=_FOREST),
        "predict_interval",
    ),
    "stacking": (
        OOSStackingClassifier(
            [("lr", LogisticRegression()), ("gb", HistGradientBoostingClassifier(max_iter=5))]
        ),
        "predict_proba",
    ),
    "pipeline": (
        OOSPipeline([("s", StandardScaler()), ("lr", LogisticRegression())]),
        "predict_proba",
    ),
}


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(300, 4), columns=list("abcd"))
    X["id"] = np.arange(300)
    return X, (X["a"] + 0.3 * rng.randn(300) > 0).astype(int).to_numpy()


@pytest.mark.parametrize("n_jobs", [3, -1])
@pytest.mark.parametrize("name", MODELS)
def test_same_result_as_sequential(data, name, n_jobs):
    X, y = data
    model, method = MODELS[name]
    both = pd.concat([X, X.assign(id=X["id"] + 1000)])
    sequential = clone(model).set_params(random_state=0, cv=4).fit(X, y)
    parallel = clone(model).set_params(random_state=0, cv=4, n_jobs=n_jobs).fit(X, y)
    np.testing.assert_array_equal(
        getattr(parallel, method)(both), getattr(sequential, method)(both)
    )


def test_refresh_and_predict_oos(data):
    X, y = data
    results = []
    for n_jobs in (None, 4):
        model = OOSClassifier(LogisticRegression(), random_state=0, n_jobs=n_jobs)
        model.fit(X[:200], y[:200]).refresh(X, y, strategy="assign")
        results.append(model.predict_proba(X))
        out = predict_oos(LogisticRegression(), X, y, random_state=0, n_jobs=n_jobs)
        results.append(out["probabilities"])
    np.testing.assert_array_equal(results[0], results[2])
    np.testing.assert_array_equal(results[1], results[3])


class WaitsForOthers(ClassifierMixin, BaseEstimator):
    """Fits only if several fits run at the same time. Its fit returns None."""

    barrier = threading.Barrier(2, timeout=20)

    def fit(self, X, y):
        self.barrier.wait()
        self.classes_ = np.unique(y)

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_folds_really_run_at_the_same_time(data):
    X, y = data
    # 3 folds and the general model: two pairs
    model = OOSClassifier(WaitsForOthers(), cv=3, n_jobs=2).fit(X, y)
    assert len(model.models_) == 3 and (model.predict(X) == 0).all()


def test_order_errors_and_thread_limits():
    assert run_tasks([lambda i=i: i for i in range(20)], 4) == list(range(20))
    assert run_tasks([], 4) == []

    def fail():
        raise RuntimeError("fold failed")

    with pytest.raises(RuntimeError, match="fold failed"):
        run_tasks([fail, fail], 2)
    before = [pool["num_threads"] for pool in threadpool_info()]
    run_tasks([lambda: None] * 4, 4)
    assert [pool["num_threads"] for pool in threadpool_info()] == before


def test_every_wrapper_has_the_parameter():
    for name in outofsample.__all__:
        cls = getattr(outofsample, name)
        if name.startswith("OOS") and name not in ("OOSModel", "OOSPUClassifier"):
            assert "n_jobs" in inspect.signature(cls).parameters, name


def test_models_pickled_without_the_parameter(data):
    X, y = data
    for name in ("classifier", "calibrated", "stacking", "pipeline"):
        model = clone(MODELS[name][0]).fit(X, y)
        del model.n_jobs
        restored = pickle.loads(pickle.dumps(model))
        assert restored.n_jobs is None
        clone(restored)
        restored.predict(X)


def test_progress_bar_counts_every_model(data, capsys):
    pytest.importorskip("tqdm")
    X, y = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        OOSClassifier(LogisticRegression(), cv=3, verbose=1, n_jobs=2).fit(X, y)
    assert "4/4" in capsys.readouterr().err
