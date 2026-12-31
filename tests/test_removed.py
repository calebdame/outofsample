"""Names of 1.1.0 that are gone say what to use instead."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression

import outofsample
from outofsample import OOSCalibratedClassifier, OOSConformalRegressor, OOSPipeline

STEPS = [("lr", LogisticRegression())]


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: OOSPipeline(STEPS, nested="auto"), "'nested' any more. Every step is now fitted"),
        (lambda: OOSPipeline(STEPS).set_params(nested=False), "Every step is now fitted"),
        (
            lambda: OOSCalibratedClassifier(LogisticRegression(), hybrid_cv_cal=2),
            "'hybrid_cv_cal' any more. The mode 'hybrid' was removed",
        ),
        (
            lambda: OOSConformalRegressor(LinearRegression(), hybrid_cv_weight=2.0),
            "'hybrid_cv_weight' any more. The mode 'hybrid' was removed",
        ),
    ],
)
def test_removed_parameters(make, match):
    with pytest.raises(TypeError, match=match):
        make()


@pytest.mark.parametrize(
    "model", [OOSCalibratedClassifier(), OOSConformalRegressor(), OOSPipeline(STEPS)]
)
def test_other_unknown_parameters(model):
    with pytest.raises(TypeError, match="unexpected keyword argument 'folds'"):
        type(model)(**{**model.get_params(deep=False), "folds": 3})
    assert "removed" not in clone(model).get_params()


@pytest.mark.parametrize(
    "model",
    [
        OOSCalibratedClassifier(LogisticRegression(), id_col=None, calibration_cv="hybrid"),
        OOSConformalRegressor(LinearRegression(), id_col=None, conformal_cv="hybrid"),
    ],
)
def test_hybrid_mode(model):
    X = np.random.RandomState(0).randn(60, 2)
    with pytest.raises(ValueError, match=r"_cv='hybrid' was removed .* Use 'cross'"):
        model.fit(X, (X[:, 0] > 0).astype(int))
    # A model pickled by 1.1.0 holds the parameter
    with pytest.raises(ValueError, match=r"was saved with .*Fit it again"):
        pickle.loads(pickle.dumps(model))


def test_removed_functions():
    for name in ("drift_report", "classifier_two_sample_test"):
        with pytest.raises(ImportError, match=f"{name} was removed in outofsample 1.2.0"):
            getattr(outofsample, name)
        assert name not in outofsample.__all__
    with pytest.raises(ImportError, match="evidently"):
        from outofsample import drift_report  # noqa: F401
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        outofsample.nope  # noqa: B018
