"""Out-of-sample prediction wrappers for scikit-learn estimators."""

from importlib.metadata import PackageNotFoundError, version

from ._calibration import OOSCalibratedClassifier
from ._compat import SHAPWrapper
from ._conformal_classifier import OOSConformalClassifier
from ._convenience import predict_oos
from ._cqr import OOSConformalQuantileRegressor
from ._diagnostics import routing_report
from ._estimators import OOSClassifier, OOSModel, OOSRegressor
from ._intervals import OOSConformalRegressor
from ._leak_check import LeakFinding, LeakReport, leak_check
from ._persistence import UntrustedTypesError, get_untrusted_types, load_model, save_model
from ._pipeline import OOSPipeline
from ._pu import OOSPUClassifier
from ._removed import FUNCTIONS as _REMOVED_FUNCTIONS
from ._repeated import OOSRepeated
from ._report import ModelReport, model_report
from ._search import OOSSearch
from ._stacking import OOSStackingClassifier, OOSStackingRegressor
from ._suspicious import suspicious_rows
from ._threshold import OOSThresholdClassifier
from ._time import TimeFolds
from ._transformer import OOSTransformer

__all__ = [
    "LeakFinding",
    "LeakReport",
    "ModelReport",
    "OOSCalibratedClassifier",
    "OOSClassifier",
    "OOSConformalClassifier",
    "OOSConformalQuantileRegressor",
    "OOSConformalRegressor",
    "OOSModel",
    "OOSPUClassifier",
    "OOSPipeline",
    "OOSRegressor",
    "OOSRepeated",
    "OOSSearch",
    "OOSStackingClassifier",
    "OOSStackingRegressor",
    "OOSThresholdClassifier",
    "OOSTransformer",
    "SHAPWrapper",
    "TimeFolds",
    "UntrustedTypesError",
    "get_untrusted_types",
    "leak_check",
    "load_model",
    "model_report",
    "predict_oos",
    "routing_report",
    "save_model",
    "suspicious_rows",
]


def __getattr__(name: str) -> object:
    if name in _REMOVED_FUNCTIONS:
        raise ImportError(f"{name} {_REMOVED_FUNCTIONS[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


try:
    __version__ = version("outofsample")
except PackageNotFoundError:
    __version__ = "1.1.0"
