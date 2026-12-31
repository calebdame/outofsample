"""Out-of-sample prediction wrappers for scikit-learn estimators."""

from importlib.metadata import PackageNotFoundError, version

from ._calibration import OOSCalibratedClassifier
from ._compat import SHAPWrapper
from ._conformal_classifier import OOSConformalClassifier
from ._convenience import predict_oos
from ._cqr import OOSConformalQuantileRegressor
from ._diagnostics import classifier_two_sample_test, drift_report, routing_report
from ._estimators import OOSClassifier, OOSModel, OOSRegressor
from ._intervals import OOSConformalRegressor
from ._persistence import UntrustedTypesError, get_untrusted_types, load_model, save_model
from ._pipeline import OOSPipeline
from ._pu import OOSPUClassifier
from ._search import OOSSearch
from ._stacking import OOSStackingClassifier, OOSStackingRegressor
from ._suspicious import suspicious_rows
from ._time import TimeFolds
from ._transformer import OOSTransformer

__all__ = [
    "OOSCalibratedClassifier",
    "OOSClassifier",
    "OOSConformalClassifier",
    "OOSConformalQuantileRegressor",
    "OOSConformalRegressor",
    "OOSModel",
    "OOSPUClassifier",
    "OOSPipeline",
    "OOSRegressor",
    "OOSSearch",
    "OOSStackingClassifier",
    "OOSStackingRegressor",
    "OOSTransformer",
    "SHAPWrapper",
    "TimeFolds",
    "UntrustedTypesError",
    "classifier_two_sample_test",
    "drift_report",
    "get_untrusted_types",
    "load_model",
    "predict_oos",
    "routing_report",
    "save_model",
    "suspicious_rows",
]

try:
    __version__ = version("outofsample")
except PackageNotFoundError:
    __version__ = "1.1.0"
