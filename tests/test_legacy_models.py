"""Models fitted and saved by outofsample 1.1.0 load and route correctly.

The models are written in a subprocess by the real 1.1.0 release, with the
same scikit-learn, so no version-dependent binaries live in the repository.
Set ``OUTOFSAMPLE_1_1_0`` to a directory made with
``pip install --no-deps --target <dir> outofsample==1.1.0``.
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import legacy_models
import numpy as np
import pytest

from outofsample import get_untrusted_types, load_model

LEGACY = os.environ.get("OUTOFSAMPLE_1_1_0")
pytestmark = pytest.mark.skipif(not LEGACY, reason="OUTOFSAMPLE_1_1_0 is not set")


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    out = tmp_path_factory.mktemp("legacy")
    subprocess.run(
        [sys.executable, str(Path(legacy_models.__file__)), str(out)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(LEGACY)},
    )
    return out


@pytest.mark.parametrize("fmt", ["joblib", "pickle", "skops"])
@pytest.mark.parametrize("name", legacy_models.MODELS)
@pytest.mark.parametrize("id_type", legacy_models.IDS)
def test_loads_and_scores_training_rows_out_of_sample(saved, id_type, name, fmt):
    if fmt == "skops":
        pytest.importorskip("skops")
        if id_type == "aware":
            pytest.skip("skops cannot restore the Timestamp keys 1.1.0 wrote")
    if not (saved / f"{id_type}-{name}.npz").exists():
        pytest.skip("1.1.0 could not score this model")
    path = saved / f"{id_type}-{name}-{fmt}"
    if fmt == "pickle":
        model = joblib.load(path)
    else:
        model = load_model(path, trusted=get_untrusted_types(path))
    X, _y = legacy_models.data(id_type, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = getattr(model, legacy_models.MODELS[name][2])(X)
    assert model.last_routing_["n_general"] == 0
    with np.load(saved / f"{id_type}-{name}.npz") as old:
        if old["in_sample"] == 0:
            np.testing.assert_allclose(pred, old["pred"])


@pytest.mark.parametrize("fmt", ["joblib", "pickle", "skops"])
@pytest.mark.parametrize("name", legacy_models.HYBRID)
def test_hybrid_models_ask_for_a_new_fit(saved, name, fmt):
    if fmt == "skops":
        pytest.importorskip("skops")
    path = saved / f"hybrid-{name}-{fmt}"
    with pytest.raises(ValueError, match=r"_cv='hybrid', which was removed .* Fit it again"):
        joblib.load(path) if fmt == "pickle" else load_model(path)
