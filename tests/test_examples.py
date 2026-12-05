"""Keep the example scripts runnable."""

import importlib.util
from pathlib import Path

import pytest
import sklearn.preprocessing

if not hasattr(sklearn.preprocessing, "TargetEncoder"):
    pytest.skip("TargetEncoder requires scikit-learn >= 1.3", allow_module_level=True)

DEMO = Path(__file__).resolve().parents[1] / "examples" / "leakage_demo.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("leakage_demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_encoding_leak(demo):
    result = demo.target_encoding_leak(n=800)
    assert result["naive"] > 0.6
    assert abs(result["oos"] - 0.5) < 0.1


def test_duplicate_id_leak(demo):
    result = demo.duplicate_id_leak(n_ids=120, repeats=3)
    assert result["naive"] > 0.9
    assert abs(result["oos"] - 0.5) < 0.2


def test_in_sample_scoring_leak(demo):
    result = demo.in_sample_scoring_leak(n=400)
    assert result["naive"] > 0.9
    assert abs(result["oos"] - 0.5) < 0.1
