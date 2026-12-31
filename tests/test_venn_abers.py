"""The fast Venn-ABERS formulation matches the per-score isotonic refit definition."""

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from outofsample._venn_abers import venn_abers_interval, venn_abers_table


def _reference_interval(cal_scores, cal_labels, p):
    """Definition: refit isotonic regression with (t, 0) and (t, 1) added, read it at t."""
    p = np.asarray(p, dtype=float)
    unique_scores, inverse = np.unique(p, return_inverse=True)
    p0_u = np.empty(len(unique_scores))
    p1_u = np.empty(len(unique_scores))
    for i, t in enumerate(unique_scores):
        scores_t = np.append(cal_scores, t)
        iso0 = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso0.fit(scores_t, np.append(cal_labels, 0.0))
        p0_u[i] = iso0.predict([t])[0]
        iso1 = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso1.fit(scores_t, np.append(cal_labels, 1.0))
        p1_u[i] = iso1.predict([t])[0]
    p0, p1 = p0_u[inverse], p1_u[inverse]
    return np.minimum(p0, p1), np.maximum(p0, p1)


def _sorted(scores, labels):
    order = np.argsort(scores, kind="stable")
    return np.asarray(scores, dtype=float)[order], np.asarray(labels, dtype=float)[order]


def _assert_matches(cal_scores, cal_labels, p):
    cal_scores, cal_labels = _sorted(cal_scores, cal_labels)
    fast = venn_abers_interval(("venn-abers", (cal_scores, cal_labels)), p)
    ref = _reference_interval(cal_scores, cal_labels, p)
    np.testing.assert_allclose(fast[0], ref[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast[1], ref[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_large_sets_match_a_refit_at_the_steps(seed):
    """The table keeps few of the scores, and is exact between them too."""
    rng = np.random.RandomState(200 + seed)
    scores, labels = _sorted(rng.rand(3000), rng.rand(3000) < 0.4)
    table = venn_abers_table(scores, labels)
    assert len(table["xs"]) < 1000
    kept = table["xs"][rng.randint(0, len(table["xs"]), 20)]
    p = np.concatenate([kept, kept + 1e-9, kept - 1e-9, rng.rand(20)])
    _assert_matches(scores, labels, p)


def _test_scores(rng, cal_scores):
    """Random scores, exact calibration scores, out-of-range and boundary values."""
    picks = cal_scores[rng.randint(0, len(cal_scores), 15)] if len(cal_scores) else []
    return np.concatenate([rng.rand(25), picks, [-0.5, 0.0, 1.0, 1.5], np.round(rng.rand(8), 1)])


@pytest.mark.parametrize("seed", range(40))
def test_matches_reference_small_random(seed):
    rng = np.random.RandomState(seed)
    n = rng.randint(1, 40)
    scores = rng.rand(n)
    labels = (rng.rand(n) < scores).astype(float)
    _assert_matches(scores, labels, _test_scores(rng, scores))


@pytest.mark.parametrize("seed", range(40))
def test_matches_reference_with_ties(seed):
    """Heavy ties among calibration scores and between test and calibration scores."""
    rng = np.random.RandomState(100 + seed)
    n = rng.randint(1, 60)
    scores = rng.randint(0, rng.randint(1, 8), n) / 7.0
    labels = (rng.rand(n) < 0.5).astype(float)
    _assert_matches(scores, labels, np.concatenate([_test_scores(rng, scores), np.arange(8) / 7]))


@pytest.mark.parametrize("seed", range(8))
def test_matches_reference_large(seed):
    rng = np.random.RandomState(200 + seed)
    n = rng.randint(500, 2500)
    scores = rng.beta(0.4, 0.4, n) if seed % 2 else np.round(rng.rand(n), 2)
    labels = (rng.rand(n) < scores ** rng.uniform(0.3, 3.0)).astype(float)
    _assert_matches(scores, labels, _test_scores(rng, scores))


@pytest.mark.parametrize("label", [0.0, 1.0])
def test_constant_labels(label):
    rng = np.random.RandomState(3)
    scores = rng.rand(30)
    _assert_matches(scores, np.full(30, label), _test_scores(rng, scores))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tiny_calibration_sets(n):
    rng = np.random.RandomState(n)
    for _ in range(20):
        scores = rng.randint(0, 3, n) / 2.0
        labels = rng.randint(0, 2, n).astype(float)
        _assert_matches(scores, labels, np.array([-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0]))


def test_all_calibration_scores_tied():
    _assert_matches(np.full(10, 0.4), np.r_[np.ones(3), np.zeros(7)], [0.1, 0.4, 0.9])


def test_empty_calibration_set_gives_vacuous_interval():
    p0, p1 = venn_abers_interval(("venn-abers", (np.empty(0), np.empty(0))), [0.2, 0.8])
    np.testing.assert_array_equal(p0, [0.0, 0.0])
    np.testing.assert_array_equal(p1, [1.0, 1.0])


def test_interval_is_ordered_and_in_unit_range():
    rng = np.random.RandomState(7)
    scores, labels = _sorted(rng.rand(5000), (rng.rand(5000) < 0.3).astype(float))
    p0, p1 = venn_abers_interval(("venn-abers", (scores, labels)), rng.rand(20000))
    assert np.all(p0 <= p1)
    assert np.all((p0 >= 0) & (p1 <= 1))


def test_many_unique_scores_no_warning_and_fast():
    """No per-score isotonic refits: 20k x 20k finishes quickly and silently."""
    import time
    import warnings

    rng = np.random.RandomState(11)
    scores, labels = _sorted(rng.rand(20000), (rng.rand(20000) < 0.5).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        start = time.perf_counter()
        venn_abers_interval(("venn-abers", (scores, labels)), rng.rand(20000))
    assert time.perf_counter() - start < 10.0
