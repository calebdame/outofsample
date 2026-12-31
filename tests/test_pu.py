"""Tests for OOSPUClassifier (positive-unlabeled learning)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from outofsample import OOSPUClassifier, load_model, save_model
from outofsample._routing import unit_codes


def make_pu_data(n=2000, prior=0.4, c=0.6, seed=0, n_features=4, shift=1.5):
    """Synthetic SCAR PU data with known prior and labeling propensity c.

    Returns (X, s, y): X has an 'id' column, s is the observed PU label
    (1 = labeled positive, 0 = unlabeled), y is the hidden true label.
    """
    rng = np.random.RandomState(seed)
    y = (rng.uniform(size=n) < prior).astype(int)
    feats = rng.randn(n, n_features) + y[:, None] * shift
    X = pd.DataFrame(feats, columns=[f"f{i}" for i in range(n_features)])
    X.insert(0, "id", np.arange(n))
    s = np.where((y == 1) & (rng.uniform(size=n) < c), 1, 0)
    return X, s, y


@pytest.fixture
def pu_data():
    return make_pu_data(n=2000, prior=0.4, c=0.6, seed=0)


def _base_est():
    return LogisticRegression(max_iter=1000)


class TestElkanNoto:
    def test_fit_predict_proba_shapes(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        assert np.allclose(probs.sum(axis=1), 1.0)
        np.testing.assert_array_equal(model.classes_, [0, 1])
        preds = model.predict(X)
        assert set(np.unique(preds)) <= {0, 1}

    def test_c_recovery(self, pu_data):
        """c_ must land near truth (0.6) — far from the naive extremes of
        c=1 (no correction) and c=mean(s)~0.24. Elkan-Noto e1 has a known
        downward bias under class overlap, hence the loose lower edge."""
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=5, random_state=0, c_estimator="e1")
        model.fit(X, s)
        assert 0.40 <= model.c_ <= 0.80

    def test_prior_recovery(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=5, random_state=0)
        model.fit(X, s)
        assert abs(model.prior_ - 0.4) < 0.15

    def test_bootstrap_cis_ordered_and_contain_estimate(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0, n_bootstrap=100)
        model.fit(X, s)
        c_lo, c_hi = model.c_ci_
        p_lo, p_hi = model.prior_ci_
        assert c_lo <= model.c_ <= c_hi
        assert p_lo <= model.prior_ <= p_hi
        assert c_lo < c_hi
        assert p_lo < p_hi

    def test_correction_beats_uncorrected(self, pu_data):
        """Corrected probs should be closer to the true labels than raw P(s=1|x)."""
        from sklearn.metrics import brier_score_loss

        X, s, y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=5, random_state=0)
        model.fit(X, s)
        corrected = model.predict_proba(X)[:, 1]
        raw = model.oos_scores_
        assert brier_score_loss(y, np.clip(corrected, 0, 1)) < brier_score_loss(y, raw)

    def test_known_prior_overrides_estimation(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0, prior=0.4)
        model.fit(X, s)
        assert model.prior_ == 0.4
        # c = P(s=1) / prior under SCAR
        expected_c = s.mean() / 0.4
        assert abs(model.c_ - expected_c) < 1e-8

    def test_predict_uncertainty_asymmetric(self, pu_data):
        """EN uncertainty propagates the c CI -> asymmetric interval around point."""
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0, n_bootstrap=100)
        model.fit(X, s)
        intervals = model.predict_uncertainty(X)
        point = model.predict_proba(X)[:, 1]
        assert intervals.shape == (len(X), 2)
        assert np.all(intervals[:, 0] <= point + 1e-12)
        assert np.all(point <= intervals[:, 1] + 1e-12)
        assert np.all(intervals >= 0) and np.all(intervals <= 1)
        # Interval widths must not be forced symmetric around the point
        lower_w = point - intervals[:, 0]
        upper_w = intervals[:, 1] - point
        interior = (point > 0.05) & (point < 0.95) & (intervals[:, 1] < 1.0)
        assert not np.allclose(lower_w[interior], upper_w[interior])

    def test_unseen_ids(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 100000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)


class TestBaggingPU:
    def test_fit_predict_shapes(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=8, random_state=0
        )
        model.fit(X, s)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.all(probs >= 0) and np.all(probs <= 1)

    def test_oob_scores_for_all_rows(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=10, random_state=0
        )
        model.fit(X, s)
        assert model.oos_scores_.shape == (len(X),)
        assert np.all(np.isfinite(model.oos_scores_))

    def test_ranking_quality(self):
        from sklearn.metrics import roc_auc_score

        X, s, y = make_pu_data(n=1500, prior=0.4, c=0.6, seed=1)
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=10, random_state=0
        )
        model.fit(X, s)
        assert roc_auc_score(y, model.predict_proba(X)[:, 1]) > 0.75

    def test_predict_uncertainty_percentile_asymmetric(self, pu_data):
        """Bag-score CIs are percentile-based -> asymmetric by construction."""
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=12, random_state=0
        )
        model.fit(X, s)
        intervals = model.predict_uncertainty(X)
        point = model.predict_proba(X)[:, 1]
        assert intervals.shape == (len(X), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])
        assert np.all(intervals >= 0) and np.all(intervals <= 1)
        assert np.all(intervals[:, 0] <= point + 1e-12)
        assert np.all(point <= intervals[:, 1] + 1e-12)
        lower_w = point - intervals[:, 0]
        upper_w = intervals[:, 1] - point
        # Percentile intervals over skewed bag scores are not symmetric
        assert np.mean(np.abs(lower_w - upper_w) > 1e-6) > 0.3

    def test_bagging_c_and_prior(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=10, random_state=0
        )
        model.fit(X, s)
        assert 0 < model.c_ <= 1
        assert 0 < model.prior_ <= 1
        c_lo, c_hi = model.c_ci_
        assert c_lo <= model.c_ <= c_hi

    def test_unseen_ids_use_all_bags(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=8, random_state=0
        )
        model.fit(X, s)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 100000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)


class TestMaskingValidation:
    def test_validation_metrics_populated(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", cv=3, random_state=0, c_estimator="auto", mask_frac=0.2
        )
        model.fit(X, s)
        assert "lee_liu" in model.pu_validation_
        assert "masked_recall" in model.pu_validation_
        assert 0 <= model.pu_validation_["masked_recall"] <= 1

    def test_auto_c_estimator_selects(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", cv=3, random_state=0, c_estimator="auto", mask_frac=0.2
        )
        model.fit(X, s)
        assert model.c_estimator_ in ("e1", "e3", "quantile")

    def test_auto_without_mask_raises(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", cv=3, random_state=0, c_estimator="auto", mask_frac=0.0
        )
        with pytest.raises(ValueError, match="mask_frac"):
            model.fit(X, s)

    def test_masked_recall_recovers_positives(self):
        """On separable data, most masked positives must be recovered."""
        X, s, _y = make_pu_data(n=2000, prior=0.4, c=0.6, seed=2, shift=2.5)
        model = OOSPUClassifier(
            _base_est(), id_col="id", cv=3, random_state=0, c_estimator="auto", mask_frac=0.25
        )
        model.fit(X, s)
        assert model.pu_validation_["masked_recall"] > 0.6


class TestIterativeRefinement:
    def test_refinement_runs_and_records_history(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(),
            id_col="id",
            cv=3,
            random_state=0,
            mask_frac=0.2,
            refine_rounds=3,
            flip_rate=0.05,
        )
        model.fit(X, s)
        assert 1 <= len(model.refine_history_) <= 3
        for entry in model.refine_history_:
            assert {"round", "n_flipped", "metric", "c"} <= set(entry)

    def test_flipped_ids_subset_of_unlabeled(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(),
            id_col="id",
            cv=3,
            random_state=0,
            mask_frac=0.2,
            refine_rounds=2,
            flip_rate=0.05,
        )
        model.fit(X, s)
        unlabeled_ids = set(X["id"][s == 0].tolist())
        assert set(model.flipped_ids_.tolist()) <= unlabeled_ids

    def test_flips_are_mostly_true_positives(self):
        """On separable data with many hidden positives, refinement must
        actually keep flips (not revert them all), and the flipped rows
        must overwhelmingly be hidden true positives."""
        X, s, y = make_pu_data(n=2000, prior=0.4, c=0.5, seed=3, shift=2.5)
        model = OOSPUClassifier(
            _base_est(),
            id_col="id",
            cv=3,
            random_state=0,
            mask_frac=0.2,
            refine_rounds=3,
            flip_rate=0.05,
        )
        model.fit(X, s)
        assert len(model.flipped_ids_) > 0, "refinement reverted every flip on easy data"
        flipped_mask = np.isin(X["id"].to_numpy(), model.flipped_ids_)
        precision = y[flipped_mask].mean()
        assert precision > 0.8

    def test_ci_gated_flipping_with_bagging(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(),
            id_col="id",
            method="bagging",
            n_bags=8,
            random_state=0,
            mask_frac=0.2,
            refine_rounds=2,
            flip_rate=0.05,
            ci_gated=True,
        )
        model.fit(X, s)
        assert hasattr(model, "refine_history_")
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)

    def test_zero_rounds_no_history(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0, refine_rounds=0)
        model.fit(X, s)
        assert model.refine_history_ == []
        assert len(model.flipped_ids_) == 0


class TestInputValidation:
    def test_rejects_nonbinary_s(self, pu_data):
        X, _s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3)
        with pytest.raises(ValueError, match="binary"):
            model.fit(X, np.arange(len(X)) % 3)

    def test_rejects_all_positive(self, pu_data):
        X, _s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3)
        with pytest.raises(ValueError, match="both"):
            model.fit(X, np.ones(len(X), dtype=int))

    def test_rejects_unknown_method(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="nope")
        with pytest.raises(ValueError, match="method"):
            model.fit(X, s)

    def test_rejects_unknown_c_estimator(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", c_estimator="nope")
        with pytest.raises(ValueError, match="c_estimator"):
            model.fit(X, s)


class TestSklearnProtocol:
    def test_get_set_params_clone(self):
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=7, random_state=1
        )
        params = model.get_params()
        assert params["n_bags"] == 7
        cloned = clone(model)
        assert cloned.get_params()["n_bags"] == 7
        cloned.set_params(n_bags=9)
        assert cloned.n_bags == 9

    def test_group_col_passthrough_elkan_noto(self):
        X, s, _y = make_pu_data(n=600, seed=4)
        X["grp"] = np.repeat(np.arange(60), 10)
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0, group_col="grp")
        model.fit(X, s)
        inner = model.pu_estimator_
        # all rows of a group land in the same fold
        for g in range(10):
            rows = X["id"][(X["grp"] == g).to_numpy()].tolist()
            folds = {inner.id_to_fold_[r] for r in rows}
            assert len(folds) == 1


class TestWeightedElkanNoto:
    """Two-stage weighted Elkan-Noto (method='weighted')."""

    def test_fit_predict_shapes(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_beats_uncorrected(self, pu_data):
        from sklearn.metrics import brier_score_loss, roc_auc_score

        X, s, y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        corrected = model.predict_proba(X)[:, 1]
        assert brier_score_loss(y, corrected) < brier_score_loss(y, model.oos_scores_)
        assert roc_auc_score(y, corrected) > 0.9

    def test_c_and_prior_from_stage_one(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        assert 0 < model.c_ <= 1
        assert 0 < model.prior_ <= 1
        assert model.c_ci_[0] <= model.c_ <= model.c_ci_[1]
        assert hasattr(model, "propensity_estimator_")

    def test_duplicated_rows_share_fold(self, pu_data):
        """Both weighted copies of an unlabeled row must land in one fold."""
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        inner = model.pu_estimator_
        # every duplicated id maps to exactly one fold in the stage-2 model
        assert len(inner.id_to_fold_) == len(X)

    def test_auto_c_estimator_rejected(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="weighted", c_estimator="auto", mask_frac=0.2
        )
        with pytest.raises(ValueError, match="auto"):
            model.fit(X, s)

    def test_predict_uncertainty_unavailable(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        with pytest.raises(NotImplementedError, match="weighted"):
            model.predict_uncertainty(X)

    def test_unseen_ids(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 100000
        probs = model.predict_proba(X_new)
        assert probs.shape == (len(X), 2)


class TestPUVennAbers:
    def test_predict_proba_interval_combines_c_ci(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(
            _base_est(),
            id_col="id",
            cv=3,
            random_state=0,
            calibration_method="venn-abers",
            n_bootstrap=50,
        )
        model.fit(X, s)
        iv = model.predict_proba_interval(X)
        point = model.predict_proba(X)[:, 1]
        assert iv.shape == (len(X), 2)
        assert np.all(iv[:, 0] <= iv[:, 1] + 1e-12)
        assert np.all(iv >= 0) and np.all(iv <= 1)
        assert np.all(iv[:, 0] <= point + 1e-9)
        assert np.all(point <= iv[:, 1] + 1e-9)

    def test_interval_requires_venn_abers_en(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        with pytest.raises(ValueError, match="venn-abers"):
            model.predict_proba_interval(X)


class TestPredictSets:
    """Conformal-PU prediction sets (asymmetric honest guarantee)."""

    def test_shape_and_no_empty_sets(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        sets = model.predict_set(X, alpha=0.1)
        assert sets.shape == (len(X), 2)
        assert sets.dtype == bool
        assert np.all(sets.any(axis=1)), "no prediction set may be empty"

    def test_positive_coverage_guarantee(self, pu_data):
        """P(1 in set | y=1) >= 1-alpha on hidden truth (SCAR synthetic)."""
        X, s, y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=5, random_state=0)
        model.fit(X, s)
        sets = model.predict_set(X, alpha=0.1)
        pos_cov = sets[y == 1, 1].mean()
        assert pos_cov >= 0.85  # 0.90 target - 0.05 slack

    def test_sets_nested_across_alphas(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        strict = model.predict_set(X, alpha=0.05)
        loose = model.predict_set(X, alpha=0.30)
        # Lower alpha -> larger sets: every label in the loose set is in the strict set
        assert np.all(strict[loose])

    def test_invalid_alpha_raises(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        with pytest.raises(ValueError, match="alpha"):
            model.predict_set(X, alpha=1.2)

    def test_unseen_ids(self, pu_data):
        X, s, _y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", cv=3, random_state=0)
        model.fit(X, s)
        X_new = X.copy()
        X_new["id"] = X_new["id"] + 100000
        sets = model.predict_set(X_new)
        assert sets.shape == (len(X), 2)
        assert np.all(sets.any(axis=1))

    def test_works_with_bagging(self, pu_data):
        X, s, y = pu_data
        model = OOSPUClassifier(
            _base_est(), id_col="id", method="bagging", n_bags=8, random_state=0
        )
        model.fit(X, s)
        sets = model.predict_set(X, alpha=0.1)
        assert sets.shape == (len(X), 2)
        assert sets[y == 1, 1].mean() >= 0.8

    def test_works_with_weighted(self, pu_data):
        X, s, y = pu_data
        model = OOSPUClassifier(_base_est(), id_col="id", method="weighted", cv=3, random_state=0)
        model.fit(X, s)
        sets = model.predict_set(X, alpha=0.1)
        assert sets.shape == (len(X), 2)
        assert sets[y == 1, 1].mean() >= 0.8


class TestPriorCIFloor:
    @pytest.mark.parametrize("seed", [0, 2])
    def test_prior_ci_not_below_labeled_fraction(self, seed):
        """P(y=1) >= P(s=1): the CI must respect the same floor as the point estimate."""
        from sklearn.tree import DecisionTreeClassifier

        rng = np.random.RandomState(seed)
        n = 300
        X = pd.DataFrame({"id": np.arange(n), "a": rng.randn(n)})
        y_true = (rng.rand(n) < 0.5).astype(int)  # labels unrelated to x
        s = y_true * (rng.rand(n) < 0.9)
        model = OOSPUClassifier(
            DecisionTreeClassifier(max_depth=2),
            c_estimator="e3",
            random_state=seed,
            cv=3,
            calibration_method=None,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, s)
        assert model.prior_ci_[0] >= s.mean()
        assert model.prior_ci_[0] <= model.prior_ <= model.prior_ci_[1]


class TestRepeatedIdsAndGroups:
    """Noise labels on near-identical rows: an honest AUC is about 0.5."""

    @staticmethod
    def _noise(unit, n_pos=40, seed=0):
        rng = np.random.RandomState(seed)
        code = np.repeat(np.arange(120), 4)
        X = pd.DataFrame(rng.randn(120, 5)[code] + 1e-3 * rng.randn(480, 5), columns=list("abcde"))
        X["id"] = code if unit == "id" else np.arange(480)
        if unit == "group":
            X["grp"] = [f"g{c}" for c in code]
        s = (rng.permutation(120) < n_pos).astype(int)[code]
        return X, s, "grp" if unit == "group" else None

    @pytest.mark.parametrize("n_pos", [40, 80], ids=["few_positives", "few_unlabeled"])
    @pytest.mark.parametrize("unit", ["id", "group"])
    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("elkan-noto", {}),
            ("weighted", {}),
            ("bagging", {}),
            ("bagging", {"pos_bag_frac": 1.0}),
            ("bagging", {"bag_size": 10_000}),
        ],
    )
    def test_noise_scores_at_chance(self, method, params, unit, n_pos):
        aucs = []
        for seed in range(3):
            X, s, group_col = self._noise(unit, n_pos, seed)
            model = OOSPUClassifier(
                DecisionTreeClassifier(random_state=0),
                method=method,
                group_col=group_col,
                random_state=seed,
                **params,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                model.fit(X, s)
            aucs.append(roc_auc_score(s, model.predict_proba(X)[:, 1]))
        assert np.mean(aucs) < 0.62

    @pytest.mark.parametrize("unit", ["id", "group"])
    def test_every_unit_is_out_of_bag_as_a_whole(self, unit):
        X, s, group_col = self._noise(unit, n_pos=100)
        model = OOSPUClassifier(
            DecisionTreeClassifier(), method="bagging", group_col=group_col, random_state=0
        ).fit(X, s)
        oob = model._bag_oob_[[model._bag_id_to_row_[i] for i in X["id"]]]
        assert oob.any(axis=1).all()
        first = oob[::4]
        np.testing.assert_array_equal(oob, np.repeat(first, 4, axis=0))

    def test_saved_bagging_model_with_repeated_ids(self, tmp_path):
        X, s, _ = self._noise("id")
        model = OOSPUClassifier(
            DecisionTreeClassifier(random_state=0), method="bagging", random_state=0
        ).fit(X, s)
        save_model(model, tmp_path)
        np.testing.assert_array_equal(load_model(tmp_path).predict_proba(X), model.predict_proba(X))

    def test_single_positive_cannot_be_out_of_bag(self):
        X, _s, _ = self._noise("row")
        s = np.zeros(480, dtype=int)
        s[7] = 1
        model = OOSPUClassifier(DecisionTreeClassifier(), method="bagging", random_state=0)
        with pytest.raises(ValueError, match="1 IDs or groups are in every bag"):
            model.fit(X, s)
        with pytest.warns(UserWarning, match="in every bag"):
            probs = model.set_params(strict=False).fit(X, s).predict_proba(X)
        assert np.isfinite(probs).all()


def test_unit_codes_link_rows_through_ids_and_groups():
    ids = np.array([1, 1, 2, 3, 4, 5])
    groups = np.array(["a", "b", "b", None, "c", None], dtype=object)
    assert unit_codes(ids, groups).tolist() == [0, 0, 0, 1, 2, 3]
    assert unit_codes(ids).tolist() == [0, 0, 1, 2, 3, 4]
