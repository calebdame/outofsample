"""Positive-unlabeled (PU) learning with out-of-sample scores.

Provides ``OOSPUClassifier`` for binary problems where only some positives
are labeled (``s = 1``) and everything else is unlabeled (``s = 0``).
Implements:

- **Elkan-Noto (2008)**: fit an OOS classifier for ``P(s=1|x)``, estimate the
  labeling propensity ``c = P(s=1|y=1)`` from the out-of-sample scores, and
  correct ``P(y=1|x) = P(s=1|x) / c``. Assumes SCAR (labels selected
  completely at random among positives). The OOS machinery makes the required
  held-out scores free and leak-proof, and the calibration module supplies
  the calibrated probabilities the correction relies on.
- **Bagging PU (Mordelet & Vert 2014)**: an ensemble over bags built from a
  subsample of labeled positives plus a random draw of unlabeled rows treated
  as negatives. Each row is scored only by bags that did not train on it
  (out-of-bag), and the spread of its bag scores yields percentile —
  hence naturally asymmetric — uncertainty bands.
- **Propensity and class prior** (``_prior``): ``c`` is the labeled share of
  the purest top region of the out-of-sample ranking, the class prior is
  ``P(s=1) / c``. Exact when some region of the feature space holds only
  positives; otherwise the prior is an upper bound.
- **Iterative refinement** (self-training / pseudo-labeling, in the spirit of
  two-step PU methods and confident learning): repeatedly flip the most
  confident unlabeled rows to positive, gated by the corrected OOS
  probability (or the CI *lower* bound for bagging), monitored on a masked
  holdout of labeled positives, stopping on diminishing returns.

The intervals of ``c`` and the prior are asymmetric (score intervals of a
labeled share, or a percentile bootstrap for the Elkan-Noto estimators), and
so are the per-sample bands (bag-score percentiles).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_is_fitted

from ._calibration import OOSCalibratedClassifier
from ._estimators import OOSClassifier
from ._new_rows import check_new_rows
from ._prediction import routing_stats
from ._prior import C_ESTIMATORS, estimate_c, top_region
from ._routing import id_keys, migrate_fitted_state, route_ids, unit_codes
from ._rows import Rows, fit_rows, look_up, predict_rows, with_group_column
from ._sklearn import add_new_parameters
from ._time import TimeFolds
from ._validation import (
    reset_fitted_state,
    string_feature_names,
)

# Candidates of c_estimator="auto": the Elkan-Noto estimators
_AUTO_CANDIDATES = ("e1", "e3", "quantile")
_METHODS = ("elkan-noto", "weighted", "bagging")
_MAX_UNLABELED_BAG_FRAC = 0.8
# A prior interval wider than this, or one that reaches 1 (every row may be
# positive), triggers the "poorly determined" warning. On the study data the
# mean absolute error of the prior is 0.05 without and 0.20 with the warning
_WIDE_PRIOR_CI = 0.3


def _drawn_rows(rows: np.ndarray, draw_position: np.ndarray) -> np.ndarray:
    """The rows whose unit was drawn, in drawing order."""
    rows = rows[draw_position[rows] >= 0]
    return rows[np.argsort(draw_position[rows], kind="stable")]


def _pu_metric(
    corrected: np.ndarray, eval_rows: np.ndarray, threshold: float
) -> tuple[float, float]:
    """Lee & Liu (2003) PU criterion: recall^2 / P(y_hat = 1).

    A precision-recall proxy computable without true negatives. ``eval_rows``
    are known-positive rows (masked holdout when available, labeled positives
    otherwise).

    Returns:
        Tuple of ``(metric, recall)``.
    """
    if len(eval_rows) == 0:
        return 0.0, 0.0
    recall = float(np.mean(corrected[eval_rows] >= threshold))
    pos_rate = float(np.mean(corrected >= threshold))
    if pos_rate <= 0:
        return 0.0, recall
    return recall**2 / pos_rate, recall


def _sorted_nan_quantile(a: np.ndarray, q: float) -> np.ndarray:
    """Quantile of every row of an array whose rows are sorted, NaNs last.

    Same values as ``np.nanquantile(a, q, axis=1)`` (linear interpolation),
    without its per-row Python loop. Every row needs one number at least.
    """
    count = a.shape[1] - np.isnan(a).sum(axis=1)
    pos = q * (count - 1)
    low = np.floor(pos).astype(np.intp)
    high = np.minimum(low + 1, count - 1)
    rows = np.arange(len(a))
    x, y, t = a[rows, low], a[rows, high], pos - low
    diff = y - x
    # The two branches are the ones numpy uses, so the results are identical
    return np.where(t >= 0.5, y - diff * (1 - t), x + diff * t)


class OOSPUClassifier(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Positive-unlabeled classifier built on out-of-sample scores.

    Fit takes ``s`` (1 = labeled positive, 0 = unlabeled) instead of true
    labels and produces corrected probabilities ``P(y=1|x)``.

    Args:
        estimator: Any sklearn-compatible classifier with ``predict_proba``.
        method: ``"elkan-noto"`` (default), ``"weighted"`` (two-stage
            Elkan-Noto: retrain on weighted unlabeled duplicates for a
            sharper decision boundary; stage-2 probabilities are already
            corrected but NOT post-calibrated — prefer it for ranking and
            thresholded decisions, prefer ``"elkan-noto"`` when calibrated
            probability magnitudes matter), or ``"bagging"``.
        id_col: Column name, index, or None to recognize rows by
            their content.
        cv: Folds for the inner OOS classifier (Elkan-Noto method).
        random_state: Seed for folds, bags, masking, and bootstraps.
        verbose: Verbosity for the inner OOS classifier.
        group_col: Group column. All rows of a group share a fold, or for
            ``method="bagging"`` are in or out of a bag together.
        c_estimator: Estimator of the labeling propensity ``c``, which also
            sets the class prior ``P(s=1) / c``:

            - ``"top"`` (default) — the largest labeled share among the
              best-scored rows, with one standard error taken off. Uses only
              the ranking of the out-of-sample scores. Right when some region
              of the feature space holds only positives; otherwise ``c_`` is
              too small and ``prior_`` too large (see Note).
            - ``"e1"`` — mean calibrated score of the labeled positives
              (Elkan-Noto). Equals ``c`` times the average of ``P(y=1|x)``
              over the positives, so it is too small whenever the classes
              overlap: on public datasets the prior came out about twice too
              large. ``"e3"`` (maximum) and ``"quantile"`` are less biased
              and noisier.
            - ``"auto"`` — ``"e1"``, ``"e3"`` or ``"quantile"``, picked by
              masked-holdout validation (requires ``mask_frac > 0``).
        c_quantile: Quantile level for ``c_estimator="quantile"``.
        prior: Known class prior P(y=1). When given, ``c`` is derived as
            ``mean(s) / prior`` (SCAR identity) instead of estimated. Pass it
            whenever you know it: no estimator can replace it when no region
            holds only positives.
        calibration_method: Calibration for the inner classifier
            (Elkan-Noto only). Any ``OOSCalibratedClassifier`` method, or
            None for raw probabilities. The correction ``P(s=1|x) / c``
            assumes calibrated scores; the default ``"isotonic"`` gave the
            best corrected probabilities on public datasets.
        n_bags: Number of bags for ``method="bagging"``.
        bag_size: Unlabeled rows sampled per bag. Default: number of
            labeled positives. At most 80% of the unlabeled rows are used, so
            that these also receive out-of-bag scores. IDs with several rows (and
            groups) are sampled as a whole, so the size is approximate then.
        pos_bag_frac: Fraction of labeled positives sampled per bag.
            Below 1.0 so that positives also receive out-of-bag scores.
        mask_frac: Fraction of labeled positives hidden (relabeled as
            unlabeled) for internal validation. Drives ``c_estimator="auto"``
            selection and the refinement stopping rule. 0 disables masking.
        n_bootstrap: Bootstrap resamples for the ``c_``/``prior_`` CIs of the
            Elkan-Noto estimators and of a given ``prior``.
        ci_alpha: Miscoverage for all CIs (0.1 = 90% intervals, asymmetric
            by construction).
        refine_rounds: Maximum iterative-refinement rounds. 0 disables.
        flip_rate: Maximum fraction of currently-unlabeled rows flipped to
            positive per round.
        flip_threshold: Corrected-probability threshold a row must exceed
            to be flipped.
        ci_gated: For bagging, gate flips on the CI *lower* bound instead
            of the point score (robust to asymmetric uncertainty).
        patience: Refinement rounds without metric improvement before
            stopping.
        tol: Minimum metric improvement to reset patience.
        strict: If True (default), a leaky or partial custom CV splitter and
            prediction IDs whose type differs from the training IDs raise a
            ``ValueError`` instead of a ``UserWarning`` (they would otherwise
            produce in-sample scores).
        n_jobs: Number of folds fitted at the same time, in threads (-1: all
            cores). None fits them one after the other. The bags of
            ``method="bagging"`` are always fitted one after the other.

    Note:
        What ``prior_`` can and cannot tell. PU data alone do not determine
        the class prior. With labels selected at random among the positives
        they determine the largest prior that is possible, and that is what
        ``prior_`` estimates. It equals the true prior when some region of
        the feature space holds only positives (the best-scored rows are all
        positive). When even the best-scored rows are a mix, ``prior_`` is
        too large by the factor 1 / (share of positives among them), and no
        estimator can do better without more information. The data cannot
        show which case applies. A ``UserWarning`` is raised when the
        interval is wide (more than 0.3) or reaches 1.

        Measured on 19 public datasets with 5% to 50% of the positives
        labeled (3852 problems, random forest and gradient boosting): mean
        absolute error of ``prior_`` 0.04 to 0.05 where the best-scored 1% of
        the rows were at least 95% positive, 0.08 for 80% to 95%, 0.22 below
        80%; ``"e1"`` gave 0.10 to 0.16, 0.24 and 0.46.

        If labeled positives are easier to recognize than the other
        positives (labels not selected at random), ``c_`` is too large and
        ``prior_`` too small.

    Note:
        With ``refine_rounds > 0``, the final ``c_`` is estimated against the
        refined (pseudo-labeled) positive set, not the original SCAR labels —
        flipping confident rows into the positives weakens the strict SCAR
        interpretation of ``c_`` while typically improving the classifier.
        new_rows: Which model scores rows with unseen IDs. ``"global"`` (default)
            is one general model trained on all rows. ``"average"`` is the mean
            of the fold models; no general model is trained. ``method="bagging"``
            always takes the mean of all bags.

    Attributes:
        c_: Estimated labeling propensity P(s=1|y=1).
        c_ci_: Interval for ``c_`` (asymmetric). For ``"top"``: the lower end
            holds whenever labels are selected at random; the upper end
            assumes that the best-scored rows are all positive.
        prior_: Estimated (or provided) class prior P(y=1).
        prior_ci_: Interval for ``prior_``, ``P(s=1)`` divided by the ends of
            ``c_ci_``. For ``"top"`` the upper end holds whenever labels are
            selected at random (the true prior was below it in 99% of the
            measured problems); the lower end assumes a region with only
            positives (coverage of the whole interval 90% to 95% then, 56%
            where the best-scored rows were less than 80% positive). For the
            Elkan-Noto estimators it is a percentile bootstrap of the scores
            and covers only their sampling noise, not the bias of the
            estimator.
        c_estimator_: The resolved propensity estimator.
        oos_scores_: OOS scores P(s=1|x) in input row order.
        pu_validation_: Internal validation metrics (Lee-Liu criterion,
            labeled/masked recall, per-candidate scores for ``auto``) and,
            for ``"top"``, ``c_region``: the number of best-scored ``rows``
            the estimate of ``c`` rests on and the ``labeled`` rows among
            them.
        refine_history_: Per-round refinement records.
        flipped_ids_: IDs flipped from unlabeled to positive by refinement.
        pu_estimator_: The fitted inner model (OOS classifier for
            Elkan-Noto, the stage-2 OOS classifier for weighted, list of
            bag models for bagging).
        propensity_estimator_: Stage-1 P(s=1|x) model (weighted only).
        classes_: ``[0, 1]``.

    Examples:
        >>> model = OOSPUClassifier(RandomForestClassifier(), id_col="id")
        >>> model.fit(X, s)              # s: 1 = labeled positive, 0 = unlabeled
        >>> model.predict_proba(X)       # corrected P(y=1|x)
        >>> model.c_, model.c_ci_        # propensity with asymmetric CI
        >>> model.prior_, model.prior_ci_  # class prior (an upper bound, see Note)
        >>> model.predict_uncertainty(X) # per-sample [lower, upper]
    """

    # Polymorphic fitted attributes: an OOS classifier (elkan-noto), the
    # stage-2 OOS classifier (weighted), or a list of bag models (bagging)
    pu_estimator_: Any
    propensity_estimator_: Any

    def __init__(
        self,
        estimator: Any = None,
        *,
        method: str = "elkan-noto",
        id_col: str | int | None = "id",
        cv: int | Any = 5,
        random_state: int | None = None,
        verbose: int = 0,
        group_col: str | None = None,
        c_estimator: str = "top",
        c_quantile: float = 0.9,
        prior: float | None = None,
        calibration_method: str | None = "isotonic",
        n_bags: int = 30,
        bag_size: int | None = None,
        pos_bag_frac: float = 0.8,
        mask_frac: float = 0.2,
        n_bootstrap: int = 200,
        ci_alpha: float = 0.1,
        refine_rounds: int = 0,
        flip_rate: float = 0.02,
        flip_threshold: float = 0.5,
        ci_gated: bool = True,
        patience: int = 2,
        tol: float = 1e-4,
        strict: bool = True,
        n_jobs: int | None = None,
        new_rows: str = "global",
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.id_col = id_col
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.group_col = group_col
        self.c_estimator = c_estimator
        self.c_quantile = c_quantile
        self.prior = prior
        self.calibration_method = calibration_method
        self.n_bags = n_bags
        self.bag_size = bag_size
        self.pos_bag_frac = pos_bag_frac
        self.mask_frac = mask_frac
        self.n_bootstrap = n_bootstrap
        self.ci_alpha = ci_alpha
        self.refine_rounds = refine_rounds
        self.flip_rate = flip_rate
        self.flip_threshold = flip_threshold
        self.ci_gated = ci_gated
        self.patience = patience
        self.tol = tol
        self.strict = strict
        self.n_jobs = n_jobs
        self.new_rows = new_rows

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "c_")

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        add_new_parameters(self)
        migrate_fitted_state(self)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def refresh(self, X: Any, y: Any = None, **kwargs: Any) -> None:
        """Not supported: call ``fit`` on the full updated data instead.

        Raises:
            NotImplementedError: Always.
        """
        from ._refresh import refresh_unsupported

        refresh_unsupported(self)

    def fit(self, X: Any, s: Any, *, ids: Any | None = None) -> OOSPUClassifier:
        """Fit the PU classifier.

        Args:
            X: Training data, optionally containing the ID column.
            s: PU labels: 1 = labeled positive, 0 = unlabeled.
            ids: Explicit ID array when X does not contain an ID column.

        Returns:
            self
        """
        self._validate_params()
        reset_fitted_state(self)

        s_arr = np.asarray(s).ravel()
        uniq = set(np.unique(s_arr).tolist())
        if not uniq <= {0, 1}:
            raise ValueError(f"s must be binary (1=labeled positive, 0=unlabeled), got {uniq}")
        if uniq != {0, 1}:
            raise ValueError("s must contain both labeled positives (1) and unlabeled (0) rows")

        rows = fit_rows(self, X, ids)
        rng = np.random.RandomState(self.random_state)
        pos_rows = np.flatnonzero(s_arr == 1)

        # Masked holdout of labeled positives, when a decision needs it
        need_mask = self.c_estimator == "auto" or self.refine_rounds > 0
        mask_rows = np.array([], dtype=int)
        if need_mask and self.mask_frac > 0:
            n_mask = max(1, round(self.mask_frac * len(pos_rows)))
            mask_rows = rng.choice(pos_rows, size=min(n_mask, len(pos_rows) - 1), replace=False)
        elif self.c_estimator == "auto":
            raise ValueError("c_estimator='auto' requires mask_frac > 0")

        resolved_c_est = self.c_estimator if self.c_estimator != "auto" else "e1"
        validation: dict[str, Any] = {}
        refine_history: list[dict[str, Any]] = []
        labels = s_arr.copy()
        flipped = np.zeros(len(s_arr), dtype=bool)

        if need_mask:
            masked_labels = s_arr.copy()
            masked_labels[mask_rows] = 0
            fitres = self._fit_scores(X, masked_labels, ids, rng)
            scores = fitres["scores"]

            if self.c_estimator == "auto":
                resolved_c_est, candidates = self._select_c_estimator(
                    fitres, masked_labels, mask_rows, s_arr
                )
                validation["c_candidates"] = candidates

            c_masked = self._resolve_c(fitres, masked_labels, s_arr, resolved_c_est)
            corrected = self._corrected_scores(fitres, c_masked)
            _metric, masked_recall = _pu_metric(corrected, mask_rows, self.flip_threshold)
            validation["masked_recall"] = masked_recall

            if self.refine_rounds > 0:
                labels, refine_history, flipped = self._refine(
                    X,
                    s_arr,
                    masked_labels,
                    mask_rows,
                    resolved_c_est,
                    fitres,
                    base_recall=masked_recall,
                    c_base=c_masked,
                    ids=ids,
                    rng=rng,
                )
            # Final model retrains on unmasked labels below

        # ---- Final fit on the (possibly refined) unmasked labels ----
        final = self._fit_scores(X, labels, ids, rng)
        scores = final["scores"]

        self.c_estimator_ = resolved_c_est
        self._set_c_and_prior(final, labels, s_arr, resolved_c_est, rng, validation)

        corrected = self._corrected_scores(final, self.c_)
        # Sorted corrected scores of the ORIGINAL labeled positives — the
        # calibration set for conformal-PU prediction sets (any alpha at
        # predict time)
        self._pos_corrected_scores_ = np.sort(corrected[s_arr == 1])
        lee_liu, labeled_recall = _pu_metric(
            corrected, np.flatnonzero(s_arr == 1), self.flip_threshold
        )
        validation["lee_liu"] = lee_liu
        validation["labeled_recall"] = labeled_recall

        self.oos_scores_ = scores
        self.pu_validation_ = validation
        self.refine_history_ = refine_history
        self.flipped_ids_ = rows.ids[flipped]
        self.classes_ = np.array([0, 1])
        # Routing stats describe prediction calls, not fit's internal scoring
        self.__dict__.pop("_bag_last_routing_", None)
        router = getattr(self.pu_estimator_, "oos_classifier_", self.pu_estimator_)
        if hasattr(router, "__dict__"):
            vars(router).pop("last_routing_", None)

        return self

    @property
    def last_routing_(self) -> dict[str, Any]:
        """Routing statistics of the most recent prediction call.

        For ``method="bagging"``, ``n_seen`` counts rows scored by their
        out-of-bag models and ``fold_counts`` is empty; otherwise this
        delegates to the inner OOS model (see ``OOSClassifier.last_routing_``).
        """
        check_is_fitted(self)
        if self.method == "bagging":
            return self._bag_last_routing_
        return self.pu_estimator_.last_routing_

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_proba(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Predict corrected class probabilities P(y=1|x).

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, 2)``.
        """
        check_is_fitted(self)
        p = self._corrected_scores(self._score(X, ids), self.c_)
        return np.column_stack([1 - p, p])

    def predict(self, X: Any, *, ids: Any | None = None, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels from corrected probabilities.

        Args:
            X: Input data.
            ids: Explicit ID array.
            threshold: Decision threshold on the corrected probability.

        Returns:
            Array of 0/1 labels.
        """
        return (self.predict_proba(X, ids=ids)[:, 1] >= threshold).astype(int)

    def predict_set(self, X: Any, *, ids: Any | None = None, alpha: float = 0.1) -> np.ndarray:
        """Conformal-PU prediction sets with an asymmetric honest guarantee.

        Calibrated on the labeled positives' corrected OOS scores:

        - ``1 ∈ set  ⇔  p̂(y=1|x) >= t_lo`` where ``t_lo`` is the
          finite-sample-corrected lower alpha-quantile of those scores —
          under SCAR this guarantees ``P(1 ∈ set | y=1) >= 1-alpha``.
        - ``0 ∈ set  ⇔  p̂(y=1|x) < t_hi`` where ``t_hi`` is the
          corresponding upper quantile. With no labeled negatives this side
          is **best-effort** ("x scores below all but the top positives"),
          not a coverage guarantee.

        Thresholds are recomputed from the stored calibration scores, so any
        alpha works at predict time. Sets are never empty. Supported for all
        PU methods.

        Args:
            X: Input data.
            ids: Explicit ID array.
            alpha: Miscoverage rate for the positive-class guarantee.

        Returns:
            Boolean array of shape ``(n_samples, 2)``; column 0 marks
            ``0 ∈ set``, column 1 marks ``1 ∈ set``.
        """
        check_is_fitted(self)
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        p = self._corrected_scores(self._score(X, ids), self.c_)
        cal_scores = self._pos_corrected_scores_  # sorted ascending
        n = len(cal_scores)
        k_lo = int(np.floor(alpha * (n + 1)))
        t_lo = float(cal_scores[k_lo - 1]) if k_lo >= 1 else 0.0
        k_hi = min(int(np.ceil((1 - alpha) * (n + 1))), n)
        t_hi = float(cal_scores[k_hi - 1])
        t_hi = max(t_hi, t_lo)  # never allow an empty set
        include_one = p >= t_lo
        include_zero = p < t_hi
        return np.column_stack([include_zero, include_one])

    def predict_proba_interval(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Venn-ABERS probability intervals for P(y=1|x), c-CI adjusted.

        Combines the inner classifier's Venn-ABERS interval [p0, p1] with
        the interval of the propensity: ``[p0/c_hi, p1/c_lo]``, clipped
        to [0, 1]. Asymmetric by construction and always contains the point
        estimate from ``predict_proba``.

        Requires ``method="elkan-noto"`` with
        ``calibration_method="venn-abers"``.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        check_is_fitted(self)
        if self.method != "elkan-noto" or self.calibration_method != "venn-abers":
            raise ValueError(
                "predict_proba_interval requires method='elkan-noto' with "
                "calibration_method='venn-abers'"
            )
        interval = self.pu_estimator_.predict_proba_interval(X, ids=ids)
        c_lo, c_hi = self.c_ci_
        point = self.predict_proba(X, ids=ids)[:, 1]
        lower = np.clip(interval[:, 0] / max(c_hi, 1e-6), 0.0, 1.0)
        upper = np.clip(interval[:, 1] / max(c_lo, 1e-6), 0.0, 1.0)
        lower = np.minimum(lower, point)
        upper = np.maximum(upper, point)
        return np.column_stack([lower, upper])

    def predict_uncertainty(self, X: Any, *, ids: Any | None = None) -> np.ndarray:
        """Per-sample percentile intervals for the corrected probability.

        For Elkan-Noto, the interval propagates the interval of ``c``:
        ``[g/c_hi, g/c_lo]``. For bagging, per-sample bag-score percentiles
        are combined with the ``c`` CI. Both are asymmetric around the point
        estimate by construction; the interval always contains it.

        Args:
            X: Input data.
            ids: Explicit ID array.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns [lower, upper].
        """
        check_is_fitted(self)
        if self.method == "weighted":
            raise NotImplementedError(
                "predict_uncertainty is not available for method='weighted' "
                "(stage-2 probabilities have no c-propagation path). Use "
                "method='elkan-noto' or method='bagging' for uncertainty bands."
            )
        res = self._score(X, ids)
        point = np.clip(res["scores"] / self.c_, 0.0, 1.0)
        c_lo, c_hi = self.c_ci_

        if res.get("ci") is not None:
            score_lo, score_hi = res["ci"]
        else:
            score_lo = score_hi = res["scores"]

        lower = np.clip(score_lo / c_hi, 0.0, 1.0)
        upper = np.clip(score_hi / max(c_lo, 1e-6), 0.0, 1.0)
        # Guard: percentile bounds always bracket the point estimate
        lower = np.minimum(lower, point)
        upper = np.maximum(upper, point)
        return np.column_stack([lower, upper])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _validate_params(self) -> None:
        if isinstance(self.cv, TimeFolds):
            raise ValueError(
                "OOSPUClassifier does not support cv=TimeFolds(...): the labeling propensity is "
                "estimated once from the scores of all rows, so the scores of earlier rows would "
                "depend on later labels."
            )
        check_new_rows(self)
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}")
        if self.c_estimator not in (*C_ESTIMATORS, "auto"):
            raise ValueError(
                f"c_estimator must be one of {(*C_ESTIMATORS, 'auto')}, got {self.c_estimator!r}"
            )
        if self.method == "weighted" and self.c_estimator == "auto":
            raise ValueError(
                "c_estimator='auto' is not supported with method='weighted': the "
                "selection metric is computed on stage-2 outputs, which do not "
                "vary with the c candidate. Pick 'top', 'e1', 'e3', or 'quantile'."
            )
        if self.prior is not None and not 0 < self.prior <= 1:
            raise ValueError(f"prior must be in (0, 1], got {self.prior}")
        if not 0 <= self.mask_frac < 1:
            raise ValueError(f"mask_frac must be in [0, 1), got {self.mask_frac}")

    def _resolve_c(
        self,
        fitres: dict[str, Any],
        labels: np.ndarray,
        s_orig: np.ndarray,
        c_est: str,
    ) -> float:
        """Propensity from the SCAR identity when the prior is known, else estimated."""
        if self.prior is not None:
            return float(min(s_orig.mean() / self.prior, 1.0))
        scores = self._c_scores(fitres, c_est)
        return estimate_c(scores[labels == 1], scores[labels == 0], c_est, self.c_quantile)

    @staticmethod
    def _c_scores(fitres: dict[str, Any], c_est: str) -> np.ndarray:
        """The scores an estimator of c reads.

        ``"top"`` only ranks the rows and does that best on the scores of the
        base model: per-fold calibrators map equal scores of different folds
        to different values and tie many rows. The Elkan-Noto estimators need
        the calibrated probabilities ``P(s=1|x)``.
        """
        if c_est == "top" and fitres.get("rank") is not None:
            return fitres["rank"]
        return fitres["scores"]

    def _set_c_and_prior(
        self,
        fitres: dict[str, Any],
        labels: np.ndarray,
        s_orig: np.ndarray,
        c_est: str,
        rng: np.random.RandomState,
        validation: dict[str, Any],
    ) -> None:
        """Set ``c_``, ``prior_`` and their intervals from the final scores."""
        scores = fitres["scores"]
        floor = float(s_orig.mean())  # the prior is at least the labeled share
        if self.prior is not None or c_est != "top":
            self.c_ = self._resolve_c(fitres, labels, s_orig, c_est)
            if self.prior is not None:
                self.prior_ = float(self.prior)
            else:
                self.prior_ = float(np.clip(scores.mean() / self.c_, floor, 1.0))
            self.c_ci_, self.prior_ci_ = self._bootstrap_cis(scores, labels, s_orig, c_est, rng)
            return

        rank = self._c_scores(fitres, c_est)
        region = top_region(rank[labels == 1], rank[labels == 0], alpha=self.ci_alpha)
        # SCAR identity P(s=1) = c * P(y=1), with the (possibly refined) labels
        rate = float(labels.mean())
        self.c_ = region.c
        self.c_ci_ = (region.c_low, region.c_high)
        self.prior_ = float(np.clip(rate / region.c, floor, 1.0))
        self.prior_ci_ = (
            float(np.clip(rate / region.c_high, floor, self.prior_)),
            float(np.clip(rate / region.c_low, self.prior_, 1.0)),
        )
        validation["c_region"] = {"rows": region.rows, "labeled": region.labeled}
        low, high = self.prior_ci_
        if high - low > _WIDE_PRIOR_CI or high >= 0.99:
            warnings.warn(
                f"The class prior is poorly determined: estimate {self.prior_:.2f}, "
                f"{100 * (1 - self.ci_alpha):.0f}% interval {low:.2f} to {high:.2f} "
                f"({int(labels.sum())} labeled positives). The scores do not single out "
                "a region that clearly holds only positives. Use more labeled positives "
                "or a better model, or pass the prior if you know it.",
                UserWarning,
                stacklevel=3,
            )

    def _select_c_estimator(
        self,
        fitres: dict[str, Any],
        masked_labels: np.ndarray,
        mask_rows: np.ndarray,
        s_orig: np.ndarray,
    ) -> tuple[str, dict[str, float]]:
        """Pick the c estimator maximizing the masked-holdout Lee-Liu criterion."""
        scores = fitres["scores"]
        candidates: dict[str, float] = {}
        best_est, best_metric = "e1", -np.inf
        for est in _AUTO_CANDIDATES:
            c_val = self._resolve_c(fitres, masked_labels, s_orig, est)
            corrected = np.clip(scores / c_val, 0.0, 1.0)
            metric, _recall = _pu_metric(corrected, mask_rows, self.flip_threshold)
            candidates[est] = metric
            if metric > best_metric:
                best_metric, best_est = metric, est
        return best_est, candidates

    def _refine(
        self,
        X: Any,
        s_orig: np.ndarray,
        masked_labels: np.ndarray,
        mask_rows: np.ndarray,
        c_est: str,
        fitres: dict[str, Any],
        *,
        base_recall: float,
        c_base: float,
        ids: Any | None,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
        """Iterative pseudo-labeling loop with masked-holdout stopping.

        Flips the most confident unlabeled rows to positive each round,
        gated by the corrected OOS probability (or the CI lower bound when
        ``ci_gated`` and bagging). Masked rows are never flipped or trained
        on, keeping the stopping metric honest.

        The stopping metric is the recovery recall of the masked positives,
        corrected with the *baseline* propensity ``c_base`` — freezing c
        keeps rounds comparable (re-estimating c each round would rise as
        confident rows are flipped in, deflating corrected scores and
        spuriously rejecting good flips). Rounds that improve recall reset
        patience; plateau rounds (within a small band) keep their flips but
        count toward patience; degrading rounds are rejected outright.

        Returns:
            Tuple of ``(final_labels, history, flipped_mask)`` where
            final_labels has the masked positives restored.
        """
        labels = masked_labels.copy()
        in_mask = np.zeros(len(labels), dtype=bool)
        in_mask[mask_rows] = True

        # Slack band for plateau detection: recall over the masked holdout is
        # granular (steps of 1/len(mask)), so allow two samples of noise
        band = max(self.tol, 2.0 / max(1, len(mask_rows)))

        best_metric = base_recall
        best_labels = labels.copy()
        stale = 0
        history: list[dict[str, Any]] = []
        cur = fitres

        for round_i in range(1, self.refine_rounds + 1):
            if self.ci_gated and cur.get("ci") is not None:
                gate = np.clip(cur["ci"][0] / c_base, 0.0, 1.0)  # CI lower bound
            else:
                gate = self._corrected_scores(cur, c_base)

            candidates = (labels == 0) & ~in_mask & (gate > self.flip_threshold)
            budget = int(self.flip_rate * (labels == 0).sum())
            n_flip = min(int(candidates.sum()), budget)
            if n_flip <= 0:
                break

            cand_rows = np.flatnonzero(candidates)
            chosen = cand_rows[np.argsort(gate[cand_rows])[::-1][:n_flip]]
            labels[chosen] = 1

            cur = self._fit_scores(X, labels, ids, rng)
            corrected = self._corrected_scores(cur, c_base)
            metric = float(np.mean(corrected[mask_rows] >= self.flip_threshold))
            c_round = self._resolve_c(cur, labels, s_orig, c_est)
            history.append(
                {"round": round_i, "n_flipped": int(n_flip), "metric": metric, "c": c_round}
            )

            if metric > best_metric + self.tol:
                # Improvement: keep flips, reset patience
                best_metric = metric
                best_labels = labels.copy()
                stale = 0
            elif metric >= best_metric - band:
                # Plateau: flips passed the confidence gate and did not hurt
                # recovery — keep them, but count toward patience
                best_labels = labels.copy()
                stale += 1
            else:
                # Degradation: reject this round's flips
                labels = best_labels.copy()
                stale += 1
            if stale >= self.patience:
                break

        final_labels = best_labels
        final_labels[mask_rows] = 1  # restore the masked positives
        flipped = (final_labels == 1) & (s_orig == 0) & ~in_mask
        return final_labels, history, flipped

    # ------------------------------------------------------------------
    # Scoring backends
    # ------------------------------------------------------------------

    @staticmethod
    def _corrected_scores(fitres: dict[str, Any], c: float) -> np.ndarray:
        """Corrected P(y=1|x) from a backend result.

        The weighted backend returns already-corrected probabilities; the
        others divide raw P(s=1|x) by the propensity c.
        """
        if fitres.get("corrected") is not None:
            return fitres["corrected"]
        return np.clip(fitres["scores"] / c, 0.0, 1.0)

    def _fit_scores(
        self,
        X: Any,
        labels: np.ndarray,
        ids: Any | None,
        rng: np.random.RandomState,
    ) -> dict[str, Any]:
        """Fit the chosen backend and return OOS scores P(s=1|x) in row order.

        Returns:
            Dict with ``"scores"`` (n,), ``"ci"`` — a ``(lower, upper)`` pair
            of arrays for bagging, None otherwise — and ``"corrected"`` —
            already-corrected P(y=1|x) for the weighted backend, None
            otherwise.
        """
        if self.method == "elkan-noto":
            return self._fit_elkan_noto(X, labels, ids)
        if self.method == "weighted":
            return self._fit_weighted(X, labels, ids)
        return self._fit_bagging(X, labels, ids, rng)

    def _fit_weighted(self, X: Any, labels: np.ndarray, ids: Any | None) -> dict[str, Any]:
        """Two-stage weighted Elkan-Noto (2008, weighted-samples variant).

        Stage 1 fits the standard propensity model g(x) = P(s=1|x) and
        estimates c. Stage 2 retrains on labeled positives (weight 1) plus
        each unlabeled row duplicated as a positive with weight
        ``w(x) = clip(((1-c)/c) * g/(1-g), 0, 1)`` and a negative with weight
        ``1-w(x)``. The duplicated copies share the original row's ID and
        group, so the duplicate-ID or group split keeps them in one fold
        (leak-free). The stage-2 model predicts P(y=1|x) directly — no /c correction.
        """
        stage1 = self._fit_elkan_noto(X, labels, ids)
        self.propensity_estimator_ = self.pu_estimator_
        g = stage1["scores"]

        if self.prior is not None:
            c_w = float(min(labels.mean() / self.prior, 1.0))
        else:
            c_est = self.c_estimator if self.c_estimator != "auto" else "e1"
            c_scores = self._c_scores(stage1, c_est)
            c_w = estimate_c(c_scores[labels == 1], c_scores[labels == 0], c_est, self.c_quantile)

        rows = fit_rows(self, X, ids)
        X_features, id_array, _groups = rows
        # Stage 2 keeps groups together too
        X_features = with_group_column(self, X_features, rows)
        pos = labels == 1
        unl = ~pos
        g_u = g[unl]
        w = np.clip((1 - c_w) / max(c_w, 1e-6) * g_u / np.clip(1 - g_u, 1e-6, None), 0.0, 1.0)

        X_pos = X_features.iloc[np.flatnonzero(pos)]
        X_unl = X_features.iloc[np.flatnonzero(unl)]
        X_stage2 = pd.concat([X_pos, X_unl, X_unl], ignore_index=True)
        y_stage2 = np.concatenate(
            [
                np.ones(pos.sum(), dtype=int),
                np.ones(unl.sum(), dtype=int),
                np.zeros(unl.sum(), dtype=int),
            ]
        )
        weights = np.concatenate([np.ones(pos.sum()), w, 1 - w])
        ids_stage2 = np.concatenate([id_array[pos], id_array[unl], id_array[unl]])

        inner = OOSClassifier(
            estimator=self.estimator,
            id_col=None,
            cv=self.cv,
            random_state=self.random_state,
            verbose=self.verbose,
            group_col=self.group_col,
            strict=self.strict,
            n_jobs=self.n_jobs,
            new_rows=self.new_rows,
        )
        with warnings.catch_warnings():
            # Duplicated IDs are the point: they force group-consistent folds
            warnings.filterwarnings("ignore", message="Duplicate IDs detected")
            inner.fit(X_stage2, y_stage2, ids=ids_stage2, sample_weight=weights)
        self.pu_estimator_ = inner

        corrected = inner.predict_proba(X_features, ids=id_array)[:, 1]
        return {"scores": g, "ci": None, "corrected": corrected, "rank": stage1.get("rank")}

    def _fit_elkan_noto(self, X: Any, labels: np.ndarray, ids: Any | None) -> dict[str, Any]:
        if self.calibration_method is None:
            inner: Any = OOSClassifier(
                estimator=self.estimator,
                id_col=self.id_col,
                cv=self.cv,
                random_state=self.random_state,
                verbose=self.verbose,
                group_col=self.group_col,
                strict=self.strict,
                n_jobs=self.n_jobs,
                new_rows=self.new_rows,
            )
        else:
            inner = OOSCalibratedClassifier(
                estimator=self.estimator,
                id_col=self.id_col,
                cv=self.cv,
                random_state=self.random_state,
                verbose=self.verbose,
                calibration_method=self.calibration_method,
                group_col=self.group_col,
                strict=self.strict,
                n_jobs=self.n_jobs,
                new_rows=self.new_rows,
            )
        inner.fit(X, labels, ids=ids)
        # predict_proba on training rows routes through the held-out fold
        # models (and their calibrators): true OOS scores
        scores = inner.predict_proba(X, ids=ids)[:, 1]
        rank = None
        if self.calibration_method is not None and self.prior is None and self._ranks_rows():
            # Out-of-sample scores of the base model, before calibration
            rank = inner.oos_classifier_.predict_proba(X, ids=ids)[:, 1]
        self.pu_estimator_ = inner
        self.n_features_in_ = inner.n_features_in_
        if hasattr(inner, "feature_names_in_"):
            self.feature_names_in_ = inner.feature_names_in_
        return {"scores": scores, "ci": None, "rank": rank}

    def _ranks_rows(self) -> bool:
        """Whether the propensity estimator reads the ranking of the rows."""
        return self.c_estimator == "top"

    def _fit_bagging(
        self,
        X: Any,
        labels: np.ndarray,
        ids: Any | None,
        rng: np.random.RandomState,
    ) -> dict[str, Any]:
        fitted = fit_rows(self, X, ids)
        X_features, id_array, groups = fitted

        # Bags sample units (IDs, or groups with group_col), never single rows
        # of a unit, and a bag has seen a unit as soon as it trains on one row
        units = unit_codes(id_array, groups)
        bags = self._draw_bags(units, labels, rng)
        models = []
        odds = []
        for pos_draw, unl_draw in bags:
            pos_rows = _drawn_rows(np.flatnonzero(labels == 1), pos_draw[units])
            unl_rows = _drawn_rows(np.flatnonzero(labels == 0), unl_draw[units])
            rows = np.concatenate([pos_rows, unl_rows])
            y_bag = np.repeat([1, 0], [len(pos_rows), len(unl_rows)])
            model = clone(self.estimator)
            model.fit(X_features.iloc[rows], y_bag)
            models.append(model)
            odds.append(len(pos_rows) / len(unl_rows))

        self.pu_estimator_ = models
        self._bag_models_ = models
        # A bag holds far more labeled rows per unlabeled row than the data,
        # so its model predicts P(s=1|x) for the bag, not for the data. The
        # ratio of the two odds turns one into the other
        data_odds = np.count_nonzero(labels == 1) / np.count_nonzero(labels == 0)
        self._bag_shift_ = data_odds / np.asarray(odds)
        # Out-of-bag membership, one row per distinct ID
        id_rows: dict[Any, int] = {}
        for row, key in enumerate(id_keys(id_array)):
            id_rows.setdefault(key, row)
        unit_oob = np.column_stack([(pos < 0) & (unl < 0) for pos, unl in bags])
        self._bag_oob_ = unit_oob[units[list(id_rows.values())]]
        self._bag_id_to_row_ = {key: i for i, key in enumerate(id_rows)}
        self._bag_group_to_row_ = None
        if groups is not None:
            # All rows of a group are out-of-bag together, so any of them will do
            row_numbers = route_ids(self._bag_id_to_row_, id_array).tolist()
            self._bag_group_to_row_ = dict(zip(id_keys(groups), row_numbers, strict=True))
        self.n_features_in_ = X_features.shape[1]
        feature_names = string_feature_names(X_features)
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        return self._bag_scores(X_features, self._bag_rows(fitted))

    def _bag_rows(self, rows: Rows) -> np.ndarray:
        """Row of the out-of-bag matrix for each row, ``-1`` for unseen IDs and groups."""
        return look_up(rows, self._bag_id_to_row_, getattr(self, "_bag_group_to_row_", None))

    def _draw_bags(
        self, units: np.ndarray, labels: np.ndarray, rng: np.random.RandomState
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Draw the units of every bag so that each unit is out-of-bag at least once.

        Args:
            units: Unit number of every row.
            labels: PU labels.
            rng: Random state.

        Returns:
            Per bag, two arrays over the units: the position in which the
            unit's labeled positives and its unlabeled rows were drawn, or -1
            when they are not in the bag.
        """
        n_units = int(units.max()) + 1
        pos_pool = pd.unique(units[labels == 1])
        unl_pool = pd.unique(units[labels == 0])
        n_unl_rows = int(np.count_nonzero(labels == 0))
        bag_size = self.bag_size
        if bag_size is None:
            bag_size = int(np.count_nonzero(labels == 1))
        # Leave enough unlabeled rows out of every bag to score them. A row
        # scored by a single bag would not be comparable to an average of many
        bag_size = min(bag_size, max(1, int(_MAX_UNLABELED_BAG_FRAC * n_unl_rows)))
        n_pos_in = max(1, round(self.pos_bag_frac * len(pos_pool)))
        n_unl_in = max(1, round(bag_size * len(unl_pool) / n_unl_rows))

        bags = []
        for _ in range(self.n_bags):
            pos_draw = np.full(n_units, -1)
            unl_draw = np.full(n_units, -1)
            pos_draw[rng.choice(pos_pool, size=n_pos_in, replace=False)] = np.arange(n_pos_in)
            unl_draw[rng.choice(unl_pool, size=n_unl_in, replace=False)] = np.arange(n_unl_in)
            bags.append((pos_draw, unl_draw))

        # A unit that is in every bag could only be scored in-sample. Leave it
        # out of one bag, spreading such units over the bags
        never_oob = np.flatnonzero(np.all([(p >= 0) | (u >= 0) for p, u in bags], axis=0))
        n_stuck = 0
        for i, unit in enumerate(never_oob.tolist()):
            for offset in range(self.n_bags):
                bag = bags[(i + offset) % self.n_bags]
                others = [np.count_nonzero(np.delete(draw, unit) >= 0) for draw in bag]
                if all(others):  # the bag keeps at least one unit of each class
                    for draw in bag:
                        draw[unit] = -1
                    break
            else:
                n_stuck += 1
        if n_stuck:
            message = (
                f"{n_stuck} IDs or groups are in every bag because a class has too few of "
                "them to leave one out, so their scores are in-sample. Use more labeled "
                "data or method='elkan-noto'."
            )
            if self.strict:
                raise ValueError(message + " Pass strict=False to only warn.")
            warnings.warn(message, UserWarning, stacklevel=4)
        return bags

    def _bag_scores(self, X_features: pd.DataFrame, bag_rows: np.ndarray) -> dict[str, Any]:
        """Aggregate per-bag scores using each row's out-of-bag models.

        Known IDs use only the bags that did not train on them; unseen IDs
        use all bags. Per-sample intervals are percentile-based over the
        selected bag scores — asymmetric whenever the score spread is.

        Every bag score is first moved from the class balance of its bag to
        that of the data, so that the average estimates ``P(s=1|x)`` and
        ``c`` is the labeling propensity, as for the other methods.
        """
        all_scores = np.column_stack(
            [m.predict_proba(X_features)[:, 1] for m in self._bag_models_]
        )  # (m, n_bags)
        # Models saved by 1.1.0 have no shift: their c_ was estimated on the
        # bag scale and still fits their scores
        shift = getattr(self, "_bag_shift_", None)
        if shift is not None:
            weighted = all_scores * shift
            all_scores = weighted / (weighted + 1.0 - all_scores)

        use = np.ones_like(all_scores, dtype=bool)
        seen = bag_rows >= 0
        use[seen] = self._bag_oob_[bag_rows[seen]]
        use[~use.any(axis=1)] = True  # in every bag (strict=False only)

        masked = np.where(use, all_scores, np.nan)
        scores = np.nanmean(masked, axis=1)
        masked.sort(axis=1)  # NaN last
        lo = _sorted_nan_quantile(masked, self.ci_alpha / 2)
        hi = _sorted_nan_quantile(masked, 1 - self.ci_alpha / 2)
        return {"scores": scores, "ci": (lo, hi)}

    def _score(self, X: Any, ids: Any | None) -> dict[str, Any]:
        """Score arbitrary rows with the fitted backend (fold/bag routed)."""
        if self.method != "bagging":
            self.pu_estimator_.new_rows = self.new_rows
        if self.method == "elkan-noto":
            scores = self.pu_estimator_.predict_proba(X, ids=ids)[:, 1]
            return {"scores": scores, "ci": None}
        if self.method == "weighted":
            rows = predict_rows(self, X, ids)
            X_features = with_group_column(self, rows.features, rows)
            corrected = self.pu_estimator_.predict_proba(X_features, ids=rows.ids)[:, 1]
            return {"scores": corrected, "ci": None, "corrected": corrected}
        rows = predict_rows(self, X, ids)
        bag_rows = self._bag_rows(rows)
        self._bag_last_routing_ = routing_stats(np.where(bag_rows >= 0, 0, -1), None)
        return self._bag_scores(rows.features, bag_rows)

    # ------------------------------------------------------------------
    # Bootstrap CIs
    # ------------------------------------------------------------------

    def _bootstrap_cis(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        s_orig: np.ndarray,
        c_est: str,
        rng: np.random.RandomState,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Percentile bootstrap CIs for c and the prior (asymmetric).

        For the Elkan-Noto estimators and a given prior. Resamples the
        labeled-positive scores for ``c`` and, jointly, all scores for
        ``E[g]`` so the prior CI reflects both sources. The interval is
        widened, if needed, to contain the point estimate. It shows the
        sampling noise of the scores only: the bias of ``"e1"`` under class
        overlap is not in it.
        """
        n = len(scores)
        a = self.ci_alpha
        c_samples = np.empty(self.n_bootstrap)
        prior_samples = np.empty(self.n_bootstrap)

        if self.prior is not None:
            # c = mean(s) / prior: resample the observed labels
            for b in range(self.n_bootstrap):
                s_b = s_orig[rng.randint(0, n, n)]
                c_samples[b] = min(s_b.mean() / self.prior, 1.0)
            prior_samples[:] = self.prior
        else:
            # The prior can never be below the labeled fraction; the point
            # estimate is clipped there, so the bootstrap samples are too
            floor = float(s_orig.mean())
            pos_scores = scores[labels == 1]
            n_pos = len(pos_scores)
            for b in range(self.n_bootstrap):
                resampled = pos_scores[rng.randint(0, n_pos, n_pos)]
                c_b = estimate_c(resampled, scores[:0], c_est, self.c_quantile)
                e_g = scores[rng.randint(0, n, n)].mean()
                c_samples[b] = c_b
                prior_samples[b] = np.clip(e_g / c_b, floor, 1.0)

        def _ci(samples: np.ndarray, point: float) -> tuple[float, float]:
            lo = float(np.percentile(samples, 100 * a / 2))
            hi = float(np.percentile(samples, 100 * (1 - a / 2)))
            return min(lo, point), max(hi, point)

        return _ci(c_samples, self.c_), _ci(prior_samples, self.prior_)
