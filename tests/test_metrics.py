"""Tests for metrics computation and scoring parameter."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score

from outofsample import OOSClassifier, OOSRegressor


class TestDefaultMetrics:
    def test_classifier_default_metrics(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(max_iter=1000), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        overall = model.cv_results_["overall"]
        assert "accuracy" in overall
        assert "balanced_accuracy" in overall
        assert "f1" in overall
        assert "precision" in overall
        assert "recall" in overall

    def test_regressor_default_metrics(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), id_col="id", cv=3, random_state=0)
        model.fit(X, y)
        overall = model.cv_results_["overall"]
        assert "r2" in overall
        assert "neg_mean_squared_error" in overall
        assert "neg_mean_absolute_error" in overall


class TestScoringParameter:
    def test_string_scoring(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring="accuracy",
        )
        model.fit(X, y)
        assert "accuracy" in model.cv_results_["overall"]

    def test_list_scoring(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy", "f1"],
        )
        model.fit(X, y)
        overall = model.cv_results_["overall"]
        assert "accuracy" in overall
        assert "f1" in overall

    def test_dict_scoring_with_string_values(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring={"acc": "accuracy", "f": "f1_weighted"},
        )
        model.fit(X, y)
        overall = model.cv_results_["overall"]
        assert "acc" in overall
        assert "f" in overall

    def test_dict_scoring_with_callable(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring={"my_acc": accuracy_score},
        )
        model.fit(X, y)
        assert "my_acc" in model.cv_results_["overall"]

    def test_invalid_scoring_type_raises(self, binary_clf_small):
        from outofsample._metrics import resolve_scoring

        with pytest.raises(ValueError, match="scoring must be"):
            resolve_scoring(42, is_classifier=True)

    def test_per_fold_metrics(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy"],
        )
        model.fit(X, y)
        folds = model.cv_results_["folds"]
        assert len(folds) == 3
        for fold_metrics in folds:
            assert "accuracy" in fold_metrics


class TestProbabilityMetrics:
    def test_log_loss_metric(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["accuracy", "log_loss"],
        )
        model.fit(X, y)
        assert "log_loss" in model.cv_results_["overall"]

    def test_roc_auc_metric(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["roc_auc"],
        )
        model.fit(X, y)
        assert "roc_auc" in model.cv_results_["overall"]

    def test_multiclass_roc_auc(self, multiclass_data):
        X, y = multiclass_data
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=3,
            random_state=0,
            scoring=["roc_auc_ovr"],
        )
        model.fit(X, y)
        assert "roc_auc_ovr" in model.cv_results_["overall"]


class TestFoldMissingClasses:
    """Fold metrics must use the full class set, not the labels present in a fold."""

    def test_multiclass_fold_uses_weighted_average(self):
        from sklearn.metrics import f1_score

        from outofsample._metrics import compute_fold_metrics

        yt = np.array([1, 2, 1, 2, 2])
        yp = np.array([1, 2, 2, 2, 1])
        res = compute_fold_metrics(yt, yp, None, True, {"f1": "f1"}, classes=np.array([0, 1, 2]))
        assert res["f1"] == pytest.approx(f1_score(yt, yp, average="weighted"))

    def test_multiclass_fold_roc_auc_not_binary(self):
        """A 3-class fold holding only labels {1, 2} must not be scored as binary.

        Scoring it as binary would pair the class-1 probability column with
        label 2 as the positive class, inverting the AUC.
        """
        from outofsample._metrics import compute_fold_metrics

        yt = np.array([1, 1, 2, 2])
        prob = np.array([[0.1, 0.8, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = compute_fold_metrics(
                yt, yt, prob, True, {"roc_auc": "roc_auc"}, classes=np.array([0, 1, 2])
            )
        assert "roc_auc" not in res or np.isnan(res["roc_auc"]) or res["roc_auc"] > 0.5

    def test_log_loss_reported_for_every_fold(self):
        from sklearn.model_selection import KFold

        rng = np.random.RandomState(0)
        n = 60
        X = pd.DataFrame({"id": np.arange(n), "feat1": rng.randn(n), "feat2": rng.randn(n)})
        y = (X["feat1"] > 0).astype(int).to_numpy().copy()
        y[:4] = 2  # rare class lands in the first unshuffled fold only
        model = OOSClassifier(
            LogisticRegression(max_iter=1000),
            id_col="id",
            cv=KFold(3),
            scoring=["neg_log_loss"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(X, y)
        assert all("neg_log_loss" in fold for fold in model.cv_results_["folds"])

    def test_binary_string_labels_f1(self):
        rng = np.random.RandomState(0)
        n = 60
        X = pd.DataFrame({"id": np.arange(n), "feat1": rng.randn(n), "feat2": rng.randn(n)})
        y = np.where(X["feat1"] > 0, "yes", "no")
        model = OOSClassifier(
            LogisticRegression(), id_col="id", cv=3, random_state=0, scoring=["f1", "precision"]
        )
        model.fit(X, y)
        assert {"f1", "precision"} <= set(model.cv_results_["overall"])


class TestUnknownMetric:
    def test_unknown_metric_name_raises(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(), id_col="id", cv=3, random_state=0, scoring=["acuracy"]
        )
        with pytest.raises(ValueError, match=r"Unknown metric.*acuracy"):
            model.fit(X, y)

    def test_unknown_metric_name_warns_when_not_strict(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(),
            id_col="id",
            cv=3,
            random_state=0,
            scoring={"acc": "accuracy", "typo": "acuracy"},
            strict=False,
        )
        with pytest.warns(UserWarning, match="Unknown metric"):
            model.fit(X, y)
        assert set(model.cv_results_["overall"]) == {"acc"}


class TestCallableScoring:
    def test_metric_function_with_kwargs(self, binary_clf_small):
        from sklearn.metrics import fbeta_score

        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(),
            id_col="id",
            cv=3,
            random_state=0,
            scoring={"f2": lambda yt, yp: fbeta_score(yt, yp, beta=2)},
        )
        model.fit(X, y)
        oos = model.get_oos_predictions()
        y_oos = y[np.concatenate(model.oos_index_)]
        expected = fbeta_score(y_oos, oos["predictions"], beta=2)
        assert model.cv_results_["overall"]["f2"] == pytest.approx(expected)

    def test_sklearn_scorer_object_rejected(self, binary_clf_small):
        from sklearn.metrics import f1_score, make_scorer

        X, y = binary_clf_small
        model = OOSClassifier(
            LogisticRegression(), id_col="id", cv=3, scoring={"f1": make_scorer(f1_score)}
        )
        with pytest.raises(TypeError, match="scorer objects"):
            model.fit(X, y)

    def test_non_callable_rejected(self, binary_clf_small):
        X, y = binary_clf_small
        model = OOSClassifier(LogisticRegression(), id_col="id", cv=3, scoring={"x": 3})
        with pytest.raises(TypeError, match="metric function"):
            model.fit(X, y)
