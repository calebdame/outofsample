"""Tests for metrics computation and scoring parameter."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC

from outofsample import (
    OOSClassifier,
    OOSRegressor,
    OOSRepeated,
    OOSStackingClassifier,
    model_report,
)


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

    def test_weighted_average_counts_the_rows_of_the_fold(self):
        from sklearn.metrics import f1_score

        from outofsample._metrics import compute_fold_metrics

        yt = np.array([1, 2, 1, 2, 2])
        yp = np.array([1, 2, 2, 2, 1])
        res = compute_fold_metrics(
            yt, yp, None, True, {"f1": "f1_weighted"}, classes=np.array([0, 1, 2])
        )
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
        expected = fbeta_score(y, oos["prediction"], beta=2)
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


class TestSklearnNames:
    """Names of scikit-learn scorers give the values of the scorers."""

    @pytest.mark.parametrize("n_classes", [2, 3])
    @pytest.mark.parametrize("name", ["average_precision", "neg_brier_score", "neg_log_loss"])
    def test_probability_metrics(self, name, n_classes):
        rng = np.random.RandomState(0)
        X = rng.randn(400, n_classes)
        labels = np.array(["x", "y", "z"])[(X + rng.randn(400, n_classes)).argmax(axis=1)]
        model = OOSClassifier(LogisticRegression(), id_col=None, cv=4, scoring=name)
        got = model.fit(X, labels).cv_results_["overall"][name]
        probs = model.predict_proba(X)
        truth = labels[:, None] == model.classes_
        expected = {
            "average_precision": lambda: average_precision_score(
                truth[:, 1] if n_classes == 2 else truth, probs[:, 1] if n_classes == 2 else probs
            ),
            "neg_brier_score": lambda: (
                -((probs - truth) ** 2).sum(axis=1).mean() / (2 if n_classes == 2 else 1)
            ),
            "neg_log_loss": lambda: -log_loss(labels, probs),
        }[name]()
        assert got == pytest.approx(expected)

    def test_rmse(self, regression_data):
        X, y = regression_data
        model = OOSRegressor(LinearRegression(), cv=3, scoring="neg_root_mean_squared_error")
        got = model.fit(X, y).cv_results_["overall"]["neg_root_mean_squared_error"]
        assert got == pytest.approx(-np.sqrt(np.mean((y - model.predict(X)) ** 2)))

    def test_defaults_judge_probabilities(self):
        rng = np.random.RandomState(0)
        X = rng.randn(300, 3)
        for y in (X[:, 0] > 0).astype(int), X.argmax(axis=1):
            model = OOSClassifier(LogisticRegression(), id_col=None, cv=3).fit(X, y)
            overall = model.cv_results_["overall"]
            assert overall["neg_log_loss"] == pytest.approx(-log_loss(y, model.predict_proba(X)))
            if len(model.classes_) == 2:
                auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
                assert overall["roc_auc"] == pytest.approx(auc)
            else:
                assert "roc_auc" not in overall

    def test_defaults_do_not_warn_for_a_fold_with_one_class(self):
        X = np.random.RandomState(0).randn(180, 2)
        y = np.r_[np.zeros(120, int), np.ones(60, int)]
        cv = [(np.setdiff1d(np.arange(180), t), t) for t in np.array_split(np.arange(180), 6)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = OOSClassifier(LogisticRegression(), id_col=None, cv=cv).fit(X, y)
        assert not [w for w in caught if "roc" in str(w.message).lower()]
        assert all("roc_auc" not in fold for fold in model.cv_results_["folds"])


class TestOneNameOneMeaning:
    """``f1`` is that of the positive class, by default and on request."""

    @staticmethod
    def _data(n_classes):
        rng = np.random.RandomState(0)
        X = rng.randn(400, 3)
        y = (X[:, 0] + rng.randn(400) > 1).astype(int)
        return X, y if n_classes == 2 else (X + rng.randn(400, 3)).argmax(axis=1)

    def test_two_classes(self):
        X, y = self._data(2)
        labels = np.array(["no", "yes"])[y]
        default = OOSClassifier(LogisticRegression(), id_col=None, cv=4, random_state=0)
        named = clone(default).set_params(scoring=["f1", "precision", "recall"])
        overall = default.fit(X, labels).cv_results_["overall"]
        pred = default.predict(X)
        expected = precision_recall_fscore_support(labels, pred, average="binary", pos_label="yes")
        for name, value in zip(("precision", "recall", "f1"), expected, strict=False):
            assert overall[name] == pytest.approx(value)
            assert named.fit(X, labels).cv_results_["overall"][name] == overall[name]
        assert not [name for name in overall if name.endswith("_weighted")]
        frame = pd.DataFrame(X, columns=list("abc"))
        report = model_report(clone(default).fit(frame, labels), frame, labels)
        assert report.scores.loc["recall", "out_of_sample"] == overall["recall"]
        assert report.scores["training"].notna().all()

    def test_more_classes(self):
        X, y = self._data(3)
        model = OOSClassifier(LogisticRegression(), id_col=None, cv=4, random_state=0).fit(X, y)
        overall = model.cv_results_["overall"]
        assert {"f1", "precision", "recall", "roc_auc"}.isdisjoint(overall)
        expected = precision_recall_fscore_support(y, model.predict(X), average="weighted")
        for name, value in zip(("precision", "recall", "f1"), expected, strict=False):
            assert overall[f"{name}_weighted"] == pytest.approx(value)
        with pytest.raises(ValueError, match="'f1' needs two classes, use 'f1_weighted' or"):
            clone(model).set_params(scoring=["accuracy", "f1"]).fit(X, y)


class TestWithoutProbabilities:
    """Rank metrics need the order of the scores only."""

    DATA = TestOneNameOneMeaning._data(2)
    BASES = (("svm", LinearSVC(random_state=0)),)

    @pytest.mark.parametrize(
        "model",
        [
            OOSClassifier(LinearSVC(random_state=0), id_col=None, random_state=0),
            OOSStackingClassifier(
                list(BASES), LinearSVC(random_state=0), id_col=None, random_state=0
            ),
            OOSRepeated(LinearSVC(random_state=0), 2, id_col=None, random_state=0),
        ],
        ids=["classifier", "stacking", "repeated"],
    )
    def test_decision_function_is_enough(self, model):
        X, y = self.DATA
        model = clone(model).set_params(scoring=["roc_auc", "average_precision"]).fit(X, y)
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
            assert model.cv_results_["overall"] == pytest.approx(
                {
                    "roc_auc": roc_auc_score(y, scores),
                    "average_precision": average_precision_score(y, scores),
                }
            )
        assert model.cv_results_["overall"]["roc_auc"] > 0.7
        assert not [c for c in model.get_oos_predictions().columns if "probability" in str(c)]

    def test_default_has_the_auc(self):
        model = OOSClassifier(LinearSVC(random_state=0), id_col=None).fit(*self.DATA)
        assert "roc_auc" in model.cv_results_["overall"]
        assert "neg_log_loss" not in model.cv_results_["overall"]

    def test_impossible_metric(self):
        model = OOSClassifier(LinearSVC(), id_col=None, scoring=["accuracy", "neg_log_loss"])
        with pytest.raises(ValueError, match="'neg_log_loss' needs predict_proba"):
            model.fit(*self.DATA)
        with pytest.warns(UserWarning, match="skipped"):
            model.set_params(strict=False).fit(*self.DATA)
        assert set(model.cv_results_["overall"]) == {"accuracy"}
        X, y = TestOneNameOneMeaning._data(3)
        with pytest.raises(ValueError, match="'roc_auc' needs predict_proba"):
            OOSClassifier(LinearSVC(), id_col=None, scoring="roc_auc").fit(X, y)
