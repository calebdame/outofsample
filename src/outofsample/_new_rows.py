"""Who scores new rows: one global model, or the average of the fold models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._time import TimeFolds

MODES = ("global", "average")


def check_new_rows(est: Any) -> None:
    """Validate ``new_rows`` in ``fit``.

    Raises:
        ValueError: For an unknown value, or ``"average"`` with time folds.
    """
    if est.new_rows not in MODES:
        raise ValueError(f"new_rows must be 'global' or 'average', got {est.new_rows!r}")
    if est.new_rows == "average" and isinstance(getattr(est, "cv", None), TimeFolds):
        raise ValueError(
            "new_rows='average' does not support cv=TimeFolds(...): most fold models were "
            "trained on old data only. Use new_rows='global'."
        )


def averages(est: Any) -> bool:
    """True if a fitted model scores new rows with the average of its fold models.

    Raises:
        ValueError: If ``new_rows`` was changed to ``"global"`` after a fit
            without a general model, or to something that is not possible.
    """
    check_new_rows(est)
    if est.new_rows == "average":
        return True
    if getattr(est, "general_model_", None) is None:
        raise ValueError(
            "This model was fitted with new_rows='average' and has no general model. "
            "Fit it again with new_rows='global', or set new_rows back to 'average'."
        )
    return False


class AverageModel:
    """Mean of the fold models, with the interface of one model.

    Class probabilities are averaged, and labels follow from the mean
    probabilities. Models without probabilities vote. Regressors are averaged.

    Args:
        models: Fold models.
        classes: Class labels of all rows (a list for several outputs), or
            None for regressors.
        adjust: Applied to the probabilities of every fold model before they
            are averaged (calibration).
    """

    def __init__(
        self, models: list[Any], classes: Any = None, adjust: Callable[[Any], Any] | None = None
    ) -> None:
        self.models = models
        self.adjust = adjust
        if classes is not None:
            self.classes_ = classes

    def _mean(self, method: str, X: Any) -> Any:
        from ._prediction import align_output

        classes = getattr(self, "classes_", None)
        outputs = [align_output(getattr(m, method)(X), method, m, classes) for m in self.models]
        if self.adjust is not None:
            outputs = [self.adjust(out) for out in outputs]
        if isinstance(outputs[0], list):
            return [np.mean(output, axis=0) for output in zip(*outputs, strict=True)]
        return np.mean(outputs, axis=0)

    def predict_proba(self, X: Any) -> Any:
        """Mean of the class probabilities."""
        return self._mean("predict_proba", X)

    def decision_function(self, X: Any) -> np.ndarray:
        """Mean of the decision values."""
        return self._mean("decision_function", X)

    def predict(self, X: Any) -> np.ndarray:
        """Mean prediction, most probable label, or majority vote."""
        classes = getattr(self, "classes_", None)
        if classes is None:
            return self._mean("predict", X)
        if hasattr(self.models[0], "predict_proba"):
            probs = self.predict_proba(X)
            if isinstance(probs, list):
                return np.column_stack(
                    [c[p.argmax(axis=1)] for c, p in zip(classes, probs, strict=True)]
                )
            return classes[probs.argmax(axis=1)]
        votes = [np.asarray(m.predict(X)) for m in self.models]
        if isinstance(classes, list):
            raise ValueError("new_rows='average' needs predict_proba for several outputs")
        counts = np.stack([sum((vote == c).astype(int) for vote in votes) for c in classes])
        return classes[counts.argmax(axis=0)]

    def run(self, X: Any) -> np.ndarray:
        """Mean over stacking paths."""
        return self._mean("run", X)
