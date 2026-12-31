"""Parameters and functions of 1.1.0 that no longer exist, and what to use instead."""

from __future__ import annotations

from typing import Any

_HYBRID = (
    "The mode 'hybrid' was removed in outofsample 1.2.0. Use 'cross' (default), or an int >= 2 "
    "for sub-folds."
)

#: Constructor parameters per class
PARAMETERS = {
    "OOSCalibratedClassifier": {"hybrid_cv_cal": _HYBRID},
    "OOSConformalRegressor": {"hybrid_cv_weight": _HYBRID},
    "OOSPipeline": {
        "nested": (
            "Every step is now fitted inside each fold, so steps that use the target do not "
            "leak. Leave the argument out."
        )
    },
}

_DRIFT = (
    "was removed in outofsample 1.2.0. Packages such as evidently, nannyml and alibi-detect "
    "compare two datasets."
)

#: Functions of the package
FUNCTIONS = {"drift_report": _DRIFT, "classifier_two_sample_test": _DRIFT}


class ExplainsRemovedParameters:
    """Name the way out for constructor arguments that do not exist any more.

    ``__new__`` sees them first, so the signature of ``__init__``, which
    scikit-learn inspects, stays free of them.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        refuse_parameters(cls, kwargs)
        return super().__new__(cls)


def refuse_parameters(cls: type, parameters: dict[str, Any]) -> None:
    """Raise a ``TypeError`` if ``parameters`` has a removed parameter of ``cls``."""
    for base in cls.__mro__:
        for name, reason in PARAMETERS.get(base.__name__, {}).items():
            if name in parameters:
                raise TypeError(f"{cls.__name__} has no parameter {name!r} any more. {reason}")


def refuse_hybrid(name: str, value: Any) -> None:
    """Raise a ``ValueError`` for ``calibration_cv="hybrid"`` and ``conformal_cv="hybrid"``."""
    if isinstance(value, str) and value == "hybrid":
        raise ValueError(
            f"{name}='hybrid' was removed in outofsample 1.2.0. Use 'cross' (default), or an "
            "int >= 2 for sub-folds."
        )


def migrate_parameters(state: dict[str, Any]) -> dict[str, Any]:
    """Parameters or attributes of a model saved by 1.1.0, without the removed ones.

    Raises:
        ValueError: If the model was fitted with a hybrid mode.
    """
    for name in ("calibration_cv", "conformal_cv"):
        value = state.get(name)
        if isinstance(value, str) and value == "hybrid":
            raise ValueError(
                f"This model was saved with {name}='hybrid', which was removed in outofsample "
                f"1.2.0. Fit it again with {name}='cross', or load it with outofsample 1.1.0."
            )
    return {k: v for k, v in state.items() if k not in ("hybrid_cv_cal", "hybrid_cv_weight")}
