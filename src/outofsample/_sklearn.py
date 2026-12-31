"""Glue for scikit-learn: tags, optional methods and metadata."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.metaestimators import available_if

from ._removed import migrate_parameters


def _has_method(attribute: str, method: str) -> Any:
    """Check for ``available_if``: does the wrapped estimator have ``method``?"""

    def check(wrapper: Any) -> bool:
        # The fitted model decides once there is one: availability may depend
        # on the fit (e.g. a search over estimators of different kinds)
        fitted = {"estimator": "models_", "final_estimator": "meta_models_"}[attribute]
        inner = next(reversed(vars(wrapper).get(fitted, [None])), None)
        if inner is None:
            inner = getattr(wrapper, attribute, None)
        if inner is None and attribute == "final_estimator":
            inner = wrapper._default_final_estimator()
        return hasattr(inner, method)

    return check


def if_estimator_has(method: str) -> Any:
    """Decorator: the wrapper has this method only if its ``estimator`` has ``method``."""
    return available_if(_has_method("estimator", method))


def if_final_estimator_has(method: str) -> Any:
    """Decorator: the same for the ``final_estimator`` of a stacking wrapper."""
    return available_if(_has_method("final_estimator", method))


def merge_sample_weight(fit_params: dict[str, Any], sample_weight: Any | None) -> dict[str, Any]:
    """Fit parameters with ``sample_weight``, if one was given.

    ``sample_weight`` is a named parameter of every ``fit`` so that
    scikit-learn's metadata routing knows about it.
    """
    if sample_weight is None:
        return fit_params
    return {**fit_params, "sample_weight": np.asarray(sample_weight)}


def add_new_parameters(estimator: Any) -> None:
    """Give a model pickled by an earlier version the parameters added since then."""
    for name, parameter in inspect.signature(type(estimator).__init__).parameters.items():
        if parameter.default is not parameter.empty and name not in vars(estimator):
            setattr(estimator, name, parameter.default)


class WrapperTagsMixin(BaseEstimator):
    """Take the scikit-learn tags that depend on the wrapped estimator from it."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(migrate_parameters(state))
        add_new_parameters(self)

    def _wrapped_estimators(self) -> list[Any]:
        return [getattr(self, "estimator", None)]

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import get_tags

        tags = super().__sklearn_tags__()
        inner = [get_tags(est) for est in self._wrapped_estimators() if est is not None]
        if inner:
            tags.input_tags.allow_nan = all(t.input_tags.allow_nan for t in inner)
            tags.target_tags.required = tags.target_tags.required or any(
                t.target_tags.required for t in inner
            )
        return tags
