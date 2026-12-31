"""Naive cross-validation vs out-of-sample wrappers: three common leaks.

Every scenario uses a target that is pure noise, so an honest evaluation
must land near chance level (ROC AUC ~0.5). Anything clearly above that is
leakage.

1. Target encoding fitted on all rows before cross-validation.
2. Duplicate IDs (repeated rows per entity) split across folds by plain KFold.
3. Scoring training rows with a model fitted on all of them.

Run with ``python examples/leakage_demo.py``. Takes a few seconds.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder

from outofsample import OOSClassifier


def _noise_frame(n: int, n_categories: int, rng: np.random.Generator) -> pd.DataFrame:
    """IDs, one high-cardinality categorical and a few numeric noise features."""
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x0", "x1", "x2"])
    X.insert(0, "id", np.arange(n))
    X["category"] = rng.integers(0, n_categories, size=n)
    return X


def _target_encoder(seed: int) -> TargetEncoder:
    """Encoder with a fixed shuffle. scikit-learn 1.9 takes it as a splitter."""
    if inspect.signature(TargetEncoder).parameters["random_state"].default == "deprecated":
        return TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return TargetEncoder(random_state=seed)


def target_encoding_leak(n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Target-encode a noise categorical on all rows, then cross-validate."""
    rng = np.random.default_rng(seed)
    X = _noise_frame(n, n_categories=n // 4, rng=rng)
    y = rng.integers(0, 2, size=n)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    # Naive: encoder fitted on every row (sees every target), then CV the model.
    # fit(...).transform(...) uses plain, not cross-fitted, encodings.
    encoded = TargetEncoder().fit(X[["category"]], y).transform(X[["category"]])
    naive = cross_val_predict(LogisticRegression(), encoded, y, cv=cv, method="predict_proba")[:, 1]

    # OOS: the encoder lives inside each fold model, so it never sees held-out targets
    model = OOSClassifier(
        make_pipeline(_target_encoder(seed), LogisticRegression()),
        id_col="id",
        cv=5,
        random_state=seed,
    )
    model.fit(X[["id", "category"]], y)
    oos = model.predict_proba(X[["id", "category"]])[:, 1]
    return {"naive": roc_auc_score(y, naive), "oos": roc_auc_score(y, oos)}


def duplicate_id_leak(n_ids: int = 300, repeats: int = 4, seed: int = 0) -> dict[str, float]:
    """Several rows per entity with an entity-level label, split by plain KFold."""
    rng = np.random.default_rng(seed)
    entity_features = rng.normal(size=(n_ids, 5))
    entity_labels = rng.integers(0, 2, size=n_ids)
    ids = np.repeat(np.arange(n_ids), repeats)
    features = entity_features[ids] + rng.normal(scale=0.01, size=(len(ids), 5))
    X = pd.DataFrame(features, columns=[f"x{i}" for i in range(5)])
    X.insert(0, "id", ids)
    y = entity_labels[ids]
    forest = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)

    # Naive: KFold puts copies of the same entity on both sides of a split
    naive = cross_val_predict(
        forest,
        X.drop(columns="id"),
        y,
        cv=KFold(5, shuffle=True, random_state=seed),
        method="predict_proba",
    )[:, 1]

    # OOS: duplicate IDs are detected and kept in the same fold (GroupKFold);
    # the "Duplicate IDs detected" notice is expected here
    model = OOSClassifier(forest, id_col="id", cv=5, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate IDs detected")
        model.fit(X, y)
    oos = model.predict_proba(X)[:, 1]
    return {"naive": roc_auc_score(y, naive), "oos": roc_auc_score(y, oos)}


def in_sample_scoring_leak(n: int = 1000, seed: int = 0) -> dict[str, float]:
    """Score the training rows with a model fitted on all of them."""
    rng = np.random.default_rng(seed)
    X = _noise_frame(n, n_categories=10, rng=rng)
    y = rng.integers(0, 2, size=n)
    forest = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)

    naive = forest.fit(X.drop(columns="id"), y).predict_proba(X.drop(columns="id"))[:, 1]

    model = OOSClassifier(forest, id_col="id", cv=5, random_state=seed)
    model.fit(X, y)
    oos = model.predict_proba(X)[:, 1]
    return {"naive": roc_auc_score(y, naive), "oos": roc_auc_score(y, oos)}


SCENARIOS = {
    "target encoding before CV": target_encoding_leak,
    "duplicate IDs across folds": duplicate_id_leak,
    "in-sample scoring": in_sample_scoring_leak,
}


def run() -> pd.DataFrame:
    """Run every scenario and return a table of ROC AUCs (truth: 0.5)."""
    rows = [{"scenario": name, **fn()} for name, fn in SCENARIOS.items()]
    table = pd.DataFrame(rows).rename(columns={"naive": "naive AUC", "oos": "outofsample AUC"})
    return table.set_index("scenario")


if __name__ == "__main__":
    print("Target is pure noise: an honest ROC AUC is about 0.5.\n")
    print(run().round(3).to_string())
