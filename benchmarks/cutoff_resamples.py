"""How many bootstrap resamples? Spread of the results over seeds, and run time.

For out-of-sample scores of three public datasets, run the cutoff search with
10 different seeds per number of resamples. The spread over seeds is noise
that more resamples remove. It is reported relative to the width of the
score interval, which is the uncertainty that no number of resamples removes.

Usage: python cutoff_resamples.py
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "benchmarks")
from cutoff_study import load  # noqa: E402

from outofsample import OOSClassifier, OOSThresholdClassifier  # noqa: E402

rows = []
for dataset, n in [("adult", 2000), ("bank-marketing", 2000), ("magic", 5000)]:
    X, y = load(dataset)
    keep = np.random.default_rng(0).permutation(len(y))[:n]
    frame = pd.DataFrame(X[keep])
    frame["id"] = np.arange(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inner = OOSClassifier(
            HistGradientBoostingClassifier(max_iter=60, random_state=0), random_state=0
        )
        inner.fit(frame, y[keep])
        score = inner.predict_proba(frame)[:, 1]
    fold = np.empty(n, dtype=int)
    for k, held_out in enumerate(inner.oos_index_):
        fold[held_out] = k
    for scoring in ("f1", "balanced_accuracy"):
        for n_resamples in (100, 200, 500, 1000, 2000):
            out = []
            start = time.perf_counter()
            for seed in range(10):
                model = OOSThresholdClassifier(
                    scoring=scoring, n_resamples=n_resamples, random_state=seed
                )
                model._search(y[keep] == 1, score, fold, np.arange(n))
                out.append((model.best_threshold_, model.best_score_, *model.best_score_interval_))
            seconds = (time.perf_counter() - start) / 10
            out = np.array(out)
            width = np.mean(out[:, 3] - out[:, 2])
            rows.append(
                {
                    "dataset": dataset,
                    "n": n,
                    "scoring": scoring,
                    "n_resamples": n_resamples,
                    "sd_cutoff": out[:, 0].std(),
                    "sd_score/width": out[:, 1].std() / width,
                    "sd_low/width": out[:, 2].std() / width,
                    "sd_high/width": out[:, 3].std() / width,
                    "seconds": seconds,
                }
            )
table = pd.DataFrame(rows)
pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
print(table.to_string(index=False))
print(
    table.groupby("n_resamples")[
        ["sd_cutoff", "sd_score/width", "sd_low/width", "sd_high/width"]
    ].mean()
)
print(table.groupby(["n", "n_resamples"])["seconds"].mean().unstack())

# Run time of the search alone (random scores, 5 folds, the default number of resamples)
rng = np.random.default_rng(0)
for n in (2_000, 20_000, 100_000):
    positive = rng.random(n) < 0.2
    score = np.clip(0.3 * positive + rng.random(n) * 0.7, 0, 1)
    model = OOSThresholdClassifier(scoring="f1", random_state=0)
    start = time.perf_counter()
    model._search(positive, score, rng.integers(0, 5, n), np.arange(n))
    print(f"n={n}: {time.perf_counter() - start:.1f} s with {model.n_resamples} resamples")
