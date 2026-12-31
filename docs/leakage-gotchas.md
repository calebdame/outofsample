# Leakage gotchas

Leakage is any path by which a row's own target reaches the model that scores
it. Leaky evaluations look great offline and disappoint in production, and the
usual cross-validation recipes leak in ways that are easy to miss. This page
lists the common ones and how `outofsample` avoids each.

## A demo on pure noise

[`examples/leakage_demo.py`](../examples/leakage_demo.py) builds data whose
target is pure noise, so an honest evaluation must land at chance level
(ROC AUC about 0.5). It compares a naive recipe with the `outofsample` wrappers
for three of the leaks below:

```bash
python examples/leakage_demo.py
```

```
Target is pure noise: an honest ROC AUC is about 0.5.

                            naive AUC  outofsample AUC
scenario
target encoding before CV       0.774            0.486
duplicate IDs across folds      1.000            0.524
in-sample scoring               1.000            0.484
```

Every naive number is an illusion: there is nothing to learn.

## The gotchas

### 1. Fitting preprocessing on all rows before cross-validation

Target encoders, supervised feature selection (`SelectKBest`,
`SelectFromModel`), and target-based binning fitted on the full dataset encode
every row's target into its own features. The model then "predicts" the target
from a feature that contains it. Unsupervised steps (scalers, PCA, imputers) do
less damage, but still let held-out rows shape the training features.

**With outofsample:** put preprocessing inside the estimator you wrap (for
example an sklearn `Pipeline`): every fold model refits it on its own training
rows, so held-out targets never reach it. `OOSPipeline` refuses transformer
steps that require the target under `strict=True` (the default), because a
target-dependent step's out-of-sample features for one fold's training rows
come from transformers that saw the held-out fold's targets (second-order
leakage).

### 2. Duplicate IDs or groups split across folds

When an entity contributes several rows (customers with many transactions,
repeated measurements, augmented copies), plain `KFold` puts copies of the same
entity on both sides of a split. The model recognizes the entity rather than
learning the pattern.

**With outofsample:** duplicate values in `id_col` are detected and kept in the
same fold (`GroupKFold`), and `group_col` keeps any coarser grouping together
(`StratifiedGroupKFold` for classifiers). Under `strict=True`, a custom splitter
that splits duplicate IDs or groups across folds raises instead of silently
leaking. When `X` has the group column at predict time, new rows of a known
group go to the fold model that held the group out, not to the general model,
which was trained on the group.

### 3. Scoring training rows with a model fitted on them

Fitting on all data and then predicting the same rows gives in-sample scores.
They are useless for anything downstream that treats them as honest estimates:
thresholds, calibration, monitoring baselines, stacking, uplift or residual
analysis.

**With outofsample:** `predict` routes every training ID to the fold model that
held it out; only IDs never seen in training go to the general model. Under
`strict=True`, prediction IDs whose type cannot match the training IDs (`"1"`
vs `1`), missing IDs and float IDs too large to be exact raise, because the
lookup would miss and training rows would be scored in-sample. Without an ID
column, rows are matched by a unique DataFrame index, or by position for
arrays; positions are refused when the number of rows changed.

### 4. Stacking on in-sample predictions

A meta-model trained on base-model predictions for the base models' own
training rows learns to trust overfit scores, and its evaluation is
optimistic.

**With outofsample:** feed the meta-model the out-of-sample predictions from
`get_oos_predictions()` or `predict_oos` (or `OOSTransformer` outputs), which
were produced by models that never saw those rows.

### 5. Time-ordered data with random folds

When the target drifts or rows are autocorrelated in time, random folds let the
model peek at the future. The opposite mistake is also common: a forward-chaining
splitter such as `TimeSeriesSplit` never holds the earliest rows out, so they
have no out-of-sample prediction at all.

**With outofsample:** use `group_col` for a time bucket (e.g. month) to keep
periods intact. Custom splitters are accepted, but under `strict=True` a
splitter that never holds some rows out raises, because those rows would be
scored in-sample by the general model.

### 6. Tuning and evaluating on the same folds

Selecting hyperparameters, features, or a calibration method by their
cross-validated score and then reporting that same score overstates
performance: the selection itself was fitted to those folds.

**With outofsample:** wrap a search object (`GridSearchCV`, ...) as the
estimator so tuning happens inside each fold model, or keep a final untouched
holdout. Built-in selections are cross-validated
(`calibration_method="auto"` picks the method by cross-validated Brier score,
not in-sample).

## Checklist

- Every fitted step that sees `y` lives inside the wrapped estimator.
- Entities with several rows share an ID or a `group_col`.
- Training rows are scored with `predict` on the fitted wrapper, never with the
  general model directly.
- Meta-models, thresholds, and calibrators are fitted on out-of-sample scores.
- `strict=True` stays on unless you know why a warning is acceptable.
