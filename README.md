# outofsample

Scikit-learn-compatible wrappers that guarantee every prediction is made by a model that never saw the row during training. Designed for production tabular ML where the full dataset needs scores.

## Install

```bash
pip install outofsample
```

## Quick Start

```python
from outofsample import OOSClassifier
from sklearn.ensemble import RandomForestClassifier

model = OOSClassifier(RandomForestClassifier(), id_col="id", cv=5)
model.fit(X, y)

predictions = model.predict(X)       # every row scored by a model that never saw it
probabilities = model.predict_proba(X)
```

`X` has a column `id` here that says which rows belong to the same person, order or device. Without such a column use `id_col=None`; training rows are then recognized by their content. This runs as it is:

```python
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
model = OOSClassifier(RandomForestClassifier(), id_col=None, cv=5).fit(X, y)
model.score(X, y)                    # about 0.96, not 1.0
```

## Polars

Every `fit`, every prediction method and every helper that takes a pandas DataFrame or Series also takes a Polars DataFrame or Series (`X`, `y`, `ids`, `sample_weight`). Polars is optional; `pip install outofsample[polars]` adds it, and pyarrow is not needed.

```python
import polars as pl
from outofsample import OOSClassifier

X = pl.read_parquet("train.parquet")
model = OOSClassifier(estimator, id_col="customer_id").fit(X.drop("churned"), X["churned"])
model.predict_proba(X.drop("churned"))   # numpy array, as for pandas
```

A Polars frame is converted to pandas once, where it enters; the estimators you wrap get pandas frames with the same column names, and the results equal those for pandas input to the last digit. One million rows with 20 float columns take about 0.25 s and one more copy of the data.

| Polars | Becomes |
|---|---|
| Integers, floats, booleans | The same numbers; integers with nulls become floats with NaN, as in pandas |
| `Date`, `Datetime` (with unit and time zone), `Duration` | `datetime64` / `timedelta64`; a date is midnight. Dates and datetimes match pandas ones as IDs and in `TimeFolds` |
| `String` | `object` with `None` for nulls |
| `Categorical`, `Enum` | pandas categorical with the same categories |
| `List`, `Struct`, `Array`, `Object` | Refused with the column name |
| `LazyFrame` | Refused: call `.collect()` first |

What comes back: predictions are numpy arrays, as for pandas. Functions that get a frame and return a table return Polars for Polars input: `suspicious_rows` (the row position is the column `row`, since Polars has no index), `coverage_curve`, `conditional_coverage` and `leak_check(...).to_frame()`. Tables read from a fitted model without passing data (`get_oos_predictions()`, `OOSSearch.summary()`) are pandas; `pl.from_pandas` converts them. Polars rows have no index, so name an ID column, pass `ids`, or let the rows be recognised by their content (`id_col=None`).

## How It Works

Trains K fold models. Each row is predicted by the fold model that held it out. A general model trained on all data handles unseen IDs. With `group_col`, a new row of a known group is also scored by the fold model that held the group out, because every other model has seen the group.

```
Training data    Fold 0 model    Fold 1 model    General model
  ID=1  ───────> held out ──────> trained on ───> trained on
  ID=2  ───────> trained on ────> held out ──────> trained on
  ID=3  ───────> trained on ────> trained on ───> trained on  (new)
```

Works with any sklearn-compatible estimator: RandomForest, XGBoost, LightGBM, CatBoost, pipelines, etc.

## OOSPipeline

Chain transformers and an estimator. All steps are fitted inside each fold:

```python
from outofsample import OOSPipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

pipe = OOSPipeline(
    steps=[("encoder", TargetEncoder()), ("scaler", StandardScaler()), ("clf", RandomForestClassifier())],
    id_col="id", cv=5,
)
pipe.fit(X, y)
pipe.predict(X)
```

Each fold has its own chain, fitted on the other folds, that transforms and scores the rows of the fold. A general chain fitted on all rows scores new rows. The features therefore always match the model that uses them, also for PCA, clustering or one-hot encoding, whose output columns depend on the training rows. No step has seen the rows it scores, so steps that use the target (`TargetEncoder`, `SelectKBest`) do not leak, also inside a `ColumnTransformer` or an sklearn `Pipeline`. The ID and group columns are never passed to the steps.

With an estimator as the last step this gives the same results as `OOSClassifier(sklearn.pipeline.Pipeline(steps))`. `OOSPipeline` also works with every other wrapper as the last step (calibrated, conformal, CQR, prediction sets, best cutoff, PU, stacking), and with `clone`, `GridSearchCV` and `set_params(clf__max_depth=5)`:

```python
from outofsample import OOSCalibratedClassifier, OOSConformalRegressor

# Calibrated probabilities
OOSPipeline(
    steps=[("scaler", StandardScaler()),
           ("clf", OOSCalibratedClassifier(RandomForestClassifier(), calibration_method="auto"))],
    id_col="id", cv=5,
)

# Prediction intervals
OOSPipeline(
    steps=[("scaler", StandardScaler()),
           ("reg", OOSConformalRegressor(GradientBoostingRegressor(), alpha=0.1, normalize=True))],
    id_col="id", cv=5,
)
```

## Folds in Time Order

Random folds let a model learn from the future of the rows it scores. If the data changes over time, the out-of-sample scores are then too good. `TimeFolds` scores every row with a model trained on earlier rows only:

```python
from outofsample import OOSRegressor, TimeFolds

model = OOSRegressor(
    GradientBoostingRegressor(), id_col="id",
    cv=TimeFolds("date", n_splits=5, gap="7D"),  # window="365D" for a rolling window
)
model.fit(X, y)
model.predict(X)           # NaN for the first block, which has no earlier data
model.cv_results_          # metrics of the rows that have a score
model.predict(X_new)       # rows after the training period: general model
```

- The time column is split into `n_splits + 1` blocks of about the same size. Rows with equal times stay together. The column is not a feature.
- Rows without a score are counted as `n_unscored` in `routing_report` and `last_routing_`, and `predict` warns about them. They never get an in-sample score.
- `gap` leaves out the rows just before a block, for targets that are known only some time later.
- New rows from the training period are scored by the model of their block, so `X` needs the time column. Without it, `predict` raises under `strict=True`.
- With `group_col` or repeated IDs, the model for a block is trained without the past of the groups in that block. If every group appears in every block, no rows are left and `fit` says so. Then decide which question you ask: leave `group_col` out to score known customers at a later time.

`TimeFolds` works in every wrapper except `OOSPUClassifier`, and in `OOSPipeline`. Calibrators, conformal margins and meta-models use earlier folds only, so for those wrappers the first two blocks have no score. Conformal coverage is not guaranteed when the data drifts, because it relies on past errors being like future ones. Not available with `TimeFolds`: integer `calibration_cv` and `conformal_cv`, `interval_method="cv_plus"`, `normalize=True`, `mondrian="difficulty"` and `refresh`.

## Hyperparameter Search

The cross-validated score of the best parameters is too good, because they were chosen on the same folds. `OOSSearch` runs the search inside every fold, on that fold's training rows only:

```python
from outofsample import OOSSearch

search = OOSSearch(
    RandomForestClassifier(),
    {"max_depth": [3, 6, None], "min_samples_leaf": [1, 10]},  # grid; n_iter=20 for random search
    scoring="roc_auc", id_col="id", cv=5, inner_cv=5,
)
search.fit(X, y)
search.predict_proba(X)      # every row scored by a model that was tuned and fitted without it
search.honest_score_         # what to expect on new data (of the tuned models, see below)
search.optimistic_score_     # the usual best cross-validated score, for comparison
search.summary()             # chosen parameters and scores per fold
```

New rows use a general model tuned on all rows. Repeated IDs and groups stay together in the inner folds, and with `TimeFolds` the inner folds are in time order too. The estimator can also be an `OOSCalibratedClassifier`, `OOSConformalRegressor`, `OOSConformalClassifier`, `OOSThresholdClassifier` or `OOSPipeline` (names like `clf__max_depth`), and `OOSSearch` can be the last step of an `OOSPipeline`; the other steps are then refitted in the inner folds.

The honest score is that of the whole procedure "search, then fit". Around a calibrated, conformal or cutoff wrapper it is the score of the tuned models inside, before calibration or at the usual cutoff; score `predict_proba` or `predict` on the training rows for the final output. If the folds choose very different parameters, the search is mostly fitting noise. The search costs `(cv + 1) * candidates * inner_cv` fits; `n_jobs` runs the folds in parallel.

## Repeated Folds

The out-of-sample score of a row depends on how the rows were split. `OOSRepeated` fits a wrapper on several different splits and averages the scores. Every one of them comes from models that were trained without the row:

```python
from outofsample import OOSRepeated

model = OOSRepeated(OOSCalibratedClassifier(RandomForestClassifier()), n_repeats=5, id_col="id", cv=5)
model.fit(X, y)
model.predict_proba(X)       # mean of 5 out-of-sample probabilities per row
model.spread(X)              # their standard deviation
model.cv_results_            # metrics of the average, of every repeat and of all folds
```

It works around every wrapper except `OOSTransformer`, and around `OOSPipeline`, `OOSSearch` and plain estimators. Intervals are combined through the median of their ends, prediction sets through a majority vote. In theory a majority of `1 - alpha` sets covers with at least `1 - 2 * alpha`; repeats on the same data agree so much that the coverage stays about `1 - alpha`.

The cost is `n_repeats` times one wrapper, in fit, predict, memory and file size. New rows are scored by the general model of the first repeat, so it is fitted once only. The default everywhere else stays one split.

## Probability Calibration

Cross-calibrated probability estimates. Both the base model and calibrator are fully out-of-sample:

```python
from outofsample import OOSCalibratedClassifier

model = OOSCalibratedClassifier(
    RandomForestClassifier(),
    id_col="id", cv=5,
    calibration_method="auto",  # picks best from platt/beta/isotonic/temperature
)
model.fit(X, y)
calibrated_probs = model.predict_proba(X)
```

| Method | Description |
|---|---|
| `"auto"` | The best of Platt, beta, isotonic and temperature by cross-validated Brier score. Chosen once and used in every fold (`best_calibration_method_`) |
| `"beta"` (default) | Beta calibration (3 parameters, no penalty, also corrects asymmetric errors) |
| `"platt"` | Platt scaling on the log-odds (2 parameters, no penalty) |
| `"isotonic"` | Non-parametric, monotonic |
| `"temperature"` | Divides the log-odds by one number. Cannot correct a score that is too high or too low on average |
| `"venn-abers"` | Binary only. Also gives probability intervals with `predict_proba_interval` |

Calibration strategies: `calibration_cv="cross"` (default) or `int` for CV sub-folds. `sample_weight` is used for the model and the calibrators.

**Which method.** The default comes from a comparison on 22 public binary datasets with a random forest, gradient boosting and logistic regression, 6 seeds, 500 to 8,000 training rows, and versions of 8 of them with 1% positives (1,311 fits, scores on new rows). Difference to the uncalibrated model, negative is better, with a 95% interval over the datasets:

| Method | Log loss | 500 rows | 1% positives | Brier score | Calibration error (ECE) | Clearly worse than no calibration |
|---|---|---|---|---|---|---|
| `"beta"` | **-0.028** [-0.035, -0.022] | **-0.035** | -0.017 | **-0.0033** | -0.017 | 1 of 219 cases |
| `"venn-abers"` | -0.028 [-0.034, -0.022] | -0.034 | **-0.017** | -0.0029 | -0.016 | 4 |
| `"platt"` | -0.027 [-0.034, -0.021] | -0.034 | -0.017 | -0.0030 | -0.015 | 1 |
| `"auto"` | -0.027 [-0.033, -0.021] | -0.032 | -0.017 | -0.0033 | -0.018 | 8 |
| `"temperature"` | -0.021 [-0.026, -0.017] | -0.028 | -0.008 | -0.0018 | -0.010 | 16 |
| `"isotonic"` | -0.012 [-0.021, -0.004] | -0.008 | -0.015 | -0.0028 | **-0.019** | 54 |

"Clearly worse" means a log loss more than 0.005 higher, for one dataset, size and model, averaged over the seeds. Beta calibration is the best or tied with the best at every size. Its one bad case is a logistic regression with 500 rows (0.0055 higher). Isotonic regression needs more rows: up to 1,000 rows its log loss was clearly worse in 30% to 50% of the cases, from 5,000 rows on in none.

**Few positives.** Each fold has its own calibrator, because a calibrator must not see the rows it scores. These calibrators differ by chance, so calibration lowers the ranking of the training rows a little. What counts is the number of rows of the rarest class per calibrator:

| Rarest class, rows per calibrator | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Loss of ROC AUC, Platt | 0.021 | 0.010 | 0.005 | 0.003 | 0.001 | 0.001 |
| Loss of ROC AUC, beta | 0.029 | 0.013 | 0.006 | 0.003 | 0.002 | 0.001 |
| Loss of ROC AUC, isotonic | 0.072 | 0.050 | 0.034 | 0.023 | 0.015 | 0.010 |

(Simulated scores with an AUC of 0.75, 5 folds, 2% positives; the loss is about the same at 10% and 30%.) `fit` warns below 25 rows, and below 100 for isotonic and Venn-ABERS. To rank such training rows, use the uncalibrated scores: `model.oos_classifier_.predict_proba(X)`. New rows share one calibrator, so their ranking does not change.

## Conformal Prediction Intervals

Prediction intervals from out-of-sample errors, without an assumption about the distribution of the errors. The coverage is close to `1 - alpha`, but not guaranteed: see [How far the coverage holds](#how-far-the-coverage-holds).

```python
from outofsample import OOSConformalRegressor

model = OOSConformalRegressor(
    GradientBoostingRegressor(),
    id_col="id", cv=5,
    alpha=0.1,          # 90% intervals
    normalize=True,     # adaptive widths (wider in uncertain regions)
)
model.fit(X, y)

intervals = model.predict_interval(X)  # (n, 2): [lower, upper]
model.coverage(X, y)                   # out-of-sample for training rows, ~90%
model.interval_width(X)                # per-sample widths

model.predict_interval(X, alpha=0.05)  # any alpha at predict time — no refit

model.coverage_curve(X, y)                    # coverage/width across alphas
model.conditional_coverage(X, y, by="feat1")  # per-bin coverage diagnostics
```

| Parameter | Description |
|---|---|
| `alpha` | Miscoverage rate (0.1 = 90% intervals) |
| `normalize` | Adaptive widths via OOS residual prediction |
| `symmetric` | `False` for independent upper/lower scaling |
| `conformal_cv` | `"cross"` (default) or int for sub-fold quantiles. An int needs many IDs or groups per fold: with 12 groups per fold the training rows were covered 0.88 instead of 0.90 |
| `mondrian` | `"difficulty"` or a feature column: one margin per bin, so that the coverage is close to `1 - alpha` within each bin |
| `interval_method` | `"quantile"` (default) or `"cv_plus"` (Barber et al. CV+ for new rows; jackknife+ via `cv="loo"`). Training rows always get intervals from the model that held them out |

### How far the coverage holds

The interval of a new row is centered on the general model, and its width comes from the errors of the fold models. That is fair when a model trained on all rows errs about as much as one trained on `(K-1)/K` of them, which is the normal case. It fails when the number of rows is close to the number of features of a model without regularization: a linear regression with 100 rows and 100 features covers 66% of new rows at a target of 90%. More rows, regularization or `new_rows="average"` solve it (96% in this example).

- `interval_method="cv_plus"` covers at least `1 - 2 * alpha` of new rows for any model and any number of rows (up to a small term that shrinks with the number of rows; Barber et al., 2021), and about `1 - alpha` in practice. It is slower, because each fold model predicts each new row.
- Every method needs new rows that come from the same population as the training rows. No method covers drift.
- Check it on your data: `coverage(X_new, y_new)` with rows that were not used in `fit`.

The same holds for quantile regression and prediction sets below, which use the general model for new rows too.

## Conformalized Quantile Regression

Adaptive intervals from quantile models, made reliable with a conformal margin (Romano et al., 2019). Lower (`alpha/2`) and upper (`1 - alpha/2`) quantile models are fitted out-of-sample on shared folds and their band is widened or shrunk by the conformal quantile of the OOS scores `max(q_lo - y, y - q_hi)`:

```python
from outofsample import OOSConformalQuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

model = OOSConformalQuantileRegressor(
    HistGradientBoostingRegressor(),  # quantile loss configured automatically
    id_col="id", cv=5, alpha=0.1,
)
model.fit(X, y)
model.predict_interval(X)        # (n, 2), widths follow the local noise level
model.coverage(X, y)
```

The quantile level is set automatically for `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `QuantileRegressor`, LightGBM, XGBoost and CatBoost regressors (also as the last step of an sklearn `Pipeline`); otherwise pass `quantile_param` or explicit `lower_estimator` / `upper_estimator`. `symmetric=False` conformalizes the two tails separately. `predict_interval(X, alpha=...)` accepts any alpha (the margin is recomputed from the stored scores, so the coverage stays close to the target), but the quantile models stay at the fitted levels, so refit for the tightest intervals at a very different alpha. `predict` returns the interval midpoint.

## Conformal Prediction Sets (Classification)

Sets of labels that contain the true class with a probability of about `1 - alpha`, built from out-of-sample probabilities:

```python
from outofsample import OOSConformalClassifier

model = OOSConformalClassifier(
    RandomForestClassifier(), id_col="id", cv=5,
    alpha=0.1, method="aps",      # "lac", "aps" or "raps"
)
model.fit(X, y)
model.predict_set(X)                      # (n, n_classes) booleans, columns = classes_
model.predict_set(X, return_labels=True)  # list of label arrays
model.set_size(X)
model.coverage(X, y, alpha=0.05)          # any alpha at predict time, no refit
```

| Parameter | Description |
|---|---|
| `method` | `"aps"` (adaptive prediction sets: the smallest group of top labels whose mass reaches the threshold), `"raps"` (APS + rank penalty `lam * max(0, rank - k_reg)`, trims large sets), `"lac"` (`1 - p_y`, smallest average sets) |
| `randomized` | Randomized APS/RAPS scores for exact rather than conservative coverage. The draw of a row depends on `random_state` and its ID, so scoring rows alone or in a batch gives the same sets |
| `mondrian` | `"class"` for class-conditional coverage: the coverage of every class is close to `1 - alpha` |
| `allow_empty` | `False` (default) replaces an empty set with the most probable label |

Both wrappers follow the package's routing: training IDs use the fold models that held them out and a conformal quantile from the other folds' scores; unseen IDs use the general models and the quantile of all scores. Both work as the final step of `OOSPipeline` and with `save_model` / `load_model`.

## New rows: one model or the average

By default a general model, trained on all rows, scores new rows. `new_rows="average"` uses the mean of the fold models instead and trains no general model:

```python
model = OOSClassifier(estimator, id_col="id", cv=5, new_rows="average")
model.fit(X, y)
model.predict_proba(X_new)               # mean of the five fold models

model.set_params(new_rows="average")     # also possible after a fit with "global"
```

Which one is better depends on the estimator. This is the average compared with the general model on new rows, for 8 classification and 5 regression datasets from OpenML and scikit-learn, 5 folds and 3 seeds:

| Estimator | ROC AUC | Log loss | R² | Better AUC / R² on |
|---|---|---|---|---|
| Gradient boosting | +0.003 | -0.013 | +0.006 | 6 of 8 / 5 of 5 datasets |
| Random forest | +0.002 | -0.007 | 0.000 | 5 of 8 / 2 of 5 |
| Linear model | +0.001 | -0.001 | -0.012 | 8 of 8 / 2 of 5 |
| Neural network | -0.001 | +0.001 | -0.013 | 2 of 8 / 0 of 5 |
| Single tree | +0.055 | -0.70 | +0.136 | 8 of 8 / 5 of 5 |

(A higher AUC and R² and a lower log loss are better.) The average helps models that vary with their training rows. It hurts a little where 20% more rows matter more. After calibration, the average is slightly less calibrated (expected calibration error up to 0.006 higher for boosting and forests, 0.03 for a tree). `fit` takes 7 to 17% less time, and scoring new rows takes 3 to 5 times as long.

- Calibrated wrappers calibrate the score of each fold model before they average.
- Conformal intervals keep their width and are centered on the average. The coverage changed by at most 0.01 in this comparison, and rose by 0.04 for single trees. With `interval_method="cv_plus"`, `new_rows="average"` saves the general model, and the bound of `cv_plus` holds.
- `OOSPipeline` and `OOSSearch` take `new_rows` too; without it they keep the setting of the wrapper inside.
- `coef_` and `feature_importances_` need a general model. So do `OOSTransformer`, and the fit of `OOSSearch`, because the final parameters come from a search over all rows. `TimeFolds` refuses the average: its older fold models know only old data.

## Stacking

Leak-free stacking: base estimators produce out-of-sample predictions on shared folds (respecting `id_col` duplicates and `group_col`), and a meta-model is trained on them:

```python
from outofsample import OOSStackingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

stack = OOSStackingClassifier(
    estimators=[("rf", RandomForestClassifier()), ("lr", LogisticRegression())],
    final_estimator=LogisticRegression(),   # default; RidgeCV for OOSStackingRegressor
    id_col="id", cv=5,
)
stack.fit(X, y)
stack.predict_proba(X)          # training rows: out-of-sample stacked predictions
stack.get_oos_predictions()     # the same as a DataFrame: id, fold, prediction, probabilities
stack.transform(X)              # the meta-features each row is scored with
```

Each training row in fold k is scored by the base models fitted without fold k and the fold-k meta-model. Plain stacking would train that meta-model on base predictions from models that saw fold k's targets (second-order leakage), so the fold-k meta-model is instead trained on *nested* cross-fitted base predictions: for every other fold j, the base estimators are refitted on the folds outside {k, j}. This costs `K * (K - 1) / 2` extra fits per base estimator (the model without folds {k, j} serves both meta-models) and needs `cv >= 3`; `nested=False` skips it but raises under `strict=True` because it leaks. Rows with unseen IDs go through the base general models and a general meta-model trained on the out-of-sample meta-features.

| Parameter | Description |
|---|---|
| `estimators` | List of `(name, estimator)` base models |
| `final_estimator` | Meta-model (`LogisticRegression()` / `RidgeCV()` by default) |
| `stack_method` | `"auto"` (`predict_proba` > `decision_function` > `predict`), or a method name; binary probabilities give one column per estimator |
| `passthrough` | Also feed the original features to the meta-model |
| `nested` | Nested cross-fitting of the meta-model's training features (default `True`, leak-free) |

## Positive-Unlabeled (PU) Learning

For data where only some positives are labeled and everything else is unlabeled (`s`: 1 = labeled positive, 0 = unlabeled):

```python
from outofsample import OOSPUClassifier

model = OOSPUClassifier(
    RandomForestClassifier(), id_col="id", cv=5,
    method="elkan-noto",      # or "weighted", "bagging"
)
model.fit(X, s)

model.predict_proba(X)        # corrected P(y=1|x)
model.c_, model.c_ci_         # labeling propensity P(s=1|y=1) + interval
model.prior_, model.prior_ci_ # class prior P(y=1) + interval: an upper bound, see below
model.predict_uncertainty(X)  # per-sample [lower, upper] bands
```

| Parameter | Description |
|---|---|
| `method` | `"elkan-noto"` (OOS + calibrated scores → propensity correction), `"weighted"` (two-stage retrain on weighted duplicates — best ranking), or `"bagging"` (Mordelet–Vert ensemble with out-of-bag percentile uncertainty) |
| `c_estimator` | `"top"` (default: labeled share of the purest top region of the out-of-sample ranking), the Elkan–Noto estimators `"e1"` (mean), `"e3"` (max), `"quantile"`, or `"auto"` (one of these three by masked-holdout selection) |
| `prior` | Known class prior; overrides estimation via the SCAR identity. Pass it whenever you know it |
| `calibration_method` | Calibration of `P(s=1|x)` before the correction (`"isotonic"` by default) |
| `mask_frac` | Fraction of labeled positives hidden for internal validation |
| `refine_rounds` | Iterative pseudo-labeling: flip the most confident unlabeled rows to positive, CI-gated, with masked-holdout stopping |

Prediction sets and probability intervals:

```python
model.predict_set(X, alpha=0.1)      # {0}/{1}/{0,1} sets; P(1 in set | y=1) >= 1-alpha under SCAR
                                     # ({0} side is best-effort — no labeled negatives)
# with calibration_method="venn-abers":
model.predict_proba_interval(X)      # calibrated [p0, p1] bands, c-CI adjusted
```

All intervals are asymmetric. Internal validation metrics land in `pu_validation_`; refinement history in `refine_history_` and `flipped_ids_`.

### How far to trust `prior_` and `c_`

With labels selected completely at random among the positives (SCAR), a share `c` of the positives is labeled and the class prior is `P(s=1) / c`. Among rows that are all positive the labeled share is `c`; among any other rows it is smaller. `c_estimator="top"` therefore takes the largest labeled share among the `k` best-scored rows (over all `k` from 30, one standard error taken off), using only the ranking of the out-of-sample scores of the base model. `pu_validation_["c_region"]` reports the rows it rests on.

- **The estimate is right when some region of the feature space holds only positives**, so that the best-scored rows are all positive.
- **Otherwise `prior_` is an upper bound.** When even the best-scored rows are a mix, `c_` is too small and `prior_` too large by the factor 1 / (share of positives among them). PU data cannot tell the two cases apart, so no estimator can do better; pass `prior=` if you know it. A `UserWarning` says so when the interval is wider than 0.3 or reaches 1 (few labeled positives, weak ranking).
- **Labels not selected at random** break both. If the labeled positives are easier to recognize than the others, `c_` is too large and `prior_` too small.
- **`prior_ci_`**: the upper end holds under SCAR alone, the lower end only with a pure positive region.

Measured on 19 public datasets (3852 problems: prior 0.05 to 0.6, 5% to 50% of the positives labeled, 1000 to 20000 rows, random forest and LightGBM, 3 seeds), by how pure the best-scored 1% of the rows really were:

| Positives among the best-scored 1% | Problems | Error of `prior_`, `"top"` | Error, `"e1"` (default of 1.1.0) | True prior inside `prior_ci_` (90%) | True prior below its upper end |
|---|---|---|---|---|---|
| 99% or more | 878 | 0.04 | 0.10 | 95% | 98% |
| 95% to 99% | 653 | 0.05 | 0.16 | 90% | 97% |
| 80% to 95% | 948 | 0.08 | 0.24 | 84% | 99% |
| below 80% | 1373 | 0.22 | 0.46 | 56% | 100% |

Errors are mean absolute errors of the prior; `"e1"` with isotonic calibration. Without the warning the error of `"top"` was 0.05, with it 0.20. With fewer than 30 labeled positives it was 0.26, from 300 on 0.07 or less. On synthetic data with labels that favor the easy positives, `prior_` was 0.10 too small and the true prior was above the interval in 64% of the runs.

The Elkan–Noto mean (`"e1"`) is `c` times the average of `P(y=1|x)` over the positives, which is below `c` as soon as the classes overlap; its bootstrap interval covers only the sampling noise of the scores (it held the true prior in 4% of the problems).

## Group-Aware Splitting

For panel/longitudinal data where rows share a group identity (e.g., multiple observations per customer), use `group_col` to keep all rows from the same group in the same fold:

```python
model = OOSClassifier(
    estimator, id_col="row_id", cv=5,
    group_col="customer_id",  # all rows per customer in same fold
)
```

Uses `StratifiedGroupKFold` when `stratified=True` (default for classifiers).

## Refreshing With New Data

`refresh` adds new rows and IDs to a fitted `OOSClassifier`, `OOSRegressor` or `OOSTransformer` without retraining every fold model. Pass the **full updated training set** (old rows plus new ones) — the package does not cache training data:

```python
model = OOSClassifier(RandomForestClassifier(), id_col="id", cv=5).fit(X, y)

model.refresh(X_all, y_all)                     # strategy="append" (default)
model.refresh(X_all, y_all, strategy="assign")
model.refresh_info_  # new IDs, new fold, which fold models / general model were refit
```

| | `"append"` (default) | `"assign"` |
|---|---|---|
| New IDs go to | one new fold | existing folds, by a stable hash of the ID (or group) |
| Training cost | general model only (1 fit) | every fold model whose training rows changed + general model |
| New fold's model | previous general model (never saw the new rows) | — |
| Existing fold models | unchanged, do not learn from the new rows | retrained on the current data when stale |
| Fold layout | one extra fold per refresh that adds IDs | unchanged |

Guarantees, for both strategies:

- No row is ever routed to a model that trained on its ID — or its group with `group_col`. IDs and groups seen before keep their fold; all rows of a new ID or group share a fold.
- Fold assignment of new IDs is deterministic: the same ID lands in the same fold in every process, independent of `random_state` and of Python hash randomization.
- Models whose training rows are unchanged are skipped, detected with row fingerprints (features, ID, group, target and per-sample fit params such as `sample_weight`) stored at `fit` and kept by `save_model`. A refresh with unchanged data is a no-op.
- The general model is retrained on all rows whenever anything changed, so unseen IDs use the newest model.

Limitations:

- `"assign"` with new IDs in every fold retrains every fold model; it saves work when changes are confined to a few folds (e.g. corrected labels). `"append"` keeps refreshes cheap, but older fold models grow stale and folds become uneven — call `fit` periodically to rebalance.
- A known ID or group must not change fold: moving an ID into a group held by another fold raises. Rows of old IDs missing from `X` are simply dropped from the training sets of the models that are retrained.
- Fingerprints are dtype-sensitive (e.g. `int` vs `float` after a CSV round-trip); such a change only causes extra refits, never leakage.
- `cv_results_` and `get_oos_predictions()` are recomputed on the refreshed data by scoring every row with its routed fold model.
- Models loaded from files written by earlier versions, or fitted with a custom splitter that does not hold every row out exactly once (`strict=False`), cannot be refreshed. Composite wrappers (`OOSCalibratedClassifier`, `OOSConformalRegressor`, `OOSConformalQuantileRegressor`, `OOSConformalClassifier`, `OOSPUClassifier`, `OOSStackingClassifier`, `OOSStackingRegressor`, `OOSPipeline`) raise `NotImplementedError`: their calibrators and conformal scores depend on every fold, so refit them with `fit`.

## Additional Features

**One-shot predictions:**
```python
from outofsample import predict_oos
result = predict_oos(estimator, X, y, id_col="id", cv=5, scoring=["accuracy"])
```

**OOS transformers:**
```python
from outofsample import OOSTransformer
oos_scaler = OOSTransformer(StandardScaler(), id_col="id", cv=5)
X_oos = oos_scaler.fit_transform(X, y)
```

Use it for transformers whose columns mean the same in every fold, such as scalers and target encoders. For PCA, clustering and one-hot encoding use `OOSPipeline`: their columns depend on the training rows, so a model on the joined output of several folds is wrong.

**SHAP integration:**
```python
from outofsample import SHAPWrapper
sw = SHAPWrapper(fitted_model)
shap_values = sw.shap_values(X_features, ids)  # fold-aware explanations
```

**Persistence** (all wrappers, including calibrated/conformal/PU/pipeline composites and stacking):
```python
from outofsample import save_model, load_model
save_model(model, "models/", name="RF", version="v1")
loaded = load_model("models/", name="RF", version="v1")
```

Two serializers are available. The default, `format="joblib"`, pickles the fitted estimators and wrapper state; `format="skops"` (`pip install "outofsample[skops]"`) stores the same objects with [skops](https://skops.readthedocs.io) and never unpickles anything:

```python
from outofsample import get_untrusted_types

save_model(model, "models/", name="RF", version="v1", format="skops")

# A file from somebody else: demand skops, look at the types, then load
get_untrusted_types("models/", name="RF", version="v1")   # raises for a joblib file
# ['sklearn.tree._tree.Tree']
loaded = load_model(
    "models/", name="RF", version="v1", format="skops", trusted=["sklearn.tree._tree.Tree"]
)
```

The file itself says which serializer it needs. Without `format=` and `trusted=`, `load_model` also opens joblib files, which can run any code. With `format="skops"` or `trusted=` it refuses them.

| | `format="joblib"` (default) | `format="skops"` |
|---|---|---|
| Loading untrusted files | Unsafe: unpickling can execute arbitrary code | No pickle; object types outside the skops defaults must be named in `trusted`, otherwise `load_model` raises `UntrustedTypesError` before deserializing anything |
| Supported models | Anything picklable | Anything skops can store; some types need trust: sklearn trees (`sklearn.tree._tree.Tree`, `...TreePredictor`), XGBoost, LightGBM and CatBoost models, custom CV splitters |
| Dependencies | none | `skops` |
| Older artifacts | All earlier artifacts load unchanged | n/a |

The serializer is recorded in the artifact metadata and detected by `load_model`. ID maps and bag data are stored as npz/JSON in both formats. In a skops artifact `.joblib` files are never opened, and a component saved with a different serializer is refused. numpy, scipy and scikit-learn types trusted by skops, this package's own types and `datetime` values are accepted without listing them. Trusting a type means trusting that restoring its attributes is harmless; only load joblib artifacts from sources you trust.

## Diagnostics

**Routing: how many rows get out-of-sample scores?** Rows whose ID was seen during training are scored by the fold model that held them out; new rows of a known group go to the fold model that held the group out; all other rows go to the general model. `routing_report` tells you the split without predicting, and every prediction call records the same statistics in `last_routing_`:

```python
from outofsample import routing_report

routing_report(model, X_score)
# {'n_rows': 80, 'n_seen': 50, 'n_general': 30, 'share_general': 0.375,
#  'fold_counts': {0: 13, 1: 9, 2: 16, 3: 12}}

model.predict(X_score)
model.last_routing_          # same dict, for the most recent predict/predict_proba/transform call
```

Works for every wrapper (calibrated, conformal, CQR, conformal sets, PU, stacking, `OOSPipeline`) and for models restored with `load_model`. A high `share_general` on data you expected to overlap the training set usually points to re-keyed or re-typed IDs.

## Suspicious Rows

`suspicious_rows` ranks rows by how strongly their label disagrees with the model that never saw them: likely label errors in classification, outlying targets in regression. It takes any fitted wrapper and uses out-of-sample predictions only. A model that trained on a row has learnt its label, so in-sample scores find nothing.

```python
from outofsample import OOSClassifier, suspicious_rows

model = OOSClassifier(RandomForestClassifier(), id_col="id", cv=5).fit(X, y)
table = suspicious_rows(model, X, y)     # one line per row, most suspicious first
table[table["flagged"]]                  # likely label errors
```

| Column | Meaning |
|---|---|
| `id`, `given_label` | The row and its label (or target value) in `y` |
| `suggested_label` | Classification: the class the model is confident about. Regression: the out-of-sample prediction |
| `score` | Larger is more suspicious. Classification: one minus the out-of-sample probability of the given label. Regression: absolute out-of-sample residual divided by the local difficulty (`scale=False`: the plain residual) |
| `p_value` | Share of rows (classification: with the same given label) that are at least as suspicious |
| `flagged` | Classification only: likely label error by confident learning (Northcutt et al., 2021) |

Read the table as a list of rows to check, not as a list of errors. A row is suspicious when the label is wrong, and also when the model cannot predict the row. On six public datasets with 5% of the labels replaced at random, the flags held 77% of the replaced labels, and 45% of the flagged rows were replaced labels (16% to 78%, depending on the dataset). Errors that follow the features (two classes confused on the same kind of row) are mostly missed. [docs/suspicious-rows.md](docs/suspicious-rows.md) has the method, the measurements behind the defaults and the cases where it does not work.
## Leak Check

`leak_check` looks for target leakage in one call. It takes an estimator (or a wrapper, fitted or not) and the data, and reports what looks like leakage, how sure it is, and what to do.

```python
from outofsample import leak_check

report = leak_check(model, X, y, group_col="patient", time_col="visit_date")
print(report)
```

```
Leak check, 600 rows: 1 high
  evaluated roc_auc 0.997  (random folds)
  honest    roc_auc 0.533  (kept together: groups)
HIGH   groups: Suspicious: 600 rows share their 'patient' with a row in different folds, and roc_auc is about 0.419 higher than with them kept together (p < 0.001).
       Do: Keep groups together: pass group_col='patient' to the wrapper.
Passed: target_encoding, target_proxy, id_columns, ids, duplicates, near_duplicates, time
Not run: routing, pipeline, score_gap
```

For a scikit-learn estimator the evaluation under test is plain cross-validation on random rows; for a wrapper it is the wrapper's own folds (`X`, `y` are then its training data).

| Check | Finds |
|---|---|
| `ids`, `groups` | Rows that share an ID or a group in different folds, and a score that is higher because of it. Without `group_col`: a group key (such as a patient number) left among the features |
| `duplicates`, `near_duplicates` | Exact and near copies of a row in different folds |
| `time` | Random folds that score higher than folds of whole time blocks (`time_col`) |
| `target_proxy` | The target left in `X`, or one column that alone predicts it almost perfectly while the others cannot |
| `id_columns` | ID-like columns that carry signal about the target |
| `target_encoding` | A column that equals a per-category statistic of the target computed on all rows |
| `routing` | Rows of a fitted wrapper that no fold model holds out (IDs that do not route) |
| `pipeline` | Steps that use the target and were fitted outside the folds (pipelines saved by 1.1.0) |
| `score_gap` | A `claimed_score` from your own evaluation that is above the honest score |

Every finding has a severity, the evidence and an advice (`report.findings`, `report.to_frame()`, `report.to_dict()`). Two named settings decide the severity: `alpha` (default 0.01) is the error rate of every statistical claim, `tolerance` (default 0.01) is the smallest score inflation worth acting on. `"high"` means the score is inflated by more than `tolerance` with error rate `alpha`. Facts (copies, unrouted IDs, an encoding that reproduces the target means) are marked `proven`; everything else is worded as suspicious, because a score difference does not prove how the model will be used. `strict=True` raises on a high-severity finding, for use in a test suite.

Method, evaluation on public data and limits: [docs/leak-check.md](docs/leak-check.md).

## Best Cutoff

`OOSThresholdClassifier` chooses the decision cutoff of a binary classifier from out-of-sample scores: for a metric, a metric under a constraint, or a gain per outcome. It is the counterpart of scikit-learn's `TunedThresholdClassifierCV` and keeps its names (`scoring`, `response_method`, `best_threshold_`, `best_score_`).

```python
from outofsample import OOSThresholdClassifier

model = OOSThresholdClassifier(RandomForestClassifier(), scoring="f1", id_col="id", cv=5)
model.fit(X, y)

model.best_threshold_            # predict() returns the positive class from this score on
model.best_score_                # F1 with the cutoff of every fold chosen on the other folds
model.best_score_interval_       # 95% interval for F1 on new data
model.best_threshold_interval_   # how much the cutoff moves under resampling
model.predict(X)                 # out-of-sample scores, cut at best_threshold_

# the most precise cutoff that still finds 80% of the positives
OOSThresholdClassifier(clf, scoring="precision", constraint=("recall", 0.8))
# a missed positive costs 100, a false alarm 5, a hit earns 50
OOSThresholdClassifier(clf, scoring={"tp": 50, "fp": -5, "fn": -100})
```

| Parameter | Description |
|---|---|
| `scoring` | `"balanced_accuracy"` (default), `"f1"`, `"accuracy"`, `"precision"`, `"recall"`, or a dict of gains for `"tp"`, `"fp"`, `"fn"`, `"tn"` |
| `constraint` | `(metric, minimum)`, for example `("recall", 0.8)` |
| `pos_label` | The positive class (default: `classes_[1]`) |
| `response_method` | `"auto"`, `"predict_proba"` or `"decision_function"` |
| `n_resamples` | Bootstrap resamples of the out-of-sample scores, for the cutoff and the intervals (`0`: best cutoff of the scores as they are, no intervals) |
| `confidence_level` | Level of the two intervals (default 0.95) |

A cutoff that is chosen and scored on the same scores looks better than it is (`optimistic_score_`). `best_score_` is measured with cutoffs chosen without the fold they are applied to, and the interval scores each resampled cutoff only on rows it was not chosen on. A constraint holds on the training scores; on new data it holds on average, not for sure: with a minimum recall of 0.8, the recall on new data was 0.81 on average and below 0.8 in 26 to 42% of the test runs. [docs/best-cutoff.md](docs/best-cutoff.md) has the measurements behind the defaults, the comparison with scikit-learn and the limits.

## Model Report

`model_report` puts the honest picture of a fitted model in one place. It computes nothing new: every number is the one that `cv_results_`, the model's own methods, scikit-learn or `suspicious_rows` return.

```python
from outofsample import model_report

report = model_report(model, X, y, segments="region")   # X, y: the training rows
print(report)
# Model report: OOSClassifier(RandomForestClassifier), 600 rows
# Out-of-sample accuracy: 0.7833 (folds from 0.7333 to 0.8167, standard deviation 0.031). Training 1, gap +0.22
# ...
report.scores        # DataFrame; report.to_dict() gives plain data
```

| Part | Content | Source |
|---|---|---|
| `scores` | Per metric: out-of-sample score, mean, standard deviation, minimum and maximum over the folds, training score, gap | `cv_results_`; the same metric function for the model for new rows on its training rows |
| `calibration` | Calibration curve and Brier score per class (classifiers) | `sklearn.calibration.calibration_curve`, `brier_score_loss` on the out-of-sample probabilities |
| `intervals` | Coverage and mean width or set size (interval and set models) | `coverage`, `interval_width`, `set_size` |
| `segments` | `n` and the scores per segment (`segments=` a column of `X` or one label per row) | the metric function of `scores` on the out-of-sample predictions |
| `suspicious`, `n_flagged` | The most suspicious rows | `suspicious_rows(model, X, y, scale=False)` |
| `leaks` | A leak check result you pass, `leaks=leak_check(...)` | shown as given |
| `routing`, `warnings`, `not_applicable` | Where the rows were scored, what to know before trusting the numbers, and why a part is missing | `routing_report`, warnings of the calls above |

The gap is the training score minus the out-of-sample score. All built-in metric names count upwards (`neg_log_loss`, `neg_mean_squared_error`), so a positive gap always means that the training score looks better than the model is; for a metric function of your own the direction is not known and `greater_is_better` is empty. The standard deviation over the folds shows how much the score moves between folds. It is not a confidence interval, because the folds share training rows. The function raises when the model knows none of the rows and warns when it does not know all of them: on rows the model was trained on under other IDs, the report would look honest and not be. Rows without an out-of-sample score (first block of `TimeFolds`) are left out of every part. For an `OOSThresholdClassifier` the scores are those of the classifier inside, at its usual cutoff; the cutoff's own value is `best_score_`. Models without a single model for new rows (`new_rows="average"`) get no training score, and wrappers that are not built on one scored model (stacking, PU, quantile regression, `OOSRepeated`) get the parts that apply; `not_applicable` says which parts are missing and why.

## API Reference

### Classes

| Class | Description |
|---|---|
| `OOSClassifier` | K-fold OOS classifier wrapper |
| `OOSRegressor` | K-fold OOS regressor wrapper |
| `OOSTransformer` | K-fold OOS transformer wrapper |
| `OOSCalibratedClassifier` | Calibrated OOS classifier |
| `OOSConformalRegressor` | Conformal prediction intervals |
| `OOSConformalQuantileRegressor` | Conformalized quantile regression (adaptive intervals) |
| `OOSConformalClassifier` | Conformal prediction sets (LAC / APS / RAPS, class-conditional) |
| `OOSPUClassifier` | Positive-unlabeled learning with uncertainty |
| `OOSThresholdClassifier` | Decision cutoff chosen from out-of-sample scores, with an honest value and intervals |
| `OOSStackingClassifier` / `OOSStackingRegressor` | Leak-free stacking with nested cross-fitting |
| `OOSRepeated` | Average of several fold splits, with the spread between them |
| `OOSSearch` | Grid or random search inside every fold, with an honest score |
| `OOSPipeline` | Chain preprocessing steps with an estimator or wrapper, all fitted inside each fold |
| `SHAPWrapper` | SHAP explainability adapter |
| `TimeFolds` | Folds in time order, passed as `cv` |

### Functions

| Function | Description |
|---|---|
| `OOSModel(estimator, **kw)` | Factory returning OOSClassifier or OOSRegressor |
| `predict_oos(estimator, X, y, ...)` | One-shot OOS predictions |
| `save_model` / `load_model` | Persistence (`format="joblib"` or `"skops"`) |
| `get_untrusted_types` | Types a skops artifact needs trusted before loading |
| `leak_check(estimator, X, y)` | Look for target leakage: findings with severity, evidence and advice |
| `routing_report(model, X)` | Share of rows routed to fold models vs the general model |
| `suspicious_rows(model, X, y)` | Rows ranked by disagreement between label and out-of-sample prediction |
| `model_report(model, X, y)` | Scores with fold spread, gap to training, calibration, intervals, segments and suspicious rows in one object |

### Common Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `estimator` | estimator | required | Any sklearn-compatible estimator |
| `id_col` | str, int, None | `"id"` | Row identifier column. `None`: recognize training rows by their content |
| `cv` | int, splitter or list | `5` | Number of folds, a scikit-learn splitter, a list of `(train_idx, test_idx)` pairs, or `TimeFolds` |
| `random_state` | int or None | `None` | Seed for splitting |
| `stratified` | bool | `True` | Stratified folds for classifiers |
| `group_col` | str or None | `None` | Group column for panel data. `X` needs it at predict time too, for new rows; missing values are allowed |
| `scoring` | str, list, dict, None | `None` | Metric names, or a dict of names / functions `f(y_true, y_pred)` |
| `strict` | bool | `True` | Raise instead of warn when predictions would silently be in-sample (leaky/partial CV splitter, prediction IDs of a different type than training IDs) or a metric name is unknown |
| `n_jobs` | int or None | `None` | Number of models fitted at the same time, in threads (`-1`: all cores) |
| `new_rows` | str | `"global"` | What scores rows with unseen IDs: `"global"` (a model trained on all rows) or `"average"` (mean of the fold models) |

**Strict mode.** Every wrapper refuses, by default, situations that would quietly break the out-of-sample guarantee: a custom splitter that never holds some rows out (e.g. `TimeSeriesSplit`) or splits duplicate IDs or groups across folds, prediction IDs whose type cannot match the training IDs (e.g. `"1"` vs `1`), missing IDs, and float IDs too large to be exact. Pass `strict=False` to downgrade these to warnings.

**Parallel fits.** `n_jobs=4` fits four models at a time and gives the same results as `n_jobs=None`. It helps with models that use one core, such as `GradientBoostingClassifier` (on 20,000 rows, 5 folds took 19 s and not 59 s). It does not help with models that use all cores already, such as a random forest with its own `n_jobs`. Each running fit holds its own copy of its training rows, so expect two to three times the memory.

**Metrics.** `cv_results_` has accuracy, balanced accuracy and log loss by default. For two classes it also has `f1`, `precision` and `recall` of the positive class (`classes_[1]`) and `roc_auc`; for more classes `f1_weighted`, `precision_weighted` and `recall_weighted`. The names mean the same as in scikit-learn. Regressors have R², MSE and MAE. `scoring` takes scikit-learn names such as `"average_precision"`, `"neg_brier_score"` or `"neg_root_mean_squared_error"`, or functions `f(y_true, y_pred)`.

**Weights and conformal intervals.** `sample_weight` is used to train the models, not in the conformal margins: every row counts the same there. The coverage refers to data distributed like the unweighted training rows. If the weights stand for another population, the coverage in that population can differ.

**Early stopping.** Arguments of `fit` that do not have one value per training row, such as `eval_set`, reach every fold model unchanged. Rows in `eval_set` that are also in `X` help to choose the number of rounds for the model that scores them. Use a separate set of rows, or an estimator that splits its own training rows (`early_stopping=True` in scikit-learn).

**ID matching.** Numeric IDs match by value (`1`, `1.0`, `np.int64(1)`). Dates and datetimes match by value in any unit or type (`datetime64[ns]`, `datetime64[D]`, `date`, `Timestamp`; a date is midnight), and time-zone-aware datetimes match by instant. Strings, bytes, UUIDs, tuples and other hashable objects match by equality.

**Without an ID column.** With `id_col=None` a training row is recognized by its content: the features, and the group and time column if used. It is found in any order or subset, as a DataFrame or an array, as `float32`, and after a round trip through a CSV file with all digits. Everything else is a new row. **Rounded numbers do not match**, not even to 9 digits: rows from `to_csv(float_format="%.6f")`, `round(6)`, a `NUMERIC` database column or a spreadsheet count as new, and the general model, which was trained on them, scores them. `predict` warns about new rows that are nearly equal to training rows. It notices copies with 3 or more decimals, though not every row of them, and none that were rounded more strongly. If you have rounded copies, use an ID. The index of a DataFrame is ignored. Three consequences:

- Rows with identical features cannot be told apart, so they share a fold; `fit` warns about them.
- If a feature of a training row changes, for example because the age was updated, the row counts as new and is scored by the general model, which was trained on the old version of it.
- If you have stable labels, use them: an `id_col`, or `ids=df.index`.

Conformal margins are infinite when a calibration set has fewer than `1/alpha - 1` residuals — so few residuals cannot show how large the margin must be; `fit` warns when it happens.

## Leakage gotchas

[docs/leakage-gotchas.md](docs/leakage-gotchas.md) walks through the common ways cross-validation leaks (preprocessing fitted before the split, duplicate IDs across folds, in-sample scoring, stacking, time order, tuning on the evaluation folds) and how the wrappers avoid each. [`examples/leakage_demo.py`](examples/leakage_demo.py) shows the effect on a pure-noise target: naive recipes score ROC AUC 0.77–1.00, the OOS wrappers about 0.5.

## Notebooks

See `notebooks/` for walkthrough guides:

1. **General Usage** — core API and OOSPipeline
2. **Calibration** — probability calibration methods and strategies
3. **Conformal Intervals** — constant, adaptive, and asymmetric intervals
4. **End-to-End** — full CLV pipeline with encoding, calibration, intervals, and SHAP
5. **PU Learning** — Elkan–Noto correction, bagging uncertainty, masked validation, refinement

## Development

```bash
git clone https://github.com/calebdame/outofsample.git
cd outofsample
conda create -n outofsample python=3.12 -y
conda activate outofsample
pip install -e ".[dev,all]"
pytest tests/
```

## Releasing

Tagging `v<version>` publishes to PyPI through GitHub Actions with trusted publishing (no stored token). See [docs/releasing.md](docs/releasing.md) for the one-time setup and the release steps.

## Related

[pymutualinfo](https://github.com/calebdame/pymutualinfo) (`pip install pymutualinfo`, `import pymutualinfo`) ranks and selects features by mutual information with mRMR, CMIM and JMI. Use it for feature selection before modeling, and outofsample to keep the modeling itself leak-free.

## License

BSD 3-Clause (Caleb Dame)
