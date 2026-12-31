# Changelog

## 1.2.0 (2026-12-31)

This release changes results and some interfaces. Read the next two lists before you upgrade.

### Removed

- `drift_report` and `classifier_two_sample_test`. Packages such as evidently, nannyml and alibi-detect compare two datasets. `routing_report` stays
- `calibration_cv="hybrid"` with `hybrid_cv_cal`, and `conformal_cv="hybrid"` with `hybrid_cv_weight`. Use `"cross"` (default) or an integer. The conformal mode used the residual of a row for the interval of the same row, and rounded the weight to a whole number. Models saved by 1.1.0 with a hybrid mode do not load and must be fitted again; all others load
- `OOSPipeline(nested=...)` and the attributes `transformers_`, `fold_chains_` and `nested_from_`. Every step is fitted inside each fold now

The old names raise errors that say this.

### Breaking changes in short

The sections below have the details.

- Results change: probabilities of `OOSCalibratedClassifier` with `"platt"` and `"beta"`, and with the default, which is `"beta"` now, scores of `OOSPipeline`, prior and scores of `OOSPUClassifier`, sets of `OOSConformalClassifier`, and predictions for new rows of a known group
- `cv_results_["overall"]["f1"]`, `precision` and `recall` are those of the positive class for two classes, as with `scoring=["f1"]` and in scikit-learn. They were averages weighted by class size, so they were larger for rare classes (0.84 instead of 0.35 for an event with a rate of 14%). For more classes the averages are called `f1_weighted`, `precision_weighted` and `recall_weighted`
- `get_untrusted_types` raises for a joblib file (it returned an empty list), and `load_model(..., trusted=[...])` refuses one
- `get_oos_predictions()` returns a DataFrame in the order of the training data, not a dict
- `id_col=None` recognizes training rows by their content, not by their position
- With `group_col`, `X` needs the group column at prediction time if it has new rows
- Under `strict=True` (default) more input is refused: missing IDs, float IDs from 2^53 on, prediction groups of another type, and splitters that ignore `group_col`
- `predict_proba` and `decision_function` exist only if the wrapped estimator has them
- `scoring="log_loss"` is the log loss, not its negative
- Pipelines saved by 1.1.0 with an integer `id_col` refuse to predict, and other old pipelines cannot be saved again

### Added

- Polars input: every `fit`, prediction method and helper takes a Polars DataFrame or Series (`X`, `y`, `ids`, `sample_weight`) and gives the same results as pandas input. The frame is converted once where it enters, without pyarrow; dates, datetimes with time zones, categoricals and nulls keep their meaning. `suspicious_rows`, `coverage_curve`, `conditional_coverage` and `leak_check(...).to_frame()` return Polars for Polars input. A `LazyFrame` and nested columns are refused with a clear message. Polars stays optional (`pip install outofsample[polars]`); Polars frames used to be refused
- `n_jobs` in every wrapper, `OOSPipeline` and `predict_oos`: fits the fold models in threads, with the same results. The default is one after the other
- `TimeFolds(time_col, n_splits, gap=None, window=None)`, for `cv`: folds in time order. Each row is scored by a model trained on earlier rows only, new rows by the model that fits their time, and rows without earlier data get NaN and a warning. Works in every wrapper except `OOSPUClassifier`. `routing_report` and `last_routing_` have the new entry `n_unscored`
- `OOSSearch`: grid or random search inside every fold, so that out-of-sample scores include the cost of the search. Reports the honest score next to the usual optimistic one and the parameters of every fold. Works around estimators, calibrated and conformal wrappers and `OOSPipeline`, and as the last step of `OOSPipeline`
- Metric names `average_precision`, `neg_brier_score` and `neg_root_mean_squared_error`
- `conditional_coverage(by=...)` accepts a column of `X` that is not a feature of the model, or an array with one value per row
- `suspicious_rows(model, X, y)` ranks rows by how strongly their label disagrees with the model that never saw them: likely label errors (confident learning, with a flag, a suggested label and a p-value per row) and outlying regression targets (out-of-sample residual scaled by the local difficulty). Works with every fitted classifier wrapper that has `predict_proba` and every regressor wrapper. The defaults are measured on public data with corrupted labels; see `docs/suspicious-rows.md`, also for the cases where it does not work
- `new_rows="average"` in every wrapper with predictions, `OOSPipeline` and `OOSSearch`: new rows get the mean of the fold models, and no general model is trained. The default stays `"global"`. `predict_oos` uses it and saves one fit. The README compares both on 13 public datasets. `routing_report` and `last_routing_` have the new entry `new_rows`
- `OOSRepeated`: fits any wrapper on several different splits and averages the out-of-sample scores of each row. `spread` gives their standard deviation. Intervals use the median of the ends, prediction sets a majority vote
- `leak_check(estimator, X, y, ...)` looks for target leakage in one call and returns a `LeakReport` with findings (severity, evidence, advice) and a short text form. It takes a scikit-learn estimator (the evaluation under test is then cross-validation on random rows) or a wrapper, fitted or not (its own folds). Checks: rows that share an ID or a group in different folds, exact and near copies in different folds, random folds that beat folds of whole time blocks, a single column that predicts the target almost perfectly, ID-like columns with signal, columns that are a target encoding computed on all rows, rows no fold model holds out, target-dependent steps of pipelines saved by 1.1.0, and a claimed score above the honest one. Measured effects use folds of whole units against folds of shuffled units, with the error rate `alpha` and the smallest inflation that matters, `tolerance`, as named settings; findings that are not facts are worded as suspicious. See `docs/leak-check.md`
- `OOSThresholdClassifier`: chooses the decision cutoff of a binary classifier from out-of-sample scores, for a metric (`"f1"`, `"balanced_accuracy"`, ...), a metric under a constraint (`scoring="precision", constraint=("recall", 0.8)`) or a gain per outcome (`scoring={"tp": 50, "fp": -5, "fn": -100}`). `best_score_` is measured with cutoffs chosen without the fold they are applied to, next to the usual `optimistic_score_`; bootstrap intervals for the value and the cutoff resample whole IDs and groups. Names follow scikit-learn's `TunedThresholdClassifierCV`. Works with `TimeFolds`, `save_model` and `routing_report`, as the last step of `OOSPipeline`, and inside `OOSSearch` and `OOSRepeated`; see `docs/best-cutoff.md` for the measurements and the limits
- `model_report(model, X, y, segments=None)`: one object with the out-of-sample scores and their spread over the folds, the gap to the training scores, calibration, interval coverage and width, scores by segment and the most suspicious rows, as plain data and as readable text. Every number is the one of the underlying function. It raises when the rows are not the training rows of the model
- `load_model(..., format="skops")` refuses a joblib file before anything is loaded
- With `id_col=None`, a warning when new rows are nearly equal to training rows, for example because an export rounded them

### Fixed

- Datetime IDs always match themselves. With `datetime64[ns]` IDs (the default in pandas 2) every training row was silently scored by the general model, i.e. in-sample; the same happened when the unit or type changed between `fit` and `predict` (`ns` vs `us`, `date` vs `datetime`). All wrappers now normalize IDs with one shared function: dates and datetimes match by value in any unit, time-zone-aware datetimes match by instant. Models saved by earlier versions are corrected when they are loaded
- `OOSPipeline` keeps the time zone of ID and group columns between steps
- Datetime IDs with sub-microsecond parts and time-zone-aware datetime IDs can be saved with `format="skops"` without listing extra trusted types
- `OOSCalibratedClassifier` encodes binary labels before fitting the calibrators. With labels other than 0/1 the isotonic, temperature and Venn-ABERS methods returned wrong values (for labels 1/2 even "probabilities" above 1) or crashed (string labels), and `calibration_method="auto"` always fell back to Platt scaling for string labels
- Targets of shape `(n, 1)`, e.g. `df[["y"]]`, are flattened with a `DataConversionWarning` in every wrapper. The conformal regressors broadcast them against 1-D predictions and returned intervals several times too wide (or of the wrong shape), and classifiers silently dropped stratification. Calibrated, conformal and stacking wrappers refuse targets with several columns with a clear error
- A custom splitter that ignores `group_col` raises under `strict=True` (warns with `strict=False`) in every wrapper. Rows were silently scored by fold models that had seen their group
- `OOSPUClassifier(method="bagging")` samples whole IDs, and whole groups with `group_col` (previously ignored with a warning). Rows that repeat an ID were scored by bags trained on the same ID; on noise with repeated IDs the AUC was 1.0
- `OOSPUClassifier(method="bagging")` scores no row in-sample any more. Rows that landed in every bag, for example all unlabeled rows when there are fewer of them than labeled positives, were scored by models trained on them. Each ID is now left out of at least one bag, and a bag takes at most 80% of the unlabeled rows
- `OOSPUClassifier(method="weighted")` keeps groups together in its second stage as well
- Bagging `OOSPUClassifier` models trained on repeated IDs use the right out-of-bag models after `save_model`/`load_model`
- `calibration_cv=<int>` and `conformal_cv=<int>` keep rows that share an ID or a group in the same sub-fold. A row was calibrated by a calibrator that had seen other rows of its ID (AUC 0.59 on noise with six rows per ID), and conformal margins contained the residuals of the same ID
- `OOSPipeline` with an integer `id_col` used a feature as the ID from the second step on, and dropped it from the features (accuracy 0.52 instead of 0.99). IDs and groups are now taken from `X` once and passed to every step. Such a pipeline saved by 1.1.0 refuses to predict and must be fitted again
- A failed `save_model` leaves the previous artifact intact. It had already overwritten `metadata.json`, so the old model could not be loaded any more. The new artifact now replaces the old one only when it is complete, and files of your own in the directory are kept
- `save_model` accepts numpy integers and `RandomState` objects as `random_state`
- A failed `refresh` leaves the model as it was. An error while retraining used to leave it with a fold model but without its predictions
- Mondrian intervals give every value of a numeric column with at most `mondrian_bins` distinct values (0/1, bool, small counts) its own bin, and missing values too. The two largest values shared a bin (coverage 1.0 and 0.8 at a 0.9 target for a 0/1 column), and one missing value removed all bins. `conditional_coverage` had the same bins, which hid the problem
- Predicted string labels are no longer cut to the longest label the first fold model knows (after a `refresh` with a longer new class)
- Randomized APS and RAPS draw one number per ID instead of one per position in the batch. Rows scored one at a time all got the same draw, which broke the coverage (0.80 instead of 0.90 for one seed). `random_state=None` picks a random seed and `RandomState` objects work
- `sample_weight` reaches the calibrators of `OOSCalibratedClassifier`. They were fitted without weights and undid their effect
- Multi-output classifiers work with folds of different sizes, have one array of class labels per output, and return OOS probabilities as a list like `predict_proba`. Multi-output regressors and classifiers get metrics, averaged over the outputs
- `decision_function` works when a fold misses a rare class, and calibration works when a calibration set has only one class
- `OOSTransformer` accepts transformers with string or pandas output. Folds with different numbers of output columns raise an error that names the problem
- `load_model(path, name=...)` finds the only version, and models saved under names such as `"final"` can be found. Loaded models keep `scoring`
- Conformal ranks are no longer one too high through rounding (e.g. n=9, alpha=0.7), and `OOSConformalQuantileRegressor.predict` returns the midpoint of the quantile models where the interval is infinite, not NaN
- `group_col` works with IDs that occur in several groups: these groups share a fold. `fit` used to refuse such data
- `interval_method="cv_plus"` scores training rows with the model that held them out. It used all fold models, most of which were trained on the row, so the coverage on training data was up to 1.0
- `calibration_method="auto"` chooses one method on the pooled out-of-sample scores and uses it in every fold. It chose per calibrator, so the folds could use different methods and `best_calibration_method_` named only one of them
- `OOSConformalQuantileRegressor` uses the lower and upper quantile predictions in order where the two models cross. Such rows got an interval of width 0
- `cv_results_` survives `save_model` and `load_model`. It was empty after loading, except for the stacking wrappers
- `scoring="roc_auc"` and `"average_precision"` work with binary classifiers that only have `decision_function`. A requested metric that cannot be computed, such as `"neg_log_loss"` without probabilities or `"f1"` with three classes, raises under `strict=True` and warns otherwise. It was left out, or computed as a weighted average
- `conformal_cv=<int>` warns when a margin rests on the rows of only a few IDs or groups

### Changed

- IDs that cannot identify a row are refused under `strict=True` (a warning with `strict=False`), at `fit` and at prediction time: missing IDs (NaN, NaT, None), and float IDs from 2^53 on, which no longer equal the integers they came from. `bytes` and `str` IDs, and time-zone-aware and naive datetimes, are no longer treated as the same type
- `id_to_fold_` and `group_to_fold_` hold `datetime.datetime` keys for every kind of date or datetime ID (UTC when time-zone-aware)
- With `id_col=None` a training row is recognized by its content, in any order, subset or container; everything else is a new row. Before, the row position was the ID, so reordered rows silently got in-sample predictions and new rows counted as training rows. Rows with identical features share a fold. Models saved by 1.1.0 keep their positions and refuse another number of rows
- New rows of a known group are scored by the fold model (calibrator, margin, stacking path, bags) that held the group out, in every wrapper. If `X` has no `group_col` and some IDs are new, prediction raises under `strict=True`. They went to the general model, which was trained on their group (accuracy 1.0 on noise with near-identical rows per group). `routing_report` and `last_routing_` count them as `n_seen`. Prediction groups of another type than the training groups raise under `strict=True`
- `OOSCalibratedClassifier` uses `calibration_method="beta"` by default (was `"platt"`). On 22 public datasets, 3 kinds of models and 500 to 8,000 rows it had the lowest log loss at every size, together with Venn-ABERS, and made the log loss clearly worse than no calibration in only 1 of 219 cases. The table is in the README
- Platt scaling (`"platt"`) is fitted on the log-odds of the score and without a penalty, with Platt's smoothed targets; `"beta"` has no penalty either and is always monotonic. The penalty shrank probabilities towards the base rate: for an event with a rate of 0.8% the top 1% of the rows got 0.8% instead of 9%. **All probabilities from these two methods change.** Models saved by 1.1.0 keep their calibrators
- `predict_proba` and `decision_function` exist only if the wrapped estimator has them, as in scikit-learn. `scoring="roc_auc"` gave NaN for estimators without `decision_function`, and scikit-learn's `StackingClassifier` could not use `OOSClassifier(LinearSVC())`
- `OOSPipeline` is a scikit-learn estimator: `get_params`, `set_params` (`lr__C=...`), `clone`, `GridSearchCV` and `cross_val_score` work. Its methods exist only if the final step has them. `OOSPUClassifier` and the stacking wrappers can be the final step
- `cv` accepts NumPy integers and a list of `(train_idx, test_idx)` pairs in every wrapper. Generators and other invalid values raise a clear error
- `sample_weight` is a named argument of `fit`, so that scikit-learn's metadata routing can request it
- Sparse or one-dimensional `X`, `X` without features and `y=None` raise errors that say what is wrong
- **`OOSPipeline` fits every step inside each fold**, like an sklearn `Pipeline` wrapped in `OOSClassifier`, and scores each row, known or new, with one matching chain. Before, the final models were trained on features from different fold transformers. When those disagree on the meaning of a column, the model was wrong: with a PCA on isotropic data the accuracy was 0.56 instead of 0.96, and one-hot columns could stand for different categories in different folds. Consequences:
  - Steps that use the target do not leak, at any depth. `TargetEncoder` inside a `ColumnTransformer` or sklearn `Pipeline` was not detected and leaked slightly
  - The `nested` parameter and the attributes `transformers_`, `fold_chains_` and `nested_from_` are gone. The fold chains are the models of `final_estimator_`
  - Sparse output is passed on to the next step and not converted to a dense array. Use `OneHotEncoder(sparse_output=False)` in front of an estimator that needs dense input
  - `mondrian` names a column of `X`, not a column of the transformed data
  - Pipelines saved by 1.1.0 still load and predict as before, but cannot be saved again
- `OOSConformalClassifier` scores a label with the probability ranked above it, without its own probability, when `randomized=False` (APS and RAPS). Coverage stays guaranteed and the sets get much smaller for confident models: a label with probability 1 used to have the worst possible score, so random forests got sets of nearly all classes
- `scoring="log_loss"` reports the log loss itself, not its negative (use `"neg_log_loss"` for that)
- With explicit `ids=`, a column named `id_col` in `X` is dropped and not used as a feature
- Faster, with the same results. Best of three runs of 1.1.0 and this version on the same machine (8 cores, scikit-learn models that take little time themselves, 1 million rows and 20 features if not noted):

  | Task | 1.1.0 | Now |
  |---|---|---|
  | Venn-ABERS, predict 1 million rows | 39 s | 1.2 s |
  | Venn-ABERS, predict one row | 1.6 s | 0.001 s |
  | Venn-ABERS, fit (builds a lookup table now) | 8.3 s | 12.4 s |
  | CV+ intervals for 500 new rows | 23 s | 0.05 s |
  | `coverage_curve` (the models predict once for all alphas) | 6.4 s | 3.0 s |
  | Stacking with 5 folds, fit on 100,000 rows (half as many inner fits) | 32 s | 21 s |
  | `calibration_cv=5`, save | 15.5 s | 2.6 s |
  | `calibration_cv=5`, load | 5.6 s | 1.7 s |
  | `calibration_cv=5`, size on disk | 46 MB | 16 MB |
  | `OOSClassifier`, fit with integer IDs | 11.4 s | 6.5 s |
  | `OOSClassifier`, predict training rows with integer IDs | 0.9 s | 0.6 s |
  | `OOSClassifier`, predict training rows with string IDs (more checks) | 1.0 s | 1.4 s |

  Models saved by 1.1.0 can still be read
- A splitter that breaks the out-of-sample guarantee is refused before any model is trained, not after
- `OOSPUClassifier` estimates the labeling propensity `c_` and the class prior `prior_` with a new default, `c_estimator="top"`: the largest labeled share among the best-scored rows of the out-of-sample ranking (one standard error taken off, regions of 30 rows or more), on the scores of the base model before calibration. The former default `"e1"` (mean calibrated score of the labeled positives) is `c` times the average of `P(y=1|x)` over the positives, so with overlapping classes the prior came out about twice too large: 0.49 for a true 0.24 on adult, 0.31 for 0.12 on bank (mean absolute error 0.23 on seven public datasets, 0.08 now; 0.27 and 0.12 on a study of 3852 problems from 19 datasets). `"e1"`, `"e3"`, `"quantile"` and `"auto"` (which picks among these three) are still available and unchanged. `prior_` is the largest prior the data allow: it is right when some region holds only positives and too large otherwise, which PU data cannot show; see "How far to trust `prior_` and `c_`" in the README for the measured errors
- `c_ci_` and `prior_ci_` of the new estimator are analytic (Wilson bounds) instead of a bootstrap: the upper end of `prior_ci_` holds whenever labels are selected at random, the lower end assumes a region with only positives. The bootstrap interval of `"e1"` contained the true prior in 4% of the study problems, the new one in 90% to 95% with a pure positive region and in 78% overall. `pu_validation_["c_region"]` reports the top region the estimate rests on, and a `UserWarning` is raised when the prior is poorly determined (interval wider than 0.3 or reaching 1)
- `OOSPUClassifier` calibrates with `calibration_method="isotonic"` by default (was `"platt"`). With the true `c`, isotonic calibration gave the best corrected probabilities on the study data (Brier score 0.118, against 0.123 for Platt scaling on the log-odds and 0.152 for the Platt scaling of 1.1.0)
- `OOSPUClassifier(method="bagging")` moves every bag score from the class balance of its bag to that of the data before averaging, so `oos_scores_` estimates `P(s=1|x)` and `c_` is the labeling propensity `P(s=1|y=1)` as for the other methods. Bag scores were probabilities for the rebalanced bag, and `c_` was 0.56 to 0.71 for a true 0.1. Models saved by earlier versions keep their scale
- The documentation no longer promises a coverage of at least `1 - alpha` for new rows. It is close to that for most models, but the general model is not one of the models whose errors set the width: a linear regression with 100 rows and 100 features covers 66% at a target of 90%. `interval_method="cv_plus"` covers at least `1 - 2 * alpha` for any model
- `OOSCalibratedClassifier` warns when a calibrator has fewer than 25 rows of the rarest class (100 for isotonic and Venn-ABERS). The calibrators of the folds then differ by chance, and the training rows are ranked worse than by the raw scores. The README has the size of the effect
- An unknown `calibration_method`, and `"venn-abers"` with more than two classes, raise before the models are fitted
- `get_oos_predictions()` returns a DataFrame with the columns `id`, `fold`, `prediction` and `probability_<class>`, in the order of the training data and with its index. It was a dict of arrays (`ids`, `fold_indices`, `predictions`, `probabilities`), and the base wrappers returned it in fold order, so that it silently did not line up with `y`
- `cv_results_` of classifiers has `neg_log_loss` and, for binary targets, `roc_auc` by default
- Clear errors for a missing `estimator`, several group columns, a group splitter without `group_col` and an empty `X`

## 1.1.0 (2026-12-04)

Minor release: the strict-mode behavior changes below are why this is 1.1.0 rather than a patch.

### Added

- Release workflow (`.github/workflows/release.yml`): pushing a `v<version>` tag checks the tag against the package version, builds and `twine check`s the sdist and wheel, tests the installed wheel, publishes to PyPI via trusted publishing (OIDC) and creates a GitHub release; setup in `docs/releasing.md`
- "Leakage gotchas" docs page (`docs/leakage-gotchas.md`) with a runnable naive-CV vs OOS demo on a pure-noise target (`examples/leakage_demo.py`)
- `OOSStackingClassifier` / `OOSStackingRegressor` — leak-free stacking on shared folds (respecting `id_col` duplicates and `group_col`): each fold's meta-model is trained on nested cross-fitted base predictions (base estimators refitted without that fold), so no model in a training row's prediction path saw the row's fold, directly or through meta-features; unseen IDs use the base general models and a general meta-model. `stack_method`, `passthrough`, `transform` (routed meta-features), `get_oos_predictions`, `cv_results_` and `save_model`/`load_model` support. `nested=False` (faster, second-order leakage) raises under `strict=True`
- `OOSPUClassifier` — positive-unlabeled learning built on OOS scores:
  - `method="elkan-noto"`: propensity correction `P(y=1|x) = P(s=1|x)/c` with `c` estimated from out-of-sample calibrated scores of the labeled positives (`e1`/`e3`/`quantile`/`auto`); known-prior override via the SCAR identity
  - `method="bagging"` (Mordelet–Vert): positive + unlabeled-subsample bags with out-of-bag scoring for every row; per-sample percentile uncertainty bands
  - Percentile bootstrap CIs on `c_` and `prior_` — asymmetric by construction, as are all per-sample bands
  - Masked-holdout internal validation (`mask_frac`): hides a fraction of labeled positives to score recovery; drives `c_estimator="auto"` selection; metrics in `pu_validation_` (masked recall, Lee & Liu criterion)
  - Iterative refinement (`refine_rounds`): self-training loop that flips the most confident unlabeled rows to positive, gated by corrected OOS probability (or the CI lower bound with `ci_gated` bagging), with a frozen-propensity masked-recovery stopping rule (improve/plateau/degrade semantics, `patience`, `tol`); history in `refine_history_`, flips in `flipped_ids_`
- `id_to_fold_` passthrough on `OOSCalibratedClassifier` and `OOSConformalRegressor`
- Module-level `fit_single_calibrator` / `apply_single_calibrator` primitives in `_calibration` (shared with the PU module)
- Multi-alpha conformal intervals: `predict_interval` / `coverage` / `interval_width` accept any `alpha` in (0, 1) at predict time — nonconformity scores are stored at fit, so no refit is needed (previously raised); works across cross/hybrid/cv modes and with `normalize=True`
- Composite persistence: `save_model` / `load_model` now support `OOSCalibratedClassifier`, `OOSConformalRegressor`, `OOSPUClassifier`, and `OOSPipeline` via recursive artifacts (inner OOS models nested in the base format, wrapper state in joblib); multi-alpha survives the roundtrip
- Notebook `05_pu_learning.ipynb`: end-to-end PU walkthrough (Elkan-Noto correction, bagging uncertainty bands, masked validation, iterative refinement, persistence)
- Mondrian (bin-conditional) conformal intervals: `mondrian="difficulty"` or a feature column on `OOSConformalRegressor` — conformal quantiles per (fold, bin) so coverage holds within each bin, estimator-agnostic; small cells fall back to non-Mondrian quantiles with a warning; composes with `normalize` and multi-alpha
- CV+/jackknife+ intervals: `interval_method="cv_plus"` builds intervals from order statistics over all fold models' predictions and stored raw residuals (Barber et al. 2019, >= 1-2*alpha finite-sample guarantee) with no extra training; true jackknife+ via `cv="loo"` (cost-guarded)
- Interval diagnostics: `coverage_curve` (coverage/width across an alpha grid) and `conditional_coverage` (per-bin coverage by prediction, difficulty, or any feature) returning plain DataFrames
- Mondrian and CV+ state persist through `save_model`/`load_model`, including multi-alpha after loading; notebook 03 gains Mondrian, CV+, and diagnostics sections
- Weighted Elkan-Noto PU method (`method="weighted"`): two-stage retrain on weighted unlabeled duplicates sharing IDs (leak-free duplicate-ID folds); best ranking, probabilities not post-calibrated (documented trade-off)
- Venn-ABERS calibration (`calibration_method="venn-abers"`, binary): calibrated probability intervals via `predict_proba_interval` on `OOSCalibratedClassifier`, and c-CI-adjusted intervals on `OOSPUClassifier`
- Conformal-PU prediction sets: `OOSPUClassifier.predict_set(X, alpha=...)` with an asymmetric honest guarantee — `P(1 in set | y=1) >= 1-alpha` under SCAR, `{0}` side best-effort; any alpha at predict time; supported by all PU methods
- Persistence for the new PU state (weighted stage-1 propensity model, prediction-set calibration scores, Venn-ABERS calibrators); notebook 05 gains weighted-EN, Venn-ABERS, and prediction-set sections
- `OOSConformalQuantileRegressor` — conformalized quantile regression (CQR): lower/upper quantile models fitted out-of-sample on shared folds, cross-conformal margins from the scores `max(q_lo - y, y - q_hi)` for adaptive intervals with the finite-sample coverage guarantee; automatic quantile configuration for scikit-learn gradient boosting, `QuantileRegressor`, LightGBM, XGBoost and CatBoost (also inside a `Pipeline`), explicit `lower_estimator`/`upper_estimator`, asymmetric variant (`symmetric=False`), any alpha at predict time
- `OOSConformalClassifier` — conformal prediction sets for classification from out-of-sample probabilities: LAC, APS and RAPS scores, randomized variants, class-conditional (Mondrian) coverage via `mondrian="class"`; `predict_set` (membership matrix or label lists), `set_size`, `coverage`, any alpha at predict time
- Both new conformal wrappers are supported as `OOSPipeline` final steps (new `OOSPipeline.predict_set` / `set_size`; `OOSPipeline.coverage` forwards `alpha`) and by `save_model` / `load_model`
- Module-level `conformal_quantile` / `cross_conformal_quantiles` helpers in `_intervals` define the conformal quantile rule once for every conformal wrapper
- Pickle-free persistence: `save_model(..., format="skops")` stores every estimator and wrapper state with skops instead of joblib (new optional extra `outofsample[skops]`, included in `all`). `load_model` detects the format from the metadata, refuses object types outside the skops defaults unless they are listed in `trusted=[...]` (`UntrustedTypesError`, raised before anything is deserialized), never opens `.joblib` files of a skops artifact, and refuses components saved with a different serializer. `get_untrusted_types` lists the types to review. The default format stays joblib and all existing artifacts load unchanged
- `refresh(X, y, strategy=...)` on `OOSClassifier`, `OOSRegressor` and `OOSTransformer`: adds new rows and IDs without a full retrain while keeping the out-of-sample guarantee. `"append"` places new IDs in a new fold served by the previous general model and retrains only the general model; `"assign"` places new IDs in existing folds by a stable, process-independent hash of the ID (or group) and retrains only fold models whose training rows changed. Known IDs and groups keep their fold; unchanged models are detected with row fingerprints recorded at `fit` (persisted by `save_model`, together with the new `group_to_fold_` map); details of each call in `refresh_info_`. Composite wrappers raise `NotImplementedError`
- Routing diagnostics: `routing_report(model, X)` reports how many prediction rows are scored by held-out fold models vs the general model (unseen IDs), per fold, without predicting; every wrapper records the same statistics for its most recent prediction call in `last_routing_` (`predict`, `predict_proba`, `decision_function`, `transform`; delegated by calibrated, conformal, CQR, conformal-set, PU and pipeline wrappers; recorded by the stacking estimators). Not persisted, cleared on refit
- Distribution-shift diagnostics: `drift_report(X_reference, X_current)` returns per-feature PSI (with severity from the 0.1/0.25 thresholds), Kolmogorov-Smirnov or chi-square tests and missing-share changes; `classifier_two_sample_test` trains a domain classifier and reports its out-of-sample AUC, a Mann-Whitney p-value and, when the estimator exposes them, top feature importances. Both accept a fitted model to drop its ID/group columns
- Nested cross-fitting in `OOSPipeline` (`nested="auto"` default, `True`, `False`): target-dependent transformer steps (e.g. `TargetEncoder`) are refitted per outer fold on the other folds, with inner cross-fitting producing the training features of downstream steps and of the final fold model, so no model on a training row's prediction path has seen its fold's targets. Unseen IDs keep the general chain. `nested=True` also nests undetectable `y`-optional supervised steps (e.g. `SelectKBest`). The per-fold chains (`fold_chains_`, `nested_from_`) persist through `save_model`/`load_model`; pipelines saved earlier still load

### Fixed

- Fold models trained on splits missing a rare class no longer crash `fit()` metrics or misalign `predict_proba` columns — probabilities are aligned to the full class set (zero-filled for classes the fold model never saw)
- Per-sample fit params (e.g. `sample_weight`) are now sliced per fold instead of passed full-length (previously raised a shape error)
- `cv_results_` is now accessible on `OOSCalibratedClassifier` and `OOSConformalRegressor` (and therefore on `OOSPipeline` with those as final steps)
- `calibration_method="auto"` now selects the method by cross-validated Brier score instead of in-sample Brier (which nearly always over-selected isotonic)
- `OOSTransformer` no longer crashes on sparse transformer output (e.g. `OneHotEncoder` default `sparse_output=True`); sparse outputs are densified
- `random_state` is now respected for group-aware splits (`StratifiedGroupKFold` always; `GroupKFold` on scikit-learn >= 1.6)
- `OOSTransformer.transform` (and therefore `OOSPipeline.predict`) now drops `group_col` like `fit` does; previously any transformer or pipeline fitted with `group_col` failed at predict time
- The conformal residual predictor (`normalize=True`, `mondrian="difficulty"`) now reuses the point model's resolved folds and `group_col`: `cv="loo"` no longer crashes, and the group column is no longer used as a feature (string groups crashed) or split across folds
- Refitting an estimator clears fitted state from the previous fit (e.g. a stale residual predictor reused by `mondrian="difficulty"`, `best_calibration_method_`, PU backend models after switching `method`)
- `save_model`/`load_model` preserve `group_col` (loaded models previously failed on data containing the group column) and non-string ID types such as datetimes (previously stored as strings, so every training row of a loaded model was silently routed to the general model, i.e. scored in-sample); stale residual-predictor directories are removed when re-saving
- Fold metrics use the fitted class set: `log_loss` no longer fails on folds missing a class, multiclass folds holding two labels are no longer scored as binary (which could invert `roc_auc`), and binary `f1`/`precision`/`recall` work with non-integer labels
- Saved models record the kind of their training IDs; loaded models with tuple IDs no longer mistake them for numeric IDs (which made `predict` reject the training IDs under `strict=True`)

### Changed

- The ID→fold map is persisted as compressed npz arrays (`id_map.npz`) instead of being inlined into `metadata.json`; loading models saved with <= 1.0.0 still works
- Eliminated redundant full-array copies of DataFrame inputs during fit/predict/transform (~2x lower peak memory for wide mixed-dtype frames)
- `load_model` docstring documents the `joblib.load` trust model
- CI now runs mypy and tests Python 3.10 and 3.13
- **Behavior change:** new `strict=True` parameter on every wrapper, `OOSPipeline` and `predict_oos`. `fit` raises a `ValueError` when a custom CV splitter breaks out-of-sample routing (rows never held out, e.g. `TimeSeriesSplit`, or duplicate IDs split across folds) and when `scoring` names an unknown metric (previously skipped silently). `strict=False` downgrades both to a `UserWarning`
- **Behavior change:** prediction IDs whose type cannot match the training IDs (e.g. string IDs for a model trained on integer IDs) raise a `ValueError` under `strict=True` instead of silently routing every row to the general model (in-sample for training rows); checked by all wrappers, PU backends, `SHAPWrapper.shap_values` and loaded models. Training IDs that mix types (e.g. int and str) are rejected at `fit` with a clear message instead of an internal `TypeError`
- **Behavior change:** `OOSPipeline` cross-fits transformer steps that require the target (e.g. `TargetEncoder`) in a nested way by default, so they no longer leak held-out targets into the final model's training features (second-order leakage). Where nesting is not available (`nested=False`, an `OOSCalibratedClassifier`/`OOSConformalRegressor` final step, or a splitter that does not hold every row out exactly once) such steps raise under `strict=True` and warn with `strict=False`
- `OOSPipeline` no longer mutates the step objects passed in `steps`; the final OOS wrapper is cloned before its fold configuration is applied
- `calibration_cv=<int>`: a fold smaller than the sub-fold count is calibrated on the other folds' OOS data instead of on its own rows (previously in-sample)
- `scoring` documentation now matches the implementation: dict values are metric names or metric functions `f(y_true, y_pred)`; sklearn scorer objects (which take `(estimator, X, y)` and previously failed with a per-fold warning) raise a clear `TypeError`
- `OOSPUClassifier.prior_ci_` bootstrap samples are floored at the labeled fraction, like the point estimate `prior_` (the CI lower edge could fall below `mean(s)`, an impossible prior)
- CV+ intervals select order statistics with an in-place partition (about 2x faster, lower peak memory, identical output)
- pre-commit runs ruff and ruff-format, matching CI (black/isort hooks conflicted with `ruff format`)
- **Behavior change:** conformal margins are infinite when a calibration set has fewer than `1/alpha - 1` residuals (previously capped at the largest residual, which silently voided the finite-sample coverage guarantee); `fit` warns when this happens. CV+ endpoints become `-inf`/`+inf` in the same situation
- Calibration and conformal parameters (`calibration_cv`, `hybrid_cv_cal`, `conformal_cv`, `alpha`) are validated in `fit` instead of `__init__` (sklearn convention; `set_params` no longer bypasses validation, bools are rejected)
- **Behavior change:** conformal margins are the exact conformal order statistic (the `ceil((n+1)(1-alpha))`-th smallest nonconformity score) instead of `np.quantile` linear interpolation at level `k/n`, which landed between the k-th and (k+1)-th scores. The coverage guarantee is unchanged; intervals are equal or slightly narrower (all `conformal_cv` modes, Mondrian cells and multi-alpha, and the CQR margins and conformal-classifier thresholds via the shared `conformal_quantile` helper)
- **Behavior change:** `feature_names_in_` is only set when every feature column name is a string, following scikit-learn. Previously numpy input (and DataFrames with integer column labels) recorded positional labels such as `[1, 2]` as feature names; such models now have no `feature_names_in_`, `get_feature_names_out` returns scikit-learn style generated names (`x0`, `x1`, ...) for them, and `SHAPWrapper.feature_names` is `None`. Applies to all wrappers and to loaded models
- Venn-ABERS intervals (`calibration_method="venn-abers"`, `predict_proba_interval`, PU Venn-ABERS) no longer refit two isotonic regressions per unique test score: the values are read off convex hulls of the calibration data's cumulative sum diagram with vectorized binary searches, O(n log n + U log² n) instead of O(U · n log n). 20k calibration rows × 20k test scores: about 90 s → 0.15 s, same output (pinned against the refitting definition, including ties); the slow-path warning above 10k unique scores is gone

## 1.0.0 (2026-04-01)

First stable release. Complete rewrite from v0.0.1.

### Core

- `OOSClassifier` / `OOSRegressor` — K-fold OOS wrappers with full sklearn protocol (BaseEstimator, ClassifierMixin/RegressorMixin, get_params/set_params, clone, GridSearchCV)
- `OOSModel` — factory that auto-detects classifier vs regressor
- `OOSTransformer` — OOS-safe feature preprocessing (e.g., target encoding, scaling)
- `OOSPipeline` — chain transformers + estimator with guaranteed identical fold assignments via pre-computed splits
- `predict_oos` — one-shot OOS predictions without keeping the fitted model
- `save_model` / `load_model` — persistence to local filesystem

### Calibration

- `OOSCalibratedClassifier` — probability calibration with cross-calibration (no leakage)
- Methods: `platt` (default), `beta`, `isotonic`, `temperature`, `auto` (picks best by Brier score)
- Strategies: `calibration_cv="cross"` (default), `int` for CV sub-folds, `"hybrid"` for blended
- Multiclass support via one-vs-rest calibration with probability renormalization

### Conformal Prediction

- `OOSConformalRegressor` — distribution-free prediction intervals with finite-sample coverage guarantees
- `normalize=True` — adaptive-width intervals via OOS residual prediction (ExtraTrees by default)
- `symmetric=False` — independent upper/lower interval scaling for skewed errors
- Strategies: `conformal_cv="cross"` (default), `int` for CV sub-folds, `"hybrid"` for weighted pooling
- `coverage()` and `interval_width()` for evaluation

### Explainability

- `SHAPWrapper` — fold-aware SHAP explanations (each sample explained by the model that held it out)
- Supports TreeExplainer and KernelExplainer with automatic detection
- Works with XGBoost, LightGBM, CatBoost, RandomForest

### Data Handling

- `group_col` parameter — group-aware fold splitting for panel/longitudinal data using GroupKFold or StratifiedGroupKFold
- `stratified=True` default for classifiers (StratifiedKFold for binary/multiclass)
- DataFrame preservation through training and prediction (feature names maintained)
- Multi-output support via `MultiOutputClassifier` composition

### Metrics

- `scoring` parameter matching `sklearn.model_selection.cross_validate` interface
- Default metrics: accuracy/balanced_accuracy/f1/precision/recall (classification), r2/MSE/MAE (regression)
- Custom metrics via string, list, dict, or callable
- Per-fold and overall metrics in `cv_results_`

### Breaking Changes from v0.0.1

- `HoldoutModel` renamed to `OOSClassifier` / `OOSRegressor`
- `model` parameter renamed to `estimator` (sklearn convention)
- `custom_metrics` replaced by `scoring` (sklearn scorer API)
- `k` / `k_splits` removed (use `cv`)
- `update()` / `partial_fit()` removed
- S3 and ONNX support removed
- Training data caching removed (reduced memory footprint)
