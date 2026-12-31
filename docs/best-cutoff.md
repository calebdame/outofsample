# Best cutoff

`OOSThresholdClassifier` chooses the decision cutoff of a binary classifier from out-of-sample scores and reports what that cutoff is worth on new data.

```python
from outofsample import OOSThresholdClassifier

# OpenML bank-marketing, 5000 training rows, 12% positives
model = OOSThresholdClassifier(
    HistGradientBoostingClassifier(random_state=0), scoring="f1", id_col="id", cv=5, random_state=0
).fit(X, y)

model.best_threshold_            # 0.25: predict() returns the positive class from this score on
model.best_score_                # 0.568: F1 with the cutoff of every fold chosen on the other folds
model.optimistic_score_          # 0.576: F1 at the cutoff on the scores it was chosen on
model.best_score_interval_       # (0.516, 0.606): 95% interval for F1 on new data
model.best_threshold_interval_   # (0.148, 0.343): spread of the cutoff under resampling
model.predict(X_new)             # F1 0.590 on 40 211 new rows; 0.503 with the cutoff 0.5
```

## What it does

1. An `OOSClassifier` is fitted. Every training row gets a score from the fold model that held it out.
2. Every way to cut these scores is a candidate. For each one the confusion counts give the value of `scoring`.
3. The scores are resampled `n_resamples` times (whole IDs and groups at a time). The cutoff is the median of the best cutoffs of the resamples.
4. `best_score_`: every fold is predicted with a cutoff chosen in the same way from the other folds. With `TimeFolds`, from earlier folds only.
5. `best_score_interval_`: every resampled cutoff is scored on the rows that were not drawn into its resample. The interval holds the middle 95% of these values.
6. `predict` applies the cutoff to the scores of the usual routing: fold models for training IDs, the general model for new rows.

`scoring` is `"balanced_accuracy"`, `"f1"`, `"accuracy"`, `"precision"`, `"recall"` or a dict of gains for the outcomes `"tp"`, `"fp"`, `"fn"`, `"tn"`. With gains, the value is the mean gain per row, and costs are negative gains. `constraint=("recall", 0.8)` keeps only cutoffs whose recall on the training scores is at least 0.8.

## Compared with scikit-learn

`TunedThresholdClassifierCV` is the model for names and behaviour.

| | `TunedThresholdClassifierCV` | `OOSThresholdClassifier` |
|---|---|---|
| Names | `scoring`, `response_method`, `thresholds`, `cv`, `best_threshold_`, `best_score_` | `scoring`, `response_method`, `pos_label`, `cv`, `best_threshold_`, `best_score_` |
| Objective | any scorer | five metrics, gains per outcome, one constraint |
| Candidates | 100 values between the smallest and the largest score | every distinct score |
| Cutoff | best mean value over the folds | median of the best cutoffs of the resamples |
| `best_score_` | value at the chosen cutoff on the scores it was chosen on | cutoffs chosen without the fold they score (`optimistic_score_` is the other number) |
| Intervals | none | for the value and for the cutoff |
| Training rows at `predict` | scored by a model that saw them | scored by the fold model that held them out |
| Positive class | set in the scorer | `pos_label` |

Not taken over: any scorer as objective, a fixed list of `thresholds`, `cv="prefit"`.

## How the defaults were chosen

`benchmarks/cutoff_study.py` draws 1080 training samples (500, 2000 and 5000 rows; logistic regression and gradient boosting) from six public datasets, runs the search on the out-of-sample scores, and scores the result on up to 20 000 rows that were not used, with the general model. adult, magic and spambase were used for the choices; the numbers below come from bank-marketing, phoneme and covtype (one class against the rest, 6% positives). Targets: F1, balanced accuracy, a cost of 10 for a missed positive and 1 for a false alarm, precision at recall of at least 0.8, and recall at precision of at least 0.8.

**How to pick the cutoff.** "Loss" is the value of the best cutoff of the test set minus the value of the chosen cutoff on the test set.

| Target | Training rows | Median of resampled cutoffs (used) | Best cutoff of the scores | scikit-learn |
|---|---|---|---|---|
| F1 | 500 | 0.012 | 0.014 | 0.013 |
| F1 | 2000 | 0.006 | 0.007 | 0.007 |
| F1 | 5000 | 0.005 | 0.006 | 0.006 |
| balanced accuracy | 500 | 0.007 | 0.008 | 0.009 |
| balanced accuracy | 2000 | 0.003 | 0.004 | 0.004 |
| balanced accuracy | 5000 | 0.002 | 0.002 | 0.003 |

The median of resampled cutoffs lost least in all nine settings of the development datasets and in all nine of the report datasets. The gain is small. How exact ties are broken, and a grid of 100 values instead of every score, made no difference.

**The reported value.** Reported value minus the value on the test set at the chosen cutoff, mean over runs:

| Target | Training rows | `optimistic_score_` | `best_score_` |
|---|---|---|---|
| F1 | 500 | +0.019 | -0.012 |
| F1 | 2000 | +0.007 | -0.006 |
| F1 | 5000 | +0.002 | -0.006 |
| balanced accuracy | 500 | +0.012 | -0.008 |
| balanced accuracy | 2000 | +0.003 | -0.004 |
| balanced accuracy | 5000 | +0.001 | -0.002 |

Choosing and scoring on the same scores is too optimistic for small samples and close to right from 2000 rows on. `best_score_` errs on the careful side, by up to 0.016, partly because the fold models were trained on fewer rows than the general model that scores new rows. It is not closer to the truth than the optimistic number: the mean absolute error is 0.042 against 0.040 at 500 rows and 0.015 against 0.014 at 5000 rows. Read the two numbers as a bracket.

**The interval.** Three ways were tried at the 95% level. Resampling the predictions of step 4 covered the value on the test set in 86% of the runs. Repeating step 4 on every resample covered it in 91%. Scoring every resampled cutoff on the rows left out of its resample covered it in 96% (development datasets) and 98% (report datasets), with intervals about 40% wider than the first way. The last one is used. Coverage by target and sample size was between 0.90 and 1.00.

`best_threshold_interval_` held the best cutoff of the test set in 87 to 89% of the runs, not 95%. It shows how much the cutoff moves under resampling. It is not a confidence interval.

**Number of resamples.** `benchmarks/cutoff_resamples.py` repeats the search with other seeds. The noise from resampling in the interval ends is 4% of the interval width with 200 resamples and 2% with 1000; the cutoff is as good with 200 as with 1000. The search takes time in proportion to rows times resamples times (folds + 1): 0.1 s for 2000 rows, 0.8 s for 20 000 rows and 7.6 s for 100 000 rows with the default of 200 and 5 folds, on one core. Lower `n_resamples` for very large data, or set it to 0 for the best cutoff of the scores without intervals.

The comparisons of this section were run with 200 resamples. The search of the package was then run on the same scores with 1000 resamples, and the tables show those numbers. The losses of the two runs differ by at most 0.0004.

## Limits

- **A constraint holds on the training scores, not on new data.** With `scoring="precision", constraint=("recall", 0.8)` the recall on the test set was 0.81 on average, but below 0.8 in 26 to 42% of the runs. With recall at a precision of at least 0.8 on rare classes, the constraint failed in more than half of the runs. `constraint_score_` reports the constraint metric measured like `best_score_`. If the constraint must hold, ask for more than you need.
- **The scores come from several fold models and one cutoff is applied to all of them**, and later to the general model. This is what the study measured, so the numbers above include its effect.
- **The intervals describe the cutoff search, not the training of the model.** The fold models are not refitted for a resample.
- **Time-based folds.** `best_score_` uses cutoffs from earlier folds only. The cutoff itself and the intervals use all scored rows, so under drift they describe the past. Rows of the first block have no out-of-sample score and take no part in the search (`n_unscored_`); `predict` returns for them what `OOSClassifier` returns.
- **Small samples.** With 500 rows the interval for F1 was 0.28 wide on the rare-class datasets. A cutoff from so little data is not worth much more than the default.
- **Two classes only.** Row weights are passed to the estimator, but the search counts every row once.
- **Large data takes time.** With 1 million rows the resamples take two to three minutes and 0.2 GB of memory. `n_resamples=0` takes seconds and gives no intervals; with that many rows the cutoff hardly differs.
- With `OOSRepeated`, every repeat has its own cutoff, and the labels are a majority vote.
- **No calibration.** The cutoff is on the raw scores of the estimator. It is not a probability to compare with costs unless the estimator is calibrated.
