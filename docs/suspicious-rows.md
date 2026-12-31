# Suspicious rows

`suspicious_rows` ranks rows by how strongly their label disagrees with a model that never saw them. Use it to find likely label errors and outliers in the training data.

```python
from outofsample import OOSClassifier, suspicious_rows

# scikit-learn digits (1797 rows), 90 labels replaced by another digit
model = OOSClassifier(RandomForestClassifier(random_state=0), id_col="id", cv=5, random_state=0)
model.fit(X, y)
table = suspicious_rows(model, X, y)
table.head(4)
#       id  given_label  suggested_label  score  p_value  flagged
# 107  107            2                1    1.0    0.023     True
# 118  118            4                7    1.0    0.021     True
# 124  124            6                4    1.0    0.023     True
# 175  175            4                3    1.0    0.021     True
```

In this example 100 rows are flagged. 87 of them have a replaced label, which is 87 of the 90 replaced labels. 85 of the first 90 lines are replaced labels, and `suggested_label` is the original digit for all 90. Digits is an easy dataset; see "What to expect" for others.

The table has one line per row of `X`, most suspicious first. The index is the row position in `X`.

| Column | Classification | Regression |
|---|---|---|
| `id` | ID of the row | same |
| `given_label` | label in `y` | target value in `y` |
| `suggested_label` | most probable class among the classes the model is confident about | out-of-sample prediction |
| `score` | one minus the out-of-sample probability of the given label (`score="margin"`: largest other probability minus that probability) | absolute out-of-sample residual, divided by the local difficulty |
| `p_value` | share of rows with the same given label that are at least as suspicious | share of all rows that are at least as suspicious |
| `flagged` | likely label error by the confident-learning rule | not present |

## Why the scores must be out-of-sample

A model that trained on a row has learnt its label, right or wrong. A random forest gives its own training labels a probability near 1, so in-sample scores find nothing. Every score here comes from a model that did not see the row: the fold model that held the row out for training rows, the general model for rows with unknown IDs.

The function takes any fitted wrapper with `predict_proba` (`OOSClassifier`, `OOSCalibratedClassifier`, `OOSConformalClassifier`, `OOSStackingClassifier`, `OOSPipeline`, `OOSSearch`, `OOSRepeated`) or any regressor wrapper. It only calls the public prediction methods, so `group_col`, repeated IDs and loaded models work as they do for prediction.

## Method

Classification follows confident learning (Northcutt, Jiang and Chuang, 2021, [arXiv:1911.00068](https://arxiv.org/abs/1911.00068)):

1. The threshold of a class is the mean out-of-sample probability of that class over the rows labelled with it. A class that the model predicts with low probabilities gets a low threshold.
2. A row is confidently of a class when its probability reaches the threshold of that class. If several classes qualify, the most probable one counts.
3. Among the confident rows with a given label, the share that is confidently of another class estimates the share of wrong labels in that class.
4. That share of the rows with the label is flagged, starting with the lowest probability of the given label. A row whose given label is the most probable class is never flagged.

Step 4 is "prune by class" in the paper. With the default score, the flagged rows of a class are the top of that class's ranking, apart from rows whose given label is still the most probable class.

The rank uses the plain probability of the given label, not the class-adjusted one. The measurements below decided that.

`p_value` is a conformal p-value. If a row is exchangeable with the rows it is compared with, a value of at most `p` has a probability of at most `p`. In the study, 2 to 3% of the rows with a correct label had a value of 0.05 or less. Two limits follow from the definition: the value cannot be smaller than one over the number of compared rows, and wrong labels in the same class hide each other. Use it to read the rank. Do not use it to count errors.

## How the defaults were chosen

`benchmarks/suspicious_rows_classification.py` corrupts the labels of 11 public datasets, computes out-of-sample probabilities with `OOSClassifier` (5 folds) for logistic regression, a random forest and gradient boosting, and compares rank scores and flag rules with the known corrupted rows. 792 runs, at most 8000 rows per dataset, 3 seeds.

Three kinds of corruption:

- `uniform`: each row gets another class at random with the given probability.
- `pair`: half of the classes lose twice the given share of rows to one fixed other class. The other classes stay clean.
- `hard`: rows where a model trained on the original labels is unsure get that model's second choice. The errors follow the features.

Five datasets (digits, spambase, adult, satimage, covtype) were used to choose the defaults. The numbers in this page come from the other six (letter, phoneme, magic, bank-marketing, breast_cancer, credit-g).

Decisions, taken on the five development datasets:

- **Rank score.** Mean average precision, `self_confidence` against `margin`: 0.82 and 0.75 (`uniform`), 0.53 and 0.54 (`pair`), 0.54 and 0.54 (`hard`). Class-adjusted margins (0.63, 0.53, 0.51) and ranks within the class (0.63, 0.38, 0.48) were worse. `self_confidence` is the default, `margin` is an option.
- **Flag rule.** Two rules were compared by the mean F1 of the flagged set. Flagging every row that is confidently of another class is more precise (0.58 against 0.55) and finds fewer of the wrong labels (0.59 against 0.71); F1 0.54. The rule above has F1 0.56 and is better or equal in six of eight settings (worse at 2% `uniform` and at 20% `pair`, by 0.01 or less). It gives the same flags as cleanlab's `prune_by_class` up to ties (same F1 to three digits); cleanlab's default `prune_by_noise_rate` also has F1 0.56.
- **Suggested label.** The confident class equals the true label of a corrupted row as often as the most probable class does (0.87 for both with `uniform`), and more often with `pair` (0.72 against 0.69).

## What to expect

Means over the six report datasets and three models. "Top-k precision" is the share of corrupted rows among the first k lines of the table, where k is the number of corrupted rows.

| Corruption | Share of rows | Top-k precision | Flag precision | Flag recall | Flags per wrong label |
|---|---|---|---|---|---|
| uniform | 2% | 0.52 | 0.30 | 0.79 | 4.74 |
| uniform | 5% | 0.63 | 0.45 | 0.77 | 2.22 |
| uniform | 10% | 0.68 | 0.55 | 0.78 | 1.59 |
| uniform | 20% | 0.73 | 0.66 | 0.76 | 1.19 |
| pair | 5% | 0.54 | 0.44 | 0.74 | 2.47 |
| pair | 20% | 0.32 | 0.46 | 0.44 | 0.92 |
| hard | 5% | 0.32 | 0.37 | 0.31 | 1.52 |
| hard | 20% | 0.66 | 0.74 | 0.40 | 0.58 |

The result depends on the data more than on anything else. With 5% `uniform` corruption:

| Dataset | Top-k precision | Flag precision | Flag recall |
|---|---|---|---|
| breast_cancer | 0.83 | 0.78 | 0.87 |
| letter | 0.85 | 0.62 | 0.94 |
| bank-marketing | 0.71 | 0.48 | 0.79 |
| phoneme | 0.56 | 0.34 | 0.73 |
| magic | 0.50 | 0.31 | 0.76 |
| credit-g | 0.33 | 0.16 | 0.56 |

"Precision" counts a flagged row as wrong when the study did not corrupt it. The original labels of these datasets are not checked, so some of those rows may be real errors.

## Regression

The score is the absolute out-of-sample residual divided by the local difficulty. The difficulty of a row is the out-of-sample prediction of the absolute residual: a copy of the wrapper is fitted on the absolute residuals of the rows passed in, so the difficulty of a row never depends on its own residual. A difficulty below the median counts as the median. A row in an easy region is judged like a typical row, and a row in a hard region is judged more mildly. `suggested_label` is the out-of-sample prediction, and `p_value` is the share of all rows that are at least as suspicious. There is no `flagged` column, because nothing in the data says where an unusual target becomes a wrong one.

`scale=True` costs as much as fitting the model once more. `scale=False` ranks by the absolute residual.

`benchmarks/suspicious_rows_regression.py` corrupts 1 to 10% of the targets of nine datasets (486 runs: ridge, random forest and gradient boosting, 3 seeds). Kinds of corruption: `swap` (the value of another row), `shift1` and `shift3` (plus or minus 1 or 3 standard deviations of the target) and `scale` (ten times the value). california, kin8nm, diabetes and a synthetic set with a noise level that depends on the features were used for the decisions; cpu_act, abalone, wine_quality, bike and a synthetic set with constant noise give the numbers below.

Decisions, by top-k precision on the development datasets:

- **Scaling.** 0.51 with scaling and the median floor, 0.47 for the absolute residual. Scaling was better on all four datasets.
- **Floor.** Without a floor, scaling was worse than no scaling (0.45): small predicted difficulties are mostly estimation noise and put harmless rows at the top. Floors at the lower quartile, the median, the upper quartile and the mean gave 0.50, 0.51, 0.50 and 0.51. The median is used because it needs no tuning and the result does not depend on the exact choice.

Top-k precision on the report datasets:

| Corruption | Share of rows | Absolute residual | Scaled (default) |
|---|---|---|---|
| swap | 1% | 0.18 | 0.23 |
| swap | 5% | 0.30 | 0.34 |
| swap | 10% | 0.38 | 0.41 |
| shift1 | 5% | 0.43 | 0.51 |
| shift3 | 5% | 0.89 | 0.88 |
| scale | 5% | 0.88 | 0.91 |

| Dataset | Absolute residual | Scaled (default) |
|---|---|---|
| cpu_act | 0.66 | 0.72 |
| bike | 0.54 | 0.59 |
| synthetic, constant noise | 0.52 | 0.57 |
| abalone | 0.42 | 0.46 |
| wine_quality | 0.41 | 0.40 |

Scaling was better in 63% of all runs and worse in 23%. It does not help with gross errors (`shift3`), which the plain residual already finds. 2.5% of the rows that were not corrupted had a `p_value` of 0.05 or less.

Limits for regression:

- Most `swap` errors cannot be found by any method: the value of another row is often a plausible value. Small errors (`shift1`) are found half of the time at best.
- A target that is unusual but correct ranks as high as a wrong one.
- **Cost of `scale=True`.** The difficulty model is a copy of the whole wrapper, so the call takes as long as `fit`. With `OOSRepeated` that is `n_repeats` times the fit of one wrapper, and with `OOSSearch` the search runs again. Use `scale=False` if that is too long; classification needs no extra fit.
- The difficulty model is fitted on the rows passed in. With few rows it is poor; use `scale=False` then. With `random_state=None` on the wrapper its folds change from call to call, and so does the order of close rows.
- Corrupted targets also distort the model that scores the other rows. A few very large errors can hide smaller ones.

## Where it does not work

- **A weak model.** The function cannot tell a wrong label from a row the model cannot predict. On credit-g five of six flagged rows were not corrupted. Check `cv_results_` first.
- **Few errors.** With 2% corrupted labels, seven of ten flagged rows were not corrupted, and there were almost five flags per wrong label. The number of flagged rows does not estimate the number of wrong labels.
- **Errors that follow the features.** If two classes are confused on the same kind of row, the model learns the confusion and agrees with the label. The `hard` setting finds 31 to 40% of the corrupted rows. Confident learning assumes that the error depends on the class only.
- **One class that loses many rows to another.** At 20% `pair` corruption (40% of the rows of the affected classes) the top of the table holds more clean rows than corrupted ones.
- **In-sample scores.** Rows with IDs unknown to the model are scored by the general model. That is out-of-sample only if the model was not trained on them. The function warns when there are such rows; check with `routing_report`.
- **Rows without an out-of-sample score.** With time-based splits the first block of rows has no model trained without it. These rows are never scored in-sample. They take no part in thresholds, p-values and flags, come last with a missing `score`, and are counted in a warning and in `table.attrs["n_unscored"]`.
- **Not supported.** Multi-output and multilabel targets, classifiers without `predict_proba` (wrap them in `OOSCalibratedClassifier`), and `OOSPUClassifier`, where an unlabeled row is not a row with a negative label.
- **Probabilities of different fold models are compared with each other.** This is the usual practice for cross-validated label checks and was the setting of the study, but an unstable model adds noise to the rank.
