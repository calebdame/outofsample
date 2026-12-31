# Leak check

`leak_check` looks for target leakage in the evaluation of a model, in one
call. It returns a report with findings; each finding has a severity, the
evidence and an advice.

```python
from outofsample import leak_check

report = leak_check(estimator, X, y, id_col="id", group_col="patient", time_col="visit_date")
print(report)                 # short text
report.findings               # list of LeakFinding (check, severity, proven, summary, advice,
                              # effect, effect_low, p_value, evidence)
report.to_frame()             # one row per finding
report.scores                 # metric, evaluated, honest, claimed
report.passed, report.skipped, report.details
```

## What is under test

- **A scikit-learn estimator.** The evaluation under test is K-fold
  cross-validation on random rows, what `cross_val_score` does. The report says
  what such an evaluation gets wrong for this data. `id_col`, `group_col` and
  `time_col` name the structure you know about; these columns are not features.
- **An outofsample wrapper**, fitted or not (an unfitted one is cloned and
  fitted). The evaluation under test is that of the wrapper's own folds. `X`
  and `y` must be its training data. `group_col` may name a column the wrapper
  does not know, to test a grouping.

Supported wrappers: `OOSClassifier`, `OOSRegressor`, `OOSPipeline`, the
calibrated and conformal wrappers (their base estimator is refitted for the
measured effects) and the stacking wrappers (facts only). `OOSTransformer`
and `OOSPUClassifier` have no score against `y` and raise.

## Checks

| Check | Kind | What it reports |
|---|---|---|
| `routing` | fact | Rows of a fitted wrapper that no fold model holds out. They are scored by the general model, which was trained on them. Typical causes: IDs that changed type or format, a splitter such as `TimeSeriesSplit` |
| `pipeline` | fact | A pipeline saved by outofsample 1.1.0 or earlier with a step that uses the target and was fitted outside the folds of the final model. Current pipelines fit every step inside each fold and pass |
| `target_encoding` | fact | A numeric column that equals, for every level, the mean of the target (levels read from the column itself), scikit-learn's `TargetEncoder` or an m-estimate (levels read from another column of `X`) |
| `target_proxy` | fact / suspicious | Fact: a column is the target itself (equal, recoded one to one, or rescaled). Suspicious: a single column that alone predicts the target almost perfectly (skill of 0.98 or more) or strongly (0.90 or more), and beats the other columns |
| `id_columns` | suspicious | A column that looks like an ID (nearly all values distinct; a counter, a string or an ID-like name) and predicts the target. Medium severity for a feature, low for the ID column itself |
| `ids`, `groups` | suspicious | Rows that share an ID or a group in different folds, and the measured inflation. Without `group_col`, up to two feature columns that look like a group key are tested the same way (at least 20 repeating values, none in more than 1% of the rows; strings, or integers with a name such as `patient_nbr`, `customer_id`); such a finding is medium at most |
| `duplicates` | suspicious | Exact copies of a row in different folds, and the measured inflation |
| `near_duplicates` | suspicious | Rows much closer to another row than the density around them allows, in different folds, and the measured inflation |
| `time` | suspicious | Random folds that score higher than folds of whole time blocks: rows close in time resemble each other |
| `score_gap` | suspicious | A `claimed_score` from your own evaluation that is above the honest score |

A fitted wrapper with repeated IDs that a custom splitter put into different
folds is reported as a fact under `ids`.

## How sure: severity, `alpha` and `tolerance`

Two named settings decide every severity.

- `alpha` (default 0.01) is the error rate of every statistical claim.
- `tolerance` (default 0.01) is the smallest score inflation worth acting on,
  in units of the score.

| Severity | Meaning |
|---|---|
| high | The score is inflated by more than `tolerance`, with error rate `alpha`. For `target_proxy`: the column is near-perfect and beats the other columns by more than `tolerance`, with error rate `alpha` |
| medium | The score is inflated at all, with error rate `alpha`, and the estimate reaches `tolerance`. Also: facts whose effect cannot be separated or measured, ID-like features with signal, strong but not near-perfect proxy columns |
| low | The structure is there, an effect on the score is not shown |

Findings that are not facts say "Suspicious". A score difference shows that
the evaluation depends on the structure. It does not prove how the model will
be used: copies of rows may be normal for your data, and a model that never
predicts the future is not hurt by time order.

### The measured effect

To decide whether a structure inflates the score (repeated IDs, groups,
copies, near-copies, time blocks), the estimator is cross-validated

1. once with folds that keep the units of the structure together, and
2. `n_permutations` times (default 5) with folds built the same way after the
   unit labels were shuffled over the rows. For copies and near-copies in
   data with repeated IDs or groups, the reference is folds of whole IDs and
   groups instead, so the finding is what the copies add beyond them.

If the units carry no information, run 1 is one more draw from the
distribution of the runs 2. With `c` scores of kind 1 and `R` reference
scores (mean `m`, standard deviation `s`), `(m - mean) / (s * sqrt(1/c + 1/R))`
then follows a t distribution with `R - 1` degrees of freedom, for scores
that are about normal across random folds. The finding reports the inflation
`m - mean`, its lower confidence bound and the p-value.

The test takes two looks. The first uses one score against `n_permutations`
reference scores. If it shows a material inflation, or an estimate below
`tolerance`, it decides. Otherwise three scores against three times as many
reference scores decide. All p-values are doubled for the two looks, so the
error rate stays at `alpha`.

Units smaller than 5% of a fold share one set of reference runs (random
folds of single rows); larger units get their own. Structures that touch
less than `tolerance` of the rows are not tested: they cannot move a score
that averages over rows by `tolerance`.

Cost: `cv` fits for the evaluation under test, `cv * n_permutations` fits
for the first structure that needs a reference and `cv` fits for each
further one; a second look adds `2 * cv * (n_permutations + 1)` fits. Data
without such structure needs only the first `cv` fits. `n_jobs` fits the
folds in threads.

### The other tests

- **Exact copies.** Copies are tested when at least a quarter of the rows
  are distinct. Below that, repeats are how the data looks (few distinct
  values) and the check is not run. Copies are reported only when keeping
  them together lowers the score; otherwise their number is in
  `report.details`. The evidence also holds a bound for chance: two
  rows are equal at most as often as they are equal in any single column;
  that rate, measured on the rows without a copy, bounds the expected number
  of equal pairs (`evidence["chance"]`).
- **Near-copies.** For points spread evenly in `D` dimensions, the ratio of
  the distances to the nearest and to the 5th nearest neighbour, to the power
  `D`, is the smallest of 4 uniform numbers. `D` is estimated per row from
  neighbours 5 to 20 (Levina and Bickel, 2004), which does not use the
  nearest one. Rows are flagged with the Benjamini-Hochberg procedure at
  `alpha`. This is a screen. Its error rate holds for continuous features; on
  real data with rounded or sparse columns it flags more rows. Flagged rows
  are reported only when keeping them together lowers the score.
- **Single columns.** The models of single columns hold out whole IDs and
  groups and the copies found before, so that a column cannot score by
  recognising a copy of a row. Each column gets a cross-fitted model of its own (a
  small tree; target means per level for categories). Its skill is 0 at
  chance and 1 when perfect: Gini (2 AUC - 1) for two classes, accuracy above
  the majority class for more, R2 for regression. A proxy finding needs the
  column to beat the other columns: the better of your estimator on all of
  them and the best other single column (bootstrap over rows).
- **ID-like columns.** A coarse tree is fitted on three fifths of the rows
  and tested on the rest (Mann-Whitney for classes, Spearman for regression,
  Bonferroni over the candidates), and must reach a skill of 0.15 there. A
  test on cross-fitted predictions of all rows would be more sensitive, but
  it is too confident: on noise it fired 2 to 4 times as often as `alpha`.
- **Target encodings** are arithmetic identities, not statistics. With the
  raw column in `X` the encoding is refitted inside the folds, which measures
  the effect. Without it, only the score without the column can be measured;
  that bounds the effect from above, so the finding is medium at most.
- **Claimed score.** `claimed_score` must come from the same rows. An honest
  evaluation of the same rows differs from this one only by the choice of
  folds, so the gap is compared with the spread of the honest score across
  random folds (t distribution, as above). For wrappers that cannot be
  refitted, the bootstrap standard deviation of the score is used.

## Evaluation on public data

`benchmarks/leak_check_study.py` runs `leak_check` with the default settings
on 41 public datasets (5 from scikit-learn, 36 from OpenML; 31 for
classification, 10 for regression; at most 2,000 rows each). Numbers from
2026-12-30, scikit-learn 1.10. A run on unchanged data takes 2.4 s in the
median (one thread).

**Unchanged data** (123 runs: a linear model, a random forest and gradient
boosting per dataset).

| Datasets | Runs | With a high finding | With a medium finding |
|---|---|---|---|
| 36 without repeated records or a known leaked column | 108 | 0 | 0 |
| wine-quality (red and white), kc1, ilpd: contain repeated records | 12 | 6 | 2 |
| titanic: contains `boat` (filled in after the outcome) and `name` | 3 | 0 | 3 |

The findings on the five datasets in the last two rows are correct. The four
with repeated records have exact copies of rows in different folds, and the
tree models score higher because of them (0.02 to 0.08; the linear models do
not, and get no finding). Repeated records can also be legitimate: two wines with the same
measurements, for example. The finding says that the score is higher because of the copies, not that
they are wrong. Look at some of them:

- One record is stored several times: remove the copies, or give them one ID or
  group.
- Different cases have equal values, and new data will repeat old rows in the
  same way: keep them. The score is right for such data.
- Different cases, but new data will not repeat old rows: use the honest score
  of the report.

`boat` alone predicts survival with a skill of
0.94 where all other columns reach 0.68 to 0.74, and `name` is an ID-like feature
with signal.

The strongest honest single column in these datasets has a skill of 0.97
(`odor` in mushroom; the other columns reach 1.0, so no finding).

**Random structure** (82 runs: the same data with a random ID column whose
values repeat, a random group column and a random time column). The ID and
group columns are reported with low severity ("no effect on the score
shown") in every run, as they should be. One run of 82 has a false medium
finding (`time` on letter, inflation 0.012). None is high.

**Reference test.** For 11 datasets and two models, 40 scores each for
random folds and for folds of random units (3 rows, 2% and 10% of the
rows) were drawn, and the two-look test was replayed 44,000 times per
setting on units without meaning. It claimed an inflation in 0.4% to 0.6%
of the trials (`alpha` is 1%), gave medium severity in 0.02% to 0.11% and
high severity in at most 0.03%.

**Planted leaks** (451 runs: 11 kinds of leak in each dataset, random
forest). Not every planted leak moves the score: copies of rows change
nothing for a model that is already near the ceiling. A plant counts as
material when it raises the score by at least 0.03, measured with knowledge
of the plant (folds that keep the planted units together, or the data
without the planted column).

| Planted leak | Material | Found high | Found medium | Not found |
|---|---|---|---|---|
| Exact copies of 30% of the rows | 25 | 25 | 0 | 0 |
| Near-copies of 30% of the rows (noise of 0.1% of a standard deviation) | 22 | 22 | 0 | 0 |
| Three similar rows per ID, `id_col` given | 30 | 30 | 0 | 0 |
| Three similar rows per group, `group_col` given | 30 | 30 | 0 | 0 |
| Periods with their own target level and a clock feature, `time_col` given | 38 | 36 | 1 | 1 |
| Column that is the target with 0.3% errors | 28 | 28 | 0 | 0 |
| Record number as a feature in data sorted by the target | 8 | 0 | 7 | 1 |
| Mean target encoding on all rows, raw column dropped | 12 | 0 | 12 | 0 |
| scikit-learn `TargetEncoder` on all rows, raw column kept | 12 | 12 | 0 | 0 |
| Fitted wrapper with `TimeSeriesSplit` (a fifth of the rows never held out) | 41 | 27 | 14 | 0 |
| Claimed score 0.05 above the evaluated one | 41 | 36 | 4 | 1 |
| All | 287 | 246 | 38 | 3 |

284 of 287 material leaks are found (99%). The three misses are on small
datasets (diabetes, 442 rows: the record number and the claimed score;
vehicle, 846 rows: time), where 0.04 to 0.06 is within what the choice of
folds explains. ID-like
features and encodings without the raw column are medium by design.

Of the 164 plants that are not material, 42 are reported high (the score
moved by less than 0.03 but more than `tolerance`, or the encoding is a
proven fact), 41 medium, 54 low and 27 not at all.

Reproduce: `python benchmarks/leak_check_study.py OUT_DIR 6`, then
`python benchmarks/leak_check_study.py OUT_DIR --summary`.

## Limits

- Preprocessing that used the target on all rows before the call (feature
  selection, smoothed target encoding without the raw column, resampling such
  as SMOTE before the split) is not visible in `X`. Pass the raw data and put
  the steps into a scikit-learn `Pipeline` or an `OOSPipeline`; or pass your
  own result as `claimed_score`.
- Tuning on the evaluation folds is not checked.
- Two columns that give the target only together are not found by
  `target_proxy` (single columns only).
- Near-copies are searched among numeric columns and categorical columns of
  up to 20 levels, on a random sample of 20,000 distinct rows at most, and in
  groups of up to 5 rows. Larger groups of similar rows need `group_col`.
- The time check uses folds of whole time blocks, which also train on later
  blocks. It shows that time matters. After a finding, `report.scores`
  also holds `time_folds`, the score of `TimeFolds` (each row scored by a
  model trained on earlier rows only).
- A leak that does not change the score (a model that is already at the
  ceiling, or one that cannot memorise rows, such as a linear model on
  copied rows) is reported with low severity or not at all.
- Refits use the base estimator without `sample_weight` or other fit
  parameters. For calibrated and conformal wrappers the effects are measured
  on the base estimator's scores.
- The reference test assumes scores that are about normal across random
  folds. With the default `n_permutations=5`, an inflation must exceed
  `tolerance` by about 1.9 standard deviations of the score across random
  folds to be high (second look). For a small dataset and an unstable model
  that can be 0.05 or more. More `n_permutations` make smaller effects
  visible.
- A group key among the features is recognised by its form only (strings,
  or integers with a name such as `patient_nbr`); name the column with
  `group_col` to be sure.
