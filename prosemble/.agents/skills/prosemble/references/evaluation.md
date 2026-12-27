# Evaluation

Contents: [Which split](#which-split) · [Tuning](#tuning) ·
[Few samples](#few-samples) · [Mutation validation](#mutation-validation) ·
[Reading an evaluation](#reading-an-evaluation) ·
[Probabilities](#probabilities) · [Comparing models](#comparing-models) ·
[Repeating a result](#repeating-a-result)

The functions are in `prosemble.core.model_selection` and
`prosemble.core.evaluation`. Each of them trains fresh copies: the model that is
passed in stays unfitted.

## Which split

| The data | Splitter |
| --- | --- |
| Classification | `StratifiedKFold(5)` |
| Few samples, or a result that should not hang on one division | `RepeatedStratifiedKFold(5, 10)` |
| Several rows per patient, device or site | `GroupKFold(5)`, with `groups=` |
| Ordered in time | `TimeSeriesSplit(5)`, rows in order of time |
| Very few samples | `LeaveOneOut()` with `cross_val_predict` |

- `cv=5` gives shuffled folds that ignore the labels, which can leave a fold
  almost without a class.
- `groups=` works only with a splitter that uses groups; `StratifiedKFold` with
  `groups=` is an error, not a silently wrong score.
- Everything learned from data belongs inside the `Pipeline`: scaling,
  imputation, selection of features. Choosing features on all the data first
  lets the test samples take part.

```python
import numpy as np
from prosemble.core.model_selection import (
    GroupKFold, StratifiedKFold, cross_val_score)
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.models import GLVQ

# Simulated: 100 patients with 5 rows each. The rows of a patient resemble each
# other, and the label has nothing to do with the features.
rng = np.random.default_rng(0)
patient = np.repeat(np.arange(100), 5)
y = rng.permutation(np.repeat([0, 1], 50))[patient]
X = rng.normal(size=(100, 10))[patient] + rng.normal(0, 0.3, size=(500, 10))

pipe = Pipeline([("scale", StandardScaler()),
                 ("model", GLVQ(n_prototypes_per_class=10, max_iter=300))])
print("rows divided at random", cross_val_score(pipe, X, y, cv=StratifiedKFold(5)).mean())
print("patients kept together", cross_val_score(pipe, X, y, cv=GroupKFold(5), groups=patient).mean())
```

There is nothing to learn here about a new patient, so the truth is 0.5. The patients
kept together show that; the rows divided at random give a much higher score, because
the model recognises patients it has seen.

## Tuning

`best_score_` belongs to the setting that scored highest on those folds and is too
good. Report the nested score, then search once on all training data for the model
to use. Parameters of a pipeline step are written `step__parameter`.

```python
from prosemble.core.model_selection import (
    GridSearchCV, StratifiedKFold, nested_cross_val_score)
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ

data = load_iris_jax()
X, y = data.input_data, data.labels
pipe = Pipeline([("scale", StandardScaler()), ("model", GLVQ(max_iter=200))])
grid = {"model__n_prototypes_per_class": [1, 2, 3]}

nested = nested_cross_val_score(pipe, grid, X, y, outer_cv=StratifiedKFold(5),
                                inner_cv=StratifiedKFold(3))
print("to report", nested.scores.mean(), nested.scores.std())

search = GridSearchCV(pipe, grid, cv=StratifiedKFold(3)).fit(X, y)
model = search.best_estimator_                 # refitted on all of X, y
print(search.best_params_)
```

`RandomizedSearchCV(pipe, distributions, n_iter=...)` takes distributions such as
`scipy.stats.loguniform(1e-3, 1e-1)`; prefer it for three or more parameters. With
`n_iter=` the nested score uses it too.

Worth searching: `n_prototypes_per_class`, `lr`, `max_iter`; `gamma` for soft-DTW
models; `sigma` where it is a fixed number.

## Few samples

- Repeat the folds. The mean gets better, but the standard deviation over repeated
  folds is not the standard error of the mean, because all repeats use the same
  samples.
- Prefer models with few parameters: `GLVQ` or `GRLVQ` with one prototype per class.
  The matrix of `GMLVQ` has as many entries as the square of the number of features.
- When no sample can be spared for a test part, mutation validation uses all of
  them.

## Mutation validation

Mutation validation uses the whole data set in training and evaluation. It suits data
sets that are too small for cross-validation or a test part, and it needs two fits,
whatever the number of samples. `mutation_validation_score` trains the model on the
labels, and again on labels of which a share φ (`ratio`) was changed. The score is
(1 - 2φ) RMTA + TA - MTA + φ, with three accuracies on the training samples:

| Part | Model trained on | Compared with | Shows |
| --- | --- | --- | --- |
| TA, `training_score` | original labels | original labels | how well the model fits the data |
| RMTA, `robust_mutation_score` | changed labels | original labels | high: it recovers the classes although some labels were wrong |
| MTA, `mutation_score` | changed labels | changed labels | near 1: it memorised the wrong labels; near 1 - φ: it did not |

```python
from prosemble.core.model_selection import (
    StratifiedKFold, cross_val_score, mutation_validation_score)
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ

data = load_iris_jax()
for k in (1, 3, 5):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("model", GLVQ(n_prototypes_per_class=k, max_iter=200))])
    result = mutation_validation_score(pipe, data.input_data, data.labels, ratio=0.2)
    cv = float(cross_val_score(pipe, data.input_data, data.labels,
                               cv=StratifiedKFold(n_splits=5, shuffle=True)).mean())
    print(k, "MV", round(result.score, 3), "TA", round(result.training_score, 3),
          "RMTA", round(result.robust_mutation_score, 3),
          "MTA", round(result.mutation_score, 3), "MV - CV", round(result.score - cv, 3))
```

- **The score.** In the best case the model generalises well and is numerically stable;
  it is then hardly affected by the changed labels and the score is close to 1.
- **With its parts.** Always report the three with the score. A high score with a low
  RMTA means that the second model failed, not that the first is good.
- **Against cross-validation.** MV - CV above 0: the decision boundary is insensitive to
  the changed labels; below 0: it is sensitive to them. The size says how much.
- **Against the number of prototypes.** A rising score means that the goodness of fit
  rises with it. Of models with a similar score, take the one with fewer prototypes.
- It is not an estimate of the accuracy on new data; that comes from cross-validation or
  a test part. Say so when there was no sample to spare for either.
- `distribution='balanced'` (the default) changes labels in proportion to the class
  sizes; for classes of equal size use `'global'` or `'uniform'`. Fix `ratio` and
  `random_seed` before comparing models.
- `result.estimator` is trained on all samples with the original labels: the model to use.

## Reading an evaluation

`evaluate(model, X, y)` returns `matrix` (rows: true class, columns: predicted),
`recall`, `precision`, `f1`, `accuracy`, `balanced_accuracy` and `summary()`.

- Give the recall of every class. With unequal classes report the balanced accuracy
  and pass `scoring='balanced_accuracy'` to the cross-validation and the search.
- `nan` means undefined: a class without samples, or one that was never predicted.
- Put the accuracy of always predicting the largest class next to the result.

## Probabilities

`expected_calibration_error(proba, y)` and `selective_accuracy(proba, y, coverage)`
take `y` as the column of `proba`, `np.searchsorted(model.classes_, y)`. Other labels
give wrong numbers without an error. Compute both on data that were used neither for
`fit` nor for `calibrate`.

Models whose probabilities matter are compared by the log loss (smaller is better). It
punishes certain and wrong answers, which the accuracy does not see.
`scoring="neg_log_loss"` in `cross_val_score`, `nested_cross_val_score` and the
searches gives its negative, so there larger is better. Cross-validation does not call
`calibrate`; to compare a calibrated model, write the loop:

```python
import numpy as np
from sklearn.metrics import log_loss
from prosemble.core.model_selection import StratifiedKFold
from prosemble.core.pipeline import StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import DKLMRSLVQ, GLVQ, RSLVQ

data = load_iris_jax()
X, y = np.asarray(data.input_data), np.asarray(data.labels)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_seed=0)

for Model in (GLVQ, RSLVQ, DKLMRSLVQ):
    losses = []
    for train, test in folds.split(X, y):
        scaler = StandardScaler().fit(X[train])
        X_train, X_test = scaler.transform(X[train]), scaler.transform(X[test])
        model = Model(max_iter=200).fit(X_train, y[train])
        if hasattr(model, "calibrate"):
            model.calibrate(X_train, y[train], cv=3)
        proba = np.asarray(model.predict_proba(X_test))
        losses.append(log_loss(y[test], proba, labels=model.classes_))
    print(Model.__name__, "log loss", np.mean(losses).round(3))
```

## Comparing models

A difference between two means says little. `Study` trains every model on the same
folds, keeps the runs on disk, and tests the difference with the overlap of the
training sets taken into account.

```python
from prosemble.core import Study
from prosemble.core.model_selection import StratifiedKFold
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ, GMLVQ

data = load_iris_jax()

def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])

study = Study("first-comparison", "studies",
              datasets={"iris": (data.input_data, data.labels)},
              models={"glvq": scaled(GLVQ(max_iter=200)),
                      "gmlvq": scaled(GMLVQ(max_iter=1000))},
              cv=StratifiedKFold(5, random_seed=0), seeds=[0, 1, 2])
study.run()                                    # call it again to continue
print(study.score_table("accuracy").table)       # a row per data set, a column per model
print(study.compare("iris", "gmlvq", "glvq"))    # corrected resampled t-test
```

- A large p-value means that no difference was shown, not that the models are equal.
- Seeds do not add evidence in the way folds do; they show the influence of the start.
- For many data sets use `friedman_test` and `compare_to_reference` on a table with
  one row per data set and one column per model.

## Repeating a result

- `random_seed` is 42 by default. Report the mean and the spread over several seeds,
  not the best one.
- On a CPU the same seed, data, versions and machine give the same bits. Another
  processor or another JAX version differs in the last digits.
- `run_record(model, X, y)` collects versions, settings, seeds and a fingerprint of the
  data; `save_run_record(record, path)` writes it. `file_fingerprint(path)` pins a data
  file. All are in `prosemble.core`.
- `warnings.simplefilter("error")`, called after the imports, makes sure that no warning
  is missed.
