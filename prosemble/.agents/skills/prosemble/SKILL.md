---
name: prosemble
description: Choose, train, evaluate and interpret prototype-based machine learning models with the prosemble library - learning vector quantization (GLVQ, GMLVQ, RSLVQ), feature relevance analysis (IRMA), neural gas, self-organizing maps, fuzzy clustering, one-class detection, and prototypes for time series, images and manifold data. Use it whenever code imports prosemble or the user names one of its models, and also when the user wants a classifier, clustering or anomaly detector that explains its decisions by typical examples and feature relevances. Not for developing prosemble itself.
---

# prosemble

A prosemble model stores typical examples, the prototypes, and decides by the
distance of a sample to them. What a model has learned can therefore be read:
the prototypes, the distance (often with a learned weight per feature), and
for the soft models a width. Most mistakes with these models are not errors
that Python reports. They are results that look right and are not: unscaled
features, a metric that has not settled, a score mistaken for a probability,
the accuracy of a search reported as the accuracy of the model. This guide
is ordered so that they are avoided.

It describes the version it is installed with. Options differ between models,
so read the docstring of the class before using an option that is not shown
here, and do not infer it from another model or another library.

## 1. Establish what the data are

The numbers do not show some of these. If neither the data nor the
conversation answers them, ask:

- What is one row: a sample with features, a time series, an image, a
  covariance matrix, a rotation?
- Are there labels? How many samples has the smallest class?
- Do several rows come from the same patient, device or site, or are they
  ordered in time? Then random folds give a score that is too good.
- What is wanted: a prediction, the features that matter, probabilities, the
  detection of unusual samples, or groups?

prosemble has no regression models.

## 2. Choose a model

| Wanted | Start with |
| --- | --- |
| A first interpretable classifier, the baseline for all others | `GLVQ` |
| Which features the classification uses | `GMLVQ`; `GRLVQ` for one weight per feature |
| Which features carry class information, also those that repeat others | `IRMA` for the analysis; classify with `GMLVQ` |
| Class probabilities, or to abstain on uncertain samples | `RSLVQ`, and `DKLMRSLVQ` with `calibrate`; keep the one with the smaller log loss |
| Classes made of several clusters | `SRNG` or `SMNG` with several prototypes per class |
| Non-linear class boundaries | `DKGMLVQ` |
| Time series | `SoftDTWRSLVQ`; several channels: `SoftDTWMRSLVQ` |
| Covariance matrices, rotations, subspaces, hyperbolic embeddings | `RiemannianSRNG`; with class posteriors: `RiemannianRSLVQ` |
| Images | `ImageGLVQ` |
| Detection, normal samples only | `OCDKRSLVQ`, `OCWRSLVQ`; for series `OCAlignmentDensity` |
| Detection, labelled outliers available | `OCGLVQ`, `OCGMLVQ` |
| Groups without labels | `FCM` (soft) or `HCM` (hard); `PCM` when typicality values should show the outliers |
| A map or graph of the data | `KohonenSOM`, `NeuralGas` |

Every model has an advantage and a price.
[references/models.md](references/models.md) states both for each family, with the
arguments it needs, its traps, and how the names of the other models are built. Read
the section of a family before you use or recommend one of its models, and tell the
user the limit together with the advantage.

## 3. Prepare the input

- `X` is a numeric array with one row per sample, `y` holds integers. Map text
  labels with `names, y = numpy.unique(text, return_inverse=True)`. `predict`
  returns the labels given to `fit`.
- Standardise the features. The distance adds up all features, so without it
  their units decide the result. Put `StandardScaler` in a `Pipeline`: it is
  then fitted on the training part of every fold only. Points of a manifold
  are the exception; standardising would move them off it.
- NaN and infinite values are refused. Fill them with values computed from the
  training part, and tell the user how many there were.
- `-1` marks a rejected or uncertain sample, so do not use it as a class.

A `Pipeline` has `fit`, `predict`, `predict_proba` and `transform`. For
anything else (relevances, prototypes, `confidence`, `calibrate`, `save`) take
its fitted steps and pass scaled data to the model:

```python
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import GMLVQ

data = load_iris_jax()
pipe = Pipeline([("scale", StandardScaler()), ("model", GMLVQ(max_iter=1000))])
pipe.fit(data.input_data, data.labels)

scaler, model = pipe.steps[0][1], pipe.steps[-1][1]
confidence = model.confidence(scaler.transform(data.input_data))
```

## 4. Work in this order

1. **Set the test data aside**, or choose the splitter: `StratifiedKFold` for
   classification, `GroupKFold` with `groups=` for patients or devices,
   `TimeSeriesSplit` for ordered data. An integer `cv` ignores the labels.
2. **Start with `GLVQ`** and the accuracy of always predicting the largest
   class. Keep a more complex model only if it is better on the same folds or
   answers a question `GLVQ` cannot.
3. **Train long enough.** The defaults (`max_iter=100`, `lr=0.01`) are a start,
   and often too short for a learned metric. Before reading relevances, train
   with several times as many epochs and check that they no longer change.
4. **Tune inside the training data**, with `GridSearchCV` or
   `RandomizedSearchCV`, and report `nested_cross_val_score`, not
   `best_score_`. Where the probabilities matter, use
   `scoring="neg_log_loss"` in both.
5. **Mutation validation (MV)** when the data set is too small to hold samples
   out, or to see how the goodness of fit depends on the number of prototypes:
   `mutation_validation_score` trains twice on all samples, once with a share of
   the labels changed. A score close to 1 means that the model withstands them.
   Read it with its parts, see
   [Mutation validation](references/evaluation.md#mutation-validation).
6. **Evaluate per class** with `evaluate`: recall and precision show what the
   accuracy hides.
7. **Interpret**, with [references/interpretation.md](references/interpretation.md).
8. **Keep the result**: `model.save(path)` and
   `save_run_record(run_record(model, X, y), path)`.

[references/examples.md](references/examples.md) has a complete script for each
kind of task; start from the closest one.
[references/evaluation.md](references/evaluation.md) covers splits, tuning,
small data sets, mutation validation, calibration and the comparison of models.

## 5. What is easily misread

| Quantity | What it is not |
| --- | --- |
| Diagonal of `lambda_matrix` | It is not normalised: divide by its sum before comparing |
| A relevance near zero | Not "uninformative", only "not used by this model"; see [Low relevance](references/interpretation.md#low-relevance) before dropping a feature |
| `prototypes_` | In the units of the scaled data; undo the scaling before showing them |
| `prototype_labels_` | Indices into `classes_`, not labels |
| `predict_proba` of `GLVQ` and its relatives | A softmax of distances, not a calibrated probability |
| `confidence(X)` | A relative margin between 0 and 1, not a probability |
| A negative `loss_` | Normal: the cost of `GLVQ` is negative for correct samples |
| `best_score_` | The score of the chosen setting on the folds that chose it, so too good |
| The mutation validation score | How well the model withstands changed labels, not its accuracy on new data |

## 6. Before reporting a result, check

- The scaling, the tuning and the choice of model did not see the test data.
- `fit` gave no warning. Diverged training, one-class data without outliers and
  an IRMA round at chance level are reported as Python warnings.
- The relevances are stable for longer training and for other folds or seeds.
- The score comes with its spread over folds or seeds, the recall of every
  class, and the baseline next to it.
- Statements about features say "the model uses", not "causes".
- The versions, `random_seed` and settings are stated; `run_record` collects them.
