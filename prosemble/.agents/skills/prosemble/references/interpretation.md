# Interpreting a fitted model

Contents: [Before reading anything](#before-reading-anything) ·
[Prototypes](#prototypes) · [Relevances](#relevances) ·
[Has the metric settled?](#has-the-metric-settled) ·
[Low relevance](#low-relevance) · [IRMA](#irma) ·
[One decision](#one-decision) · [How to phrase it](#how-to-phrase-it)

## Before reading anything

Check that the model is worth reading: its accuracy on held-out data is clearly above
the baseline, no warning was raised, and the features were standardised. An
explanation of a model that does not generalise explains nothing.

## Prototypes

- `prototypes_` has one row per prototype in the units of the training data given to
  the model. After `StandardScaler`, go back with
  `model.prototypes_ * scaler.std_ + scaler.mean_`.
- The class of prototype `k` is `model.classes_[model.prototype_labels_[k]]`.
- A prototype is placed so that the classes are separated. It is not the mean of the
  class, and no real sample (except in `MedianLVQ`). Call it a typical example, not an
  average.
- With a learned matrix, a shift of a prototype along a direction the metric ignores
  changes no decision. Do not interpret the values of features with a relevance near
  zero.
- `prototype_win_ratios(X, y)` shows prototypes that never win; use fewer then.
- `LVQMLN` and `PLVQ` keep their prototypes in the output space of the network, where
  the columns are not features.

## Relevances

| Model | Where | Sum |
| --- | --- | --- |
| `GRLVQ`, `SRNG` | `relevances_`, one per feature | 1 |
| `GMLVQ`, `SMNG` | diagonal of `lambda_matrix` | not fixed: divide by the trace |
| `LGMLVQ` | `(omegas_[k] ** 2).sum(axis=1)` for prototype `k` | not fixed: divide by the sum |
| `IRMA` | `relevances_`, `round_relevances_` | 1 |
| `SoftDTWMRSLVQ` | `channel_relevances` | 1 |

- They compare features only when the features have the same scale.
- They have no sign and say nothing about direction. To see in which direction a feature
  differs between classes, compare the prototypes.
- The entries outside the diagonal of `lambda_matrix` describe pairs of features that
  are used together; `plot_relevance_matrix` shows them.
- `plot_relevances(model, feature_names=, top=)` draws the shares. Both functions are in
  `prosemble.core.vis` and take the model, not the pipeline.

## Has the metric settled?

The metric is learned more slowly than the accuracy suggests: a model can classify well
while its relevances still move. Train again with several times the epochs and compare.
Then check that the ranking does not hang on the sample of the data.

```python
import numpy as np
from sklearn.datasets import load_wine
from prosemble.core.model_selection import StratifiedKFold
from prosemble.core.pipeline import StandardScaler
from prosemble.models import GMLVQ

wine = load_wine()
X, y = wine.data, wine.target

def shares(rows, max_iter):
    model = GMLVQ(max_iter=max_iter, random_seed=0)
    model.fit(StandardScaler().fit_transform(X[rows]), y[rows])
    diagonal = np.diag(model.lambda_matrix)
    return diagonal / diagonal.sum()

everything = np.arange(len(X))
for epochs in (100, 1000, 4000):               # the first row has not settled
    share = shares(everything, epochs)
    print(epochs, [(wine.feature_names[i], round(float(share[i]), 2))
                   for i in np.argsort(-share)[:3]])

folds = np.stack([shares(train, 1000) for train, _ in StratifiedKFold(5).split(X, y)])
for i in np.argsort(-folds.mean(axis=0))[:5]:
    print(wine.feature_names[i], folds[:, i].mean().round(2), "+/-",
          folds[:, i].std(ddof=1).round(2))
```

- Report a relevance with its spread over folds. The folds share most of their samples,
  so the spread is not a confidence interval.
- `n_iter_ < max_iter` means that the loss stopped changing. `n_iter_ == max_iter` leaves
  open whether the relevances have settled; the comparison above decides.
- Among correlated features the relevance can move from one to another at the same
  accuracy. Look at the correlations before naming a single one.

## Low relevance

A relevance near zero says that this model does not use the feature. The feature may carry
no information, or the same information as one the model already uses. A single model cannot
tell; do not recommend dropping a measurement because of it.

`IRMA` finds the features that repeat others. It can still show a feature that is weak but
independent with only a few percent in every round, because the shares are squared weights
and the direction that contains the feature is closed as a whole. So before calling a
feature uninformative, close the ones already known to be informative with
`initial_directions` and see whether the rest is better than chance.

```python
import warnings
import numpy as np
from prosemble.core.pipeline import StandardScaler
from prosemble.models import GMLVQ, IRMA

# Simulated: a strong marker, a second one that repeats it, a weak independent one,
# and two without information.
rng = np.random.default_rng(0)
y = np.repeat([0, 1], 150)
level = rng.normal(size=300) + 3.0 * y
names = ["strong", "repeats it", "weak", "noise 1", "noise 2"]
X = StandardScaler().fit_transform(np.column_stack([
    level + rng.normal(0, 0.25, 300), level + rng.normal(0, 0.55, 300),
    rng.normal(size=300) + 1.1 * y, rng.normal(size=(300, 2))]))

def table(relevances):
    return {n: round(float(r), 2) for n, r in zip(names, relevances / relevances.sum())}

print("one GMLVQ", table(np.diag(GMLVQ(max_iter=1000).fit(X, y).lambda_matrix)))

unit = np.eye(len(names))
for closed in ([], [0, 1], [0, 1, 2]):          # features that no round may use
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # first round at chance
        model = IRMA(max_iter=1000).fit(
            X, y, initial_directions=unit[closed] if closed else None)
    print("closed:", [names[i] for i in closed],
          "| first round", round(float(model.round_accuracies_[0]), 2),
          "p =", round(float(model.round_p_values_[0]), 3),
          table(model.round_relevances_[0]))
```

If the first round with those features closed is at chance, the others carry no information
that this method can detect in this sample. That is an absence of evidence: small effects
remain possible, more so with few samples.

## IRMA

`IRMA` (Iterated Relevance Matrix Analysis) trains a `GMLVQ`, closes the direction it used,
trains the next one, and stops when the cross-validated balanced accuracy is not
significantly above chance. A feature carries class information if it is relevant in a round
that is well above chance. One that is low in every round needs the check above.

- Read `round_accuracies_` first, then `round_relevances_` with `round_relevances_std_`.
  `relevances_` combines the rounds, weighted by how far each is above chance.
- `round_accuracies_` can have one entry more than there are rounds in `round_relevances_`:
  the last, rejected one. If there is none, `max_rounds` ended the analysis, unless every
  direction was used, and further directions may carry information.
- With many samples a round can be significant and still almost useless. Set
  `min_accuracy=`, and give late rounds little weight: their spread is larger, because
  they inherit the variation of all directions removed before.
- Give `max_iter=1000` or more. A round that has not settled leaves part of its information
  to the next ones.
- `round_model(r)` returns the classifier of round `r`, counted from 1. The accuracy of a
  round that was picked because it is the best is too good; check it on separate data.
- `initial_directions=` in `fit` closes known effects from the start, for example the
  difference between two devices.
- `IRMA(estimator=OCGMLVQ(...))` finds what sets labelled outliers apart from the normal
  class, `IRMA(estimator=WGMLVQ(...))` runs with prototypes that have a variance.
- To classify new samples use `GMLVQ`.

A complete script is in [examples.md](examples.md#3-every-feature-with-class-information).

## One decision

A decision is explained by the prototypes the sample was compared with: its distance to each
of them, the nearest one, and the margin to the nearest of another class.

```python
import numpy as np
from sklearn.datasets import load_wine
from prosemble.core.distance import omega_distance_matrix
from prosemble.core.pipeline import StandardScaler
from prosemble.models import GMLVQ

wine = load_wine()
scaler = StandardScaler().fit(wine.data)
X = scaler.transform(wine.data)
model = GMLVQ(max_iter=1000, random_seed=0).fit(X, wine.target)

sample = X[60:61]
distances = np.asarray(omega_distance_matrix(sample, model.prototypes_, model.omega_matrix))[0]
for k in np.argsort(distances):
    print("prototype of", wine.target_names[model.classes_[model.prototype_labels_[k]]],
          "at distance", distances[k].round(3))
print("decided for", wine.target_names[int(model.predict(sample)[0])],
      "with margin", float(model.confidence(sample)[0]))
```

`omega_distance_matrix` is the distance of the models with one matrix. For `GLVQ` use
`squared_euclidean_distance_matrix`, for `LGMLVQ` `lomega_distance_matrix` with `omegas_`,
all in `prosemble.core.distance`.

## How to phrase it

- "The model relies on flavanoids and proline", not "flavanoids determine the cultivar".
  Relevances describe a classifier, not a cause.
- Name the model, the scaling, the epochs and the spread together with a relevance.
- A margin of 0.4 is not 40 % certainty. For probabilities use a calibrated soft model.
