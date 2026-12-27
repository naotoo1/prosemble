# Choosing a model: advantages, limits, arguments

Contents: [How the names are built](#how-the-names-are-built) ·
[Classification](#classification) · [Probabilities](#probabilities) ·
[Time series](#time-series) · [Manifolds](#manifolds) ·
[Images and networks](#images-and-networks) · [One class](#one-class) ·
[Clustering and maps](#clustering-and-maps) ·
[Settings shared by the classifiers](#settings-shared-by-the-classifiers)

All models are imported from `prosemble.models`. If `GLVQ` answers the
question, stay with it: each further letter adds parameters that need data.

## How the names are built

Within a family the models share the cost and differ in the distance.

| Part of the name | Meaning |
| --- | --- |
| `R` as in G**R**LVQ | one learned weight per feature (`relevances_`, sum 1) |
| `M` as in G**M**LVQ | one learned matrix for all prototypes (`lambda_matrix`) |
| `LM`, `LGM`, `L` | one learned matrix per prototype |
| `T` as in G**T**LVQ | directions that each prototype ignores (`subspace_dim`) |
| `RSLVQ` | soft model: class posteriors, trained by likelihood ratio |
| `NG`, or `SRNG` to `STNG` | Neural Gas: several prototypes learn from each sample |
| `DK` | differentiating kernel: a kernel distance with learned parameters |
| `W` as in **W**GLVQ | prototypes with a learned variance (2-Wasserstein distance) |
| `Riemannian` | prototypes on a manifold |
| `OC`, `SVQOCC` | one class: normal against outlier |
| `K` before a clustering model | Gaussian kernel of fixed width `sigma` |

## Classification

| Model | Advantage | Limit |
| --- | --- | --- |
| `GLVQ` | The simplest: typical examples and the Euclidean distance to them | Every feature counts the same, so the scaling matters and irrelevant features disturb |
| `GRLVQ`, `GMLVQ` | Show which features separate the classes, `GMLVQ` also which combinations | A feature that repeats another can look irrelevant; `IRMA` answers that question |
| `LGMLVQ` | One matrix per prototype, for data whose regions need different features | More parameters to fit, and no single profile of relevances |
| `GTLVQ`, `STNG` | Ignore changes that occur inside a class, such as the slant of a digit | `subspace_dim` (default 2) must be chosen, smaller than the number of features |
| `SNG`, `SRNG`, `SMNG`, `SLNG` | The prototypes of a class learn together: for classes made of several groups | No gain with one prototype per class |
| `CELVQ`, `CELVQ_NG` | Cross-entropy: a sample moves the nearest prototype of every class, in `CELVQ_NG` all prototypes | The scores are not calibrated |
| `DKGLVQ`, `DKGRLVQ`, `DKGMLVQ` | Non-linear boundaries without a neural network | `DKGMLVQ` needs standardised data: large values overflow its kernel |
| `WGLVQ`, `WGRLVQ`, `WGMLVQ` | Each prototype has a learned variance | Only its total enters the distance of `WGLVQ`, so `prototype_variances_` is not a spread per feature |
| `MedianLVQ` | Every prototype is a real training sample | Requires `sigma`, without a default; refuses `lr` |
| `LVQ1`, `LVQ21` | The original update rules, for comparison | Refuse another `optimizer`, `batch_size`, `class_weight` and `patience` |
| `IRMA` | Looks for every direction that carries class information, not only those one model uses | For understanding the data, not for prediction; trains many models. See [interpretation.md](interpretation.md) |
| `KNN`, `NPC` | Plain baselines | No `save`. `KNN` learns nothing and keeps all samples; `NPC` needs `n_classes` (default 3) and labels from 0 |

- `latent_dim` gives `GMLVQ` a low-dimensional view, but it starts from the first
  features, so with a small `latent_dim` and short training the relevances show the
  order of the columns.
- **Start of the prototypes.** By default they start at random samples of their class.
  With one prototype per class and overlapping classes, or with very few features,
  `GLVQ` can then stay on the wrong side in some folds;
  `prototypes_initializer='class_conditional_mean'` avoids this and removes the
  dependence on the seed. With several prototypes per class keep the default: the
  means would put all prototypes of a class on one point.

## Probabilities

| Model | Advantage | Limit |
| --- | --- | --- |
| `RSLVQ`, `MRSLVQ`, `LMRSLVQ`, `SLVQ` | Class posteriors, and samples can be rejected by them | The width `sigma` is fixed (default 1.0); no `calibrate` |
| `DKRSLVQ`, `WRSLVQ` and relatives | Learn the width, and can be calibrated | `DKLMRSLVQ` and `WLMRSLVQ` have one matrix per prototype and can overfit few samples; `latent_dim` restricts them |

`predict_proba` exists on every classifier, but only the soft models are trained
for it, and only these can be calibrated: `DKRSLVQ`, `DKMRSLVQ`, `DKLMRSLVQ`,
`WRSLVQ`, `WMRSLVQ`, `WLMRSLVQ`, `RiemannianRSLVQ`, `RiemannianMRSLVQ`,
`SoftDTWRSLVQ`, `SoftDTWMRSLVQ`.

- `calibrate(X_train, y_train, cv=3)` after `fit`, or `calibrate(X_val, y_val)`
  with data the model was not fitted to. It changes `predict_proba` and the
  rejection, not the labels of `predict`. A new `fit` drops it.
- `PLVQ` also returns posteriors with a fixed `sigma` and has no `calibrate`.
- Soft models reject by posterior:
  `predict_with_rejection(X, confidence=0.8)`. The others reject by margin:
  `predict_with_rejection(X, threshold=0.2)`; their default threshold 0 rejects
  nothing. `optimal_threshold(X_val, y_val, cost_reject=, cost_error=)` finds one.
- On separable data a soft model becomes ever more certain as it trains. More
  epochs are then not better probabilities: calibrate, or stop with
  `validation_data` and `patience`.
- Start with `RSLVQ`. When every class is one compact group, or the samples are few, its
  probabilities are often the best. `DKLMRSLVQ` and `WLMRSLVQ` have one matrix per
  prototype, which pays off when classes consist of several clusters or some features
  carry nothing; `DKRSLVQ` lies between. Compare them by the
  [log loss on held-out data](evaluation.md#probabilities), not by the accuracy, and
  take the simpler model when they are close.

## Time series

| Model | Advantage | Limit |
| --- | --- | --- |
| `SoftDTWRSLVQ` | Patterns may shift or stretch in time; the prototypes are series to plot; class posteriors that can be calibrated | All series need the same length; the cost grows with the square of it; the result depends on `gamma` |
| `SoftDTWMRSLVQ` | The same for several channels, and `channel_relevances` says which channels matter | More parameters |
| `OCAlignmentDensity` | Learns from normal series alone, see [One class](#one-class) | `nu` sets the share of false alarms |

- One series per row, all of the same length, z-normalised per series, or per
  channel with statistics of the training set.
- Several channels: a row holds T x C values in time-major order, that is all
  channels of the first time point, then of the second. From an array of shape
  `(n, T, C)`: `X.reshape(n, T * C)`. Give `n_channels=C`.
- `gamma` smooths the alignment. The default is 0.1; `gamma=1.0`, or `float(C)`
  for C channels, is a good start for z-normalised series. Try a few values.
- Cost and memory grow with the square of the length. Set `batch_size` for many
  samples, and `band=0.1` to restrict the alignment to 10 % of the length.

## Manifolds

| Model | Advantage | Limit |
| --- | --- | --- |
| `RiemannianSRNG`, `RiemannianSMNG` | The distance follows the geometry, and every prototype is itself a valid point | Every row must be a valid point of the manifold; no standardising |
| `RiemannianRSLVQ` | Class posteriors that can be calibrated | The same |
| `RiemannianNeuralGas` | Prototypes and a graph without labels | The same; no classifier |

- `manifold=` from `prosemble.core.manifolds`: `SPD(n)` for covariance matrices,
  `SO(n)` for rotations, `Grassmannian(n, k)` for subspaces,
  `HyperbolicPoincare(d)` for points of the unit ball.
- The classifiers take each point as one flattened row,
  `X.reshape(len(X), -1)`. `RiemannianNeuralGas` takes the points unflattened.
- Do not standardise. A covariance matrix must be positive definite: one estimated
  from no more time points than channels is not, so add a small multiple of the
  identity.
- For covariance matrices also try `GLVQ` on their matrix logarithms: it is cheap
  and often strong.
- Prototypes are stored flat: `model.prototypes_.reshape(-1, n, n)`.

## Images and networks

A network in front of the prototypes can separate classes that no metric on the raw
features separates. The price is interpretability: the distance is measured in the
output of the network, so it can no longer be read per feature or pixel. Use these
models when the simpler ones are clearly worse on the same folds.

| Model | Advantage | Limit |
| --- | --- | --- |
| `ImageGLVQ` | A convolutional network; the prototypes are images | One flattened image per row, with `input_shape=(height, width, channels)` (default `(28, 28, 1)`) |
| `SiameseGLVQ` | A small network; the prototypes stay in the input space | The network itself cannot be read |
| `LVQMLN`, `PLVQ` | The same with prototypes in the output space of the network | Do not read these prototypes as samples |
| `CBC` | Explains classes by parts they share (`n_components`) | The rows of `predict_proba` are scores and do not sum to 1 |

## One class

Which model is right depends on the training data:

| Training data | Models |
| --- | --- |
| Normal samples only | `OCDKRSLVQ`, `OCWRSLVQ`, `OCRiemannianRSLVQ`, `OCAlignmentDensity` |
| Normal samples and labelled outliers | all, among them `OCGLVQ`, `OCGMLVQ`, `OCRSLVQ`, `SVQOCC` |

| Model | Advantage | Limit |
| --- | --- | --- |
| `OCGLVQ` | A threshold for every prototype, learned from normal samples and outliers | Needs labelled outliers |
| `OCGRLVQ`, `OCGMLVQ` | Also show which features tell the outliers apart; `IRMA(estimator=OCGMLVQ(...))` looks for every such direction | Needs labelled outliers; more parameters |
| `OCRSLVQ` | All prototypes contribute to the decision, weighted by their distance | Needs labelled outliers; the width `sigma` is fixed |
| `SVQOCC` | `alpha` balances describing the normal data against separating the outliers | Needs labelled outliers; more settings |
| `OCDKRSLVQ`, `OCWRSLVQ` | Learn from normal samples alone; labelled outliers can be added | No weights for the features; `nu` sets the share of false alarms |
| `OCRiemannianRSLVQ` | The same for points of a manifold | Every row must be a valid point; no standardising |
| `OCAlignmentDensity` | The same for time series that shift or stretch | Takes normal series only |

- **Why outliers are needed.** In `OCGLVQ`, `OCRSLVQ` and their relatives only the
  outliers hold the thresholds back. Without them the thresholds grow with every epoch,
  and more and more outliers are accepted, in the end often all of them. The thresholds
  of `SVQOCC` are then not fitted to any boundary. `fit` warns in both cases.
- Give `target_label=`, the label of the normal class. By default it is the most
  frequent label, which is wrong when outliers are the majority.
- What `predict` returns differs: the labels of `y` when `y` was given; 0 for
  normal and 1 for outlier from `OCDKRSLVQ` and `OCWRSLVQ` fitted without `y`;
  1 for normal and -1 for anomalous from `OCAlignmentDensity`.
- `nu` in `OCDKRSLVQ`, `OCWRSLVQ` and `OCAlignmentDensity` is the share of the normal
  training samples that `predict` rejects; new normal samples are rejected at about that
  rate, often a little more. The default 0.05 means about 50 false alarms in 1000 normal
  readings, usually more than there are faults. Choose `nu` from the number of false
  alarms the user can follow up, often 0.01 or 0.02, and measure the rate on normal
  samples kept out of `fit`.
- `OCDKRSLVQ` and `OCWRSLVQ` learn no weights for the features or their combinations.
  When features are correlated, put `PCA` with all components and a second
  `StandardScaler` before the model; otherwise samples that break the relation between
  features are missed ([example 7](examples.md#7-detection-trained-on-normal-samples-only)).
- `decision_function` lies between 0 and 1, larger is more normal, 0.5 is the
  boundary. It is not a probability.
- The method that abstains is `predict_with_reject(X, upper=0.7, lower=0.3)`
  here. `predict_with_rejection` belongs to the classifiers and has no effect on
  one-class models.
- Judge a detector by recall and precision of both groups, not by accuracy:
  accepting everything is accurate when outliers are rare.

## Clustering and maps

| Model | Advantage | Limit |
| --- | --- | --- |
| `FCM` | Memberships: how a sample is shared between the groups | They sum to 1 for every sample, so an outlier is still shared among the groups although it belongs to none |
| `HCM`, `KMeansPlusPlus` | k-means: every sample in one group | No degree of membership; outliers pull the centres strongly. `KMeansPlusPlus` has no `save` |
| `PCM` | Typicalities: how typical a sample is of a group, low for outliers | Centres can lie in the same place, so it can find fewer groups than asked for |
| `PFCM` | Memberships and typicalities; a larger `b` protects the centres from outliers when the groups lie apart | More settings; when groups lie close, centres can lie in the same place |
| `FPCM` | Memberships and typicalities | The typicalities of a group sum to 1 over all samples, so they are very small for many samples |
| `KohonenSOM` | A two-dimensional map to look at; `bmu_map(X)` gives the grid position of each sample | `grid_height` and `grid_width` must be chosen |
| `NeuralGas` | Prototypes spread by the density of the data, without a grid | `n_prototypes` must be chosen; no two-dimensional picture |
| `GrowingNeuralGas` | Adds nodes during training and learns a graph | Usually fills up to `max_nodes`, so that is a choice as well; trains one sample at a time in Python, slow for many samples |

- **Fewer groups than asked for.** When a model warns that centroids lie in the same
  place, this is a property of the algorithm, not an error. Report the number of
  distinct groups and compare with `FCM`.
- **Number of groups.** Fit several numbers with several seeds and compare
  `silhouette_score` from scikit-learn (larger is better). Clear outliers disturb it, so
  leave them out for this step and say so. The best value is a hint, not a proof: report
  the best two numbers and let knowledge of the subject decide. `objective_` falls as
  groups are added, so it cannot decide.
- These models accept few of the training options below, only `callbacks`,
  `patience` and `restore_best`.

## Settings shared by the classifiers

| Setting | Note |
| --- | --- |
| `n_prototypes_per_class` | an integer, a list, or a dictionary per class; one or two are often enough |
| `max_iter`, `lr` | epochs and learning rate; a warning about divergence means `lr` is too large |
| `class_weight='balanced'` | for classes of unequal size |
| `batch_size` | for many samples; `max_iter` then counts passes over the data |
| `patience`, `restore_best` | early stopping; give `fit(..., validation_data=(X_val, y_val))` as well |
| `latent_dim` | rank of a learned matrix |
| `transfer_fn` | `beta` has no effect on training unless one is given |
| `random_seed` | 42 by default; repeat over several seeds |

`loss_history_` has `max_iter` entries; read `loss_history_[:model.n_iter_]`.
In a terminal or notebook `fit` shows a progress bar;
`prosemble.core.set_progress_bar(False)` switches it off.

**Speed.** Training is compiled as a whole. `class_weight`, `sample_weight`,
`validation_data`, `patience`, `restore_best` and callbacks switch to a slower loop in
Python, which matters most where a model is fitted many times, as in a search or `IRMA`.
The first fit of a setting and of a training set size includes the compilation; later
fits of equal models, also the copies that a cross-validation makes, reuse it. A
function of your own, such as a `distance_fn`, is compiled for every model object. Start
with few epochs, folds and seeds, measure the time, and scale up from there.
