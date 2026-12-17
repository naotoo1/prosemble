Metric learning
===============

.. currentmodule:: prosemble.models

A fixed Euclidean distance treats every feature as equally important and
independent. Metric-learning models learn the distance together with the
prototypes. The learned metric is itself an explanation: it shows which
features, and which combinations of features, separate the classes.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Model
     - Distance
     - Learned in addition to the prototypes
   * - :class:`GRLVQ`
     - :math:`\sum_j \lambda_j (x_j - w_j)^2`
     - One relevance per feature
   * - :class:`GMLVQ`
     - :math:`\|\Omega^\top (x - w)\|^2`
     - One matrix shared by all prototypes
   * - :class:`LGMLVQ`
     - :math:`\|\Omega_k^\top (x - w_k)\|^2`
     - One matrix per prototype
   * - :class:`GTLVQ`
     - :math:`\|(I - \Omega_k \Omega_k^\top)(x - w_k)\|^2`
     - An invariance subspace per prototype

See :doc:`/user_guide/interpretation` for how to read relevances and
matrices, and :doc:`/tutorials/interpretable_classification` for a worked
example.

GRLVQ — Feature Relevances
--------------------------

Adds per-feature relevance weights :math:`\lambda_j` that reveal which
features matter for classification.

.. code-block:: python

   from prosemble.models import GRLVQ

   model = GRLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Inspect learned relevances
   print(model.relevances_)  # shape: (n_features,)

The relevance vector satisfies :math:`\lambda_j \geq 0` and
:math:`\sum_j \lambda_j = 1`. Features with large :math:`\lambda_j` are
important for classification.

GMLVQ — Matrix Metric Learning
------------------------------

Learns a full linear transformation :math:`\Omega` such that the distance
is :math:`d(x, w) = \|\Omega^\top (x - w)\|^2`. This captures feature
correlations.

.. code-block:: python

   from prosemble.models import GMLVQ

   model = GMLVQ(
       n_prototypes_per_class=1,
       latent_dim=2,        # project to 2D
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

   # Learned matrices
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix)        # Omega @ Omega^T — feature importance

   # Feature importance from diagonal
   import jax.numpy as jnp
   feature_importance = jnp.diag(model.lambda_matrix)

When ``latent_dim < n_features``, :math:`\Omega` also performs dimensionality
reduction optimized for classification.

LGMLVQ — Local Metrics
----------------------

Each prototype gets its own :math:`\Omega_k` matrix, allowing different
regions of the feature space to use different metrics.

.. code-block:: python

   from prosemble.models import LGMLVQ

   model = LGMLVQ(
       n_prototypes_per_class=2,
       latent_dim=2,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

.. _irma:

IRMA — All Relevant Directions
------------------------------

:class:`GMLVQ` shows which features *it uses*. A feature with a low
relevance may carry no class information, or it may be redundant with one
the model already has; the relevance matrix does not tell the two apart.

:class:`IRMA` (Lövdal & Biehl, 2024) does. It trains a GMLVQ, takes the
leading eigenvector :math:`v_1` of its relevance matrix, and trains again
with :math:`v_1` projected out of the metric after every update,

.. math::

   \Omega \leftarrow (I - v_1 v_1^\top)\, \Omega ,

so that the next round has to find another direction. The rounds end when
the cross-validated balanced accuracy is no longer significantly above
chance.

.. code-block:: python

   import jax.numpy as jnp
   from sklearn.datasets import load_breast_cancer
   from prosemble.core.pipeline import StandardScaler
   from prosemble.models import IRMA

   data = load_breast_cancer()
   X = StandardScaler().fit_transform(jnp.asarray(data.data, dtype=jnp.float32))
   y = jnp.asarray(data.target)

   model = IRMA(max_rounds=4).fit(X, y)
   model.round_accuracies_       # [0.95 0.94 0.95 0.95]
   model.round_relevances_       # (4, 30): one relevance profile per round

The accuracy does not fall: after three directions have been removed the
classes are still separated as well as at first. The profiles show by what:

.. list-table:: Relevance of some features in each round, in percent, ± standard deviation over the cross-validation folds
   :header-rows: 1
   :widths: 32 17 17 17 17

   * - Feature
     - Round 1
     - Round 2
     - Round 3
     - Round 4
   * - mean concavity
     - **18.5 ± 6.6**
     - 2.2 ± 2.2
     - 8.8 ± 7.6
     - 4.7 ± 1.1
   * - area error
     - 10.2 ± 5.6
     - **37.7 ± 8.0**
     - 1.6 ± 2.8
     - 0.4 ± 0.6
   * - worst radius
     - 10.2 ± 4.8
     - 7.1 ± 3.3
     - **12.2 ± 7.5**
     - 0.9 ± 1.5
   * - worst compactness
     - 1.7 ± 2.3
     - 0.5 ± 4.1
     - 2.6 ± 1.3
     - **15.2 ± 7.6**
   * - mean radius
     - 0.2 ± 0.7
     - 1.2 ± 1.6
     - 0.6 ± 0.9
     - 9.0 ± 2.2
   * - mean symmetry
     - 0.1 ± 0.2
     - 0.4 ± 0.4
     - 0.5 ± 0.6
     - 0.3 ± 0.5

In a single GMLVQ (round 1) the mean radius of the nuclei looks irrelevant.
It is not: in round 4 it is among the stronger features of a model that is
as accurate as the first. Mean symmetry stays low in every round, which is
what a feature without class information looks like.

**Report relevances with their uncertainty.** The standard deviations
(``round_relevances_std_``) show how much a relevance changes when the model
is trained on other parts of the data. They grow from round to round. They
are not confidence intervals: they come from a few folds, and because the
folds share most of their training data they are rather too small than too
large. For a publication, repeat the analysis on many random subsets. Among
strongly correlated features a relevance can also move to another feature
during training while the accuracy stays the same. With ``max_iter=1000``
instead of 100 round 1 of this example is led by the worst radius (57 ± 14)
instead of the mean concavity, at the same balanced accuracy of 0.95. This
holds for every GMLVQ, not only for IRMA. What both trainings agree on is
safe to report, here that mean symmetry is below 1 in every round; repeat the
analysis with a longer training before drawing a conclusion about a single
feature.

:func:`~prosemble.core.vis.plot_irma_directions` shows all directions at
once:

.. code-block:: python

   from prosemble.core import plot_irma_directions

   plot_irma_directions(model, X, y, feature_names=data.feature_names,
                        class_names=data.target_names, n_features=12)

.. figure:: /_static/figures/irma-directions-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/irma-directions-dark.png
   :class: only-dark pr-figure

   One row per direction. Left: the samples along it. Middle: the relevance
   of the features in its round, in the colour of the class that higher
   values point to; each row sums to 100 %, and the small
   numbers are standard deviations over the cross-validation folds. Without ``n_features`` all features are shown.
   Right: the balanced accuracy of its round.

In every round the two classes lie apart, and in every round other features
do the work. The last row combines the rounds (``relevances_``): it is the
metric that ``model.predict`` uses. Its samples are drawn along the axis on
which the prototypes of that classifier lie furthest apart, and its accuracy
(``combined_accuracy_``) is cross-validated like those of the rounds. Read a column from top to bottom before calling a feature
irrelevant: a zero in one row only means that this round did not need it.

The combined relevances average the main direction of each round. With two
classes this is nearly the average of the rows above. With more classes a
round uses several directions, its row shows all of them, and the
combination can differ from the average of the rows.

``model.transform(X)`` gives the coordinates of the samples along the
directions, for other plots or as input of another classifier.

**Classify with one round.** ``round_model(r)`` returns the classifier of round
:math:`r`, a :class:`GMLVQ` that was trained with the earlier directions
blocked. It is useful when the features of a later round are easier to
measure:

.. code-block:: python

   second = model.round_model(2)      # rounds are counted from 1, as in the plot
   second.predict(X_new)
   second.lambda_matrix               # its own relevance matrix

Its accuracy is ``round_accuracies_[1]``. If you choose a round because this
number is the highest, check it on separate data.

**Use GMLVQ to classify.** ``IRMA`` also has a ``predict``: it combines the
directions into one metric, weighted by how far the accuracy of their round
is above chance, and trains prototypes with it. The further directions are
mostly redundant, so they inform the reader rather than the classifier. On
16 datasets (``benchmarks/irma``) the mean balanced accuracy is 0.797
against 0.801 for GMLVQ with two classes, and 0.779 against 0.822 with
more.

GTLVQ — Tangent Distance
------------------------

Learns per-prototype invariance subspaces. The tangent distance measures
distance only in directions orthogonal to the invariance subspace:
:math:`d(x, w_k) = \|(I - \Omega_k \Omega_k^T)(x - w_k)\|^2`.

.. code-block:: python

   from prosemble.models import GTLVQ

   model = GTLVQ(
       n_prototypes_per_class=2,
       subspace_dim=1,       # 1D invariance subspace
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)
