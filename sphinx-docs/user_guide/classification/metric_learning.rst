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

.. list-table:: Relevance of some features in each round
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Feature
     - Round 1
     - Round 2
     - Round 3
     - Round 4
   * - mean concavity
     - **0.19**
     - 0.02
     - 0.09
     - 0.05
   * - area error
     - 0.10
     - **0.38**
     - 0.02
     - 0.00
   * - worst radius
     - 0.10
     - 0.07
     - **0.12**
     - 0.01
   * - worst compactness
     - 0.02
     - 0.01
     - 0.03
     - **0.15**
   * - mean radius
     - 0.002
     - 0.01
     - 0.01
     - 0.09

In a single GMLVQ (round 1) the mean radius of the nuclei looks irrelevant.
It is not: in round 4 it is among the strongest features of a model that is
as accurate as the first. Only features that stay low in every round, here
mean smoothness and mean symmetry, can be called irrelevant, and only for
the rounds that were run.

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
   values point to; each row sums to 100 %. Without ``n_features`` all features are shown.
   Right: the balanced accuracy of its round.

In every row the two classes lie apart, and in every row other features do
the work. Read a column from top to bottom before calling a feature
irrelevant: a zero in one row only means that this round did not need it.

``model.transform(X)`` gives the coordinates of the samples along the
directions, for other plots or as input of another classifier.

**Use GMLVQ to classify.** ``IRMA`` also has a ``predict``: it combines the
directions into one metric, weighted by how far the accuracy of their round
is above chance, and trains prototypes with it. The further directions are
mostly redundant, so they inform the reader rather than the classifier. On
16 datasets (``benchmarks/irma``) the mean balanced accuracy is 0.795
against 0.801 for GMLVQ with two classes, and 0.791 against 0.822 with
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
