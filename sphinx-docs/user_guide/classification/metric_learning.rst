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
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Learned matrices
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix)        # Omega @ Omega^T

   # Feature importance from the diagonal, as shares
   import jax.numpy as jnp
   diag = jnp.diag(model.lambda_matrix)
   feature_importance = diag / diag.sum()

When ``latent_dim < n_features``, :math:`\Omega` also performs dimensionality
reduction optimized for classification.

:math:`\Lambda` is not normalised, so compare its diagonal entries as
shares of their sum. :math:`\Omega` starts at the identity; with
``latent_dim < n_features`` it starts at the first ``latent_dim`` columns
of the identity, so at the start only the first ``latent_dim`` features
count. A short training or a small learning rate leaves the matrix near
that start, and its diagonal then reflects the order of the features, not
their importance. Check that the matrix has moved before you read it, for
instance by training longer or by changing the order of the features.

The overall scale of :math:`\Omega` is free during training: it can grow
or shrink. With ``normalize_metric=True``, :math:`\Omega` is rescaled after
every update so that :math:`\operatorname{tr}(\Lambda) = \sum_{ij}
\Omega_{ij}^2` stays at its value for the identity start,
``min(n_features, latent_dim)``; only the shape of the distance is then
learned. Schneider, Biehl and Hammer (2009) fix
:math:`\operatorname{tr}(\Lambda) = 1` in the same way, after each step;
the larger constant used here keeps the distances on the scale of the
squared Euclidean distance the training starts from. For GMLVQ, whose cost
does not change with the scale of :math:`\Omega`, the option only keeps
the matrix in range. It matters more where distances are compared with a
fixed bandwidth, as in the matrix RSLVQ models: a growing or shrinking
matrix changes the effective bandwidth, and the option keeps ``sigma`` at
the meaning it had at the start. The option exists in GMLVQ, LGMLVQ, WGMLVQ, SMNG, SLNG, SCMNG, MRSLVQ, LMRSLVQ, MRSLVQ_NG,
LMRSLVQ_NG, DKMRSLVQ, DKLMRSLVQ, WMRSLVQ, WLMRSLVQ, MCELVQ_NG, LCELVQ_NG,
OCMRSLVQ, OCLMRSLVQ, OCMRSLVQ_NG, OCLMRSLVQ_NG, SVQOCC_M and SVQOCC_LM;
with one matrix per prototype, each matrix is held on its own. It is off by
default, except in SVQOCC_M and SVQOCC_LM, whose matrices otherwise shrink
towards zero (see :doc:`/user_guide/one_class`).

.. code-block:: python

   model = MRSLVQ(sigma=0.5, normalize_metric=True).fit(X, y)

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
     - 4.0 ± 0.9
   * - area error
     - 10.2 ± 5.6
     - **37.7 ± 8.0**
     - 1.6 ± 2.8
     - 0.5 ± 0.6
   * - worst radius
     - 10.2 ± 4.8
     - 7.1 ± 3.3
     - **12.2 ± 7.5**
     - 1.2 ± 1.5
   * - worst compactness
     - 1.7 ± 2.3
     - 0.5 ± 4.1
     - 2.6 ± 1.3
     - **22.3 ± 7.6**
   * - mean radius
     - 0.2 ± 0.7
     - 1.2 ± 1.6
     - 0.6 ± 0.9
     - 8.7 ± 2.5
   * - mean symmetry
     - 0.1 ± 0.2
     - 0.4 ± 0.4
     - 0.5 ± 0.6
     - 0.7 ± 0.5

On another machine the later rounds can differ in the first digit, because
IRMA takes decisions that can turn on the last digit of a floating-point
result (see ``benchmarks/irma/README.md``).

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
instead of 100 round 1 of this example is led by the worst radius (57 ± 5)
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
   numbers are standard deviations over the cross-validation folds. Without ``n_features`` at most 40 features are shown.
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

:doc:`/tutorials/all_relevant_features` goes through an analysis with three
classes, where a round uses more than one direction.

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

**Block known directions.** ``initial_directions`` names directions that no
round may use, from the first round on: an effect that is known and should
not count as class information. The directions of another ``IRMA`` can
serve, for example the ones that tell two measuring devices apart:

.. code-block:: python

   device_effect = IRMA(max_rounds=1).fit(X, device).directions_
   model = IRMA().fit(X, y, initial_directions=device_effect)
   model.blocked_directions_          # orthonormal basis of what was blocked

What is blocked is the subspace the directions span, so they need not be
orthonormal. They are not among ``directions_``, the metric of the
classifier ignores them, and its predictions do not change when the data
change along them. The plot counts them in its row labels ("blocked: 1
given"). Class information that lies along a blocked direction is lost with
it: if one class was measured mostly on one device, blocking the device
removes part of what separates the classes.

**End the rounds earlier.** The rounds end when the accuracy is no longer
significantly above chance. With many samples a round can pass this test
and still be too weak to be of interest; ``min_accuracy=0.6`` also ends
the rounds at the first one whose balanced accuracy is not above 0.6.

**Another model in the rounds.** ``estimator`` sets the model the rounds
run with: ``IRMA(estimator=GMLVQ(max_iter=300))`` is the same as
``IRMA(max_iter=300)``, and ``IRMA(estimator=OCGMLVQ(...))`` finds the
directions that tell labelled outliers from a normal class
(:ref:`oc-irma`). A setting given to both IRMA and the estimator must
agree.

**Use GMLVQ to classify.** ``IRMA`` also has a ``predict``: it combines the
directions into one metric, weighted by how far the accuracy of their round
is above chance, and trains prototypes with it. The further directions are
mostly redundant, so they inform the reader rather than the classifier. On
16 datasets (``benchmarks/irma``) the mean balanced accuracy is 0.796
against 0.801 for GMLVQ with two classes, and 0.787 against 0.822 with
more.

The combined metric rests on more features than that of a GMLVQ, so it
depends less on each of them. In the same benchmark, with the three features
a model relies on most replaced by noise at test time, it kept a balanced
accuracy of 0.593 against 0.524 for GMLVQ (better on 13 of 16 datasets), and
with strong noise on all features 0.577 against 0.548 (better on 14). Take
this as an indication, not as a result: after correction for the twelve
conditions that were tested no difference is significant at 0.05 (smallest
adjusted p = 0.075), and
a :class:`GLVQ`, which weighs all features alike, was as robust (0.590 under
the strong noise). If features can fail in use, compare the models on data
damaged in the way you expect.

GTLVQ — Tangent Distance
------------------------

Learns per-prototype invariance subspaces. The tangent distance measures
distance only in directions orthogonal to the invariance subspace:
:math:`d(x, w_k) = \|(I - \Omega_k \Omega_k^T)(x - w_k)\|^2`.
``subspace_dim`` must be smaller than the number of features (for the
Siamese and Image models, than ``latent_dim``): a subspace of full size
contains every difference, so every distance would be 0, and ``fit``
raises a ``ValueError``. The same holds for all tangent models.

.. code-block:: python

   from prosemble.models import GTLVQ

   model = GTLVQ(
       n_prototypes_per_class=2,
       subspace_dim=1,       # 1D invariance subspace
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

The subspace of a prototype has no end, so a sample that lies far away
along it is at distance zero from that prototype. ``subspace_bound``
:math:`= c` measures the distance to the part of the subspace near the
prototype instead, the restricted tangent distance of Saralajew and
Villmann (2016):

.. math::

   d_c(x, w_k) = \min_{\theta \in [-c, c]^s}
   \|x - w_k - \Omega_k \theta\|^2
   = \|x - w_k - \Omega_k\, \text{clip}(\Omega_k^T (x - w_k), -c, c)\|^2

.. code-block:: python

   model = GTLVQ(subspace_dim=1, subspace_bound=0.1)

The bound is in the units of the data and there is none by default. Try
one when a class varies along a direction that leads into other classes.
It costs accuracy when the directions of the subspace are real
invariances of the class, as on the handwritten digits:

.. list-table::
   :header-rows: 1
   :widths: 52 16 16 16

   * - Test accuracy
     - No bound
     - Bound
     - With bound
   * - GTLVQ, hierarchy in the plane
     - 0.82
     - 0.1
     - 0.98
   * - STNG, hierarchy in the plane
     - 0.86
     - 0.1
     - 0.98
   * - TCELVQ_NG, hierarchy in the plane
     - 0.98
     - 0.1
     - 0.98
   * - GTLVQ, handwritten digits
     - 0.94
     - 3
     - 0.88
   * - STNG, handwritten digits
     - 0.93
     - 3
     - 0.87
   * - TCELVQ_NG, handwritten digits
     - 0.95
     - 3
     - 0.89

The hierarchy is the tree data of the Riemannian tutorial read as points
of the plane (five training sets, subspace of dimension 1); the digits
are standardised (three splits, subspace of dimension 2). Every model
with a tangent subspace takes the option: :class:`GTLVQ`, :class:`STNG`,
:class:`TCELVQ_NG`, :class:`OCGTLVQ`, :class:`OCGTLVQ_NG`,
:class:`SVQOCC_T`, :class:`SiameseGTLVQ`, :class:`ImageGTLVQ` and the
Riemannian tangent models (:doc:`../riemannian`).
