Neural Gas classifiers
======================

.. currentmodule:: prosemble.models

Supervised Neural Gas models update every prototype of the correct class
for each sample, weighted by its distance rank, instead of only the
nearest one. This neighbourhood cooperation makes training less sensitive
to the initial prototypes, which matters most with many prototypes per
class. The neighbourhood range :math:`\gamma` shrinks during training
from ``gamma_init`` to ``gamma_final``; as :math:`\gamma \to 0` each model
reduces to its LVQ counterpart (for the models with ``lr_ratio``, when
``lr_ratio=1.0``). The RSLVQ-NG family is the exception, see its section
below.

The range is not trained: it is excluded from the optimizer and
multiplied by a fixed factor after every update, ``gamma_decay``, which
by default is chosen so that :math:`\gamma` reaches ``gamma_final`` at the
last update. ``gamma_init`` defaults to half the largest number of
prototypes per class, ``gamma_final`` to 0.01, and the fitted model holds
the last value as ``gamma_``. The rank weights are taken among the
prototypes of one class, so with one prototype per class (the default of
``n_prototypes_per_class``) these models have no cooperation and train
like their LVQ counterparts.

Three costs are available: the GLVQ cost (SNG, SRNG and the matrix
variants), cross-entropy over all classes (the CELVQ-NG family) and the
robust soft LVQ likelihood ratio (the RSLVQ-NG family).

Supervised Neural Gas (SNG)
---------------------------

The simplest Supervised Neural Gas variant. Combines GLVQ loss with Neural Gas
neighborhood cooperation using squared Euclidean distance. All same-class
prototypes are updated per sample, weighted by rank. When :math:`\gamma \to 0`,
SNG with ``lr_ratio=1.0`` recovers standard GLVQ.

.. code-block:: python

   from prosemble.models import SNG

   model = SNG(
       n_prototypes_per_class=3,
       gamma_init=5.0,         # initial neighborhood range
       gamma_final=0.01,       # final (narrower)
       lr_ratio=0.5,           # separate learning rates (Hammer et al. 2003)
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

Supervised Relevance Neural Gas (SRNG)
--------------------------------------

Combines GLVQ loss with Neural Gas neighborhood cooperation. All same-class
prototypes are updated per sample, weighted by rank. SRNG also learns
per-feature relevance weights (like GRLVQ).

.. code-block:: python

   from prosemble.models import SRNG

   model = SRNG(
       n_prototypes_per_class=3,
       gamma_init=5.0,        # initial neighborhood range
       gamma_final=0.01,      # final (narrower)
       lr_ratio=0.5,          # separate learning rates (Hammer et al. 2003)
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Inspect relevances (SRNG learns feature weights like GRLVQ)
   print(model.relevances_)

Supervised Matrix Neural Gas (SMNG, SCMNG, SLNG, STNG)
------------------------------------------------------

The SMNG family extends SRNG with matrix metric adaptation while keeping
Neural Gas neighborhood cooperation. All same-class prototypes participate
in the loss weighted by rank.

SNG, SRNG, SMNG, SCMNG, SLNG and STNG take a ``lr_ratio`` parameter
that controls separate learning rates for correct-class and wrong-class
prototypes (Hammer et al. 2003). Setting ``lr_ratio < 1.0`` makes the
update of the closest wrong-class prototype smaller than that of the
correct-class prototypes, as in eq. 2 of the paper. The parameters of the
distance (matrices, relevances, kernel widths) take the full gradient of
the cost, as in its eq. 3, whatever the ratio. The CELVQ-NG and RSLVQ-NG
families do not take it.

.. code-block:: python

   from prosemble.models import SMNG

   model = SMNG(
       n_prototypes_per_class=5,
       lr_ratio=0.5,   # wrong-class lr = 0.5 * correct-class lr
       max_iter=200,
       lr=0.01,
   )

The default is ``lr_ratio=0.5``, except for SCMNG, where it is 1.0. With
``lr_ratio=1.0`` correct and wrong-class prototypes receive equal
gradient magnitude. SCMNG also takes ``omega_lr``, a separate learning
rate for its matrices (default: ``lr``).

**SMNG** — Global Omega matrix (like GMLVQ + Neural Gas):

.. code-block:: python

   from prosemble.models import SMNG

   model = SMNG(
       n_prototypes_per_class=3,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix.shape)  # (n_features, n_features)

**SCMNG** — Per-class Omega matrices (like class-wise GMLVQ + Neural Gas):

.. code-block:: python

   from prosemble.models import SCMNG

   model = SCMNG(
       n_prototypes_per_class=3,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   print(model.omegas_.shape)  # (n_classes, n_features, latent_dim)

Each class shares a single :math:`\Omega_c` matrix, so cooperating same-class
prototypes contribute aligned gradients to the metric. This avoids the gradient
dilution of a global :math:`\Omega` (SMNG) while using fewer parameters than
per-prototype matrices (SLNG).

**SLNG** — Per-prototype Omega matrices (like LGMLVQ + Neural Gas):

.. code-block:: python

   from prosemble.models import SLNG

   model = SLNG(
       n_prototypes_per_class=3,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   print(model.omegas_.shape)  # (n_protos, n_features, latent_dim)

**STNG** — Per-prototype tangent subspaces (like GTLVQ + Neural Gas):

.. code-block:: python

   from prosemble.models import STNG

   model = STNG(
       n_prototypes_per_class=3,
       subspace_dim=2,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   print(model.omegas_.shape)  # (n_protos, n_features, subspace_dim)

``subspace_bound`` cuts each subspace to the part near its prototype, as
described for GTLVQ in :doc:`metric_learning`; there is no bound by
default.

Cross-Entropy Neural Gas (CELVQ-NG Family)
------------------------------------------

The CELVQ-NG family combines cross-entropy loss over all-class softmax logits
with Neural Gas rank-based neighborhood cooperation. Unlike SRNG (which uses
pairwise GLVQ :math:`\mu` cost), CELVQ-NG considers all classes simultaneously
via softmax, so every prototype receives gradient. ``predict_proba``
returns the softmax of the negative smallest distance of each class; these
probabilities are trained, not calibrated, and the family has no
``calibrate``.

Neural Gas cooperation replaces the hard per-class ``min`` pooling in CELVQ
with NG-weighted soft pooling: for each class, prototypes are ranked by
distance and weighted by :math:`h_k = \exp(-\text{rank} / \gamma)`. When
:math:`\gamma \to 0`, CELVQ-NG recovers standard CELVQ.

**CELVQ_NG** — Euclidean distance (base variant):

.. code-block:: python

   from prosemble.models import CELVQ_NG

   model = CELVQ_NG(
       n_prototypes_per_class=3,
       gamma_init=5.0,        # initial neighborhood range
       gamma_final=0.01,      # final (narrower)
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   proba = model.predict_proba(X_test)  # softmax over classes

**MCELVQ_NG** — Global Omega matrix metric learning:

.. code-block:: python

   from prosemble.models import MCELVQ_NG

   model = MCELVQ_NG(
       n_prototypes_per_class=3,
       latent_dim=2,          # project to 2D
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Learned metric matrices
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix)        # Omega @ Omega^T, not normalised

**LCELVQ_NG** — Per-prototype local Omega matrices:

.. code-block:: python

   from prosemble.models import LCELVQ_NG

   model = LCELVQ_NG(
       n_prototypes_per_class=2,
       latent_dim=2,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Each prototype has its own Omega_k
   print(model.omegas_.shape)  # (n_prototypes, n_features, latent_dim)

**TCELVQ_NG** — Tangent subspace distance:

.. code-block:: python

   from prosemble.models import TCELVQ_NG

   model = TCELVQ_NG(
       n_prototypes_per_class=2,
       subspace_dim=1,        # 1D invariance subspace
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   # Learned orthogonal tangent bases
   print(model.omegas_.shape)  # (n_prototypes, n_features, subspace_dim)

The tangent variant measures distance orthogonal to learned invariance
subspaces: :math:`d(x, w_k) = \|(I - \Omega_k \Omega_k^T)(x - w_k)\|^2`.
Best suited for high-dimensional data with invariance structure (images,
spectra, signals). It takes ``subspace_bound`` like GTLVQ
(:doc:`metric_learning`).

.. list-table:: CELVQ-NG Family Summary
   :header-rows: 1
   :widths: 20 30 25 25

   * - Model
     - Distance Metric
     - Learnable Parameters
     - Best For
   * - CELVQ_NG
     - Euclidean
     - Prototypes only
     - General-purpose, fast training
   * - MCELVQ_NG
     - :math:`\|\Omega^T(x-w)\|^2`
     - Global :math:`\Omega` matrix
     - Feature selection, dimensionality reduction
   * - LCELVQ_NG
     - :math:`\|\Omega_k^T(x-w_k)\|^2`
     - Per-prototype :math:`\Omega_k`
     - Heterogeneous feature spaces
   * - TCELVQ_NG
     - :math:`\|(I-\Omega_k\Omega_k^T)(x-w_k)\|^2`
     - Tangent bases :math:`\Omega_k`
     - High-dimensional data with invariances

Probabilistic LVQ with Neural Gas (RSLVQ-NG Family)
---------------------------------------------------

The RSLVQ-NG family combines RSLVQ's soft probabilistic assignment with
Neural Gas rank-based neighborhood cooperation. With one matrix per
prototype (LMRSLVQ_NG) the scores of the prototypes are not normalised
densities, so the assignment is not a Gaussian mixture there. All prototypes
participate in the loss, weighted by both their soft assignment and NG
rank.

The rank here is taken over all prototypes, not only those of the correct
class, so the two ends of the range differ from the other families. With a
large :math:`\gamma` all ranks weigh the same and the cost is the RSLVQ
cost. With a small :math:`\gamma` the weight sits on the nearest prototype
alone: a sample whose nearest prototype carries its class costs nothing,
and any other sample pulls its closest correct prototype and pushes the
nearest one. With a large ``gamma_init`` training therefore starts as
RSLVQ and ends with updates from the misclassified samples only. At the
default ``gamma_init`` (half the largest number of prototypes per class)
the nearest prototypes carry most of the weight from the start.

**RSLVQ_NG** — Euclidean distance (base variant):

.. code-block:: python

   from prosemble.models import RSLVQ_NG

   model = RSLVQ_NG(
       n_prototypes_per_class=3,
       sigma=1.0,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

**MRSLVQ_NG** — Global Omega matrix metric learning:

.. code-block:: python

   from prosemble.models import MRSLVQ_NG

   model = MRSLVQ_NG(
       n_prototypes_per_class=2,
       latent_dim=2,
       sigma=1.0,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

   # Learned metric matrices
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix)        # Omega @ Omega^T

**LMRSLVQ_NG** — Per-prototype local Omega matrices:

.. code-block:: python

   from prosemble.models import LMRSLVQ_NG

   model = LMRSLVQ_NG(
       n_prototypes_per_class=2,
       latent_dim=2,
       sigma=1.0,
       gamma_init=5.0,
       gamma_final=0.01,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)
