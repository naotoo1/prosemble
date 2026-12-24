Fuzzy Clustering
================

Prosemble provides 14 fuzzy clustering algorithms in JAX, and two hard
ones (HCM, KMeansPlusPlus). Most train in a compiled ``lax.scan`` loop;
IPCM, IPCM2, KIPCM and KIPCM2 run a Python loop over a compiled step, and
every model switches to the Python loop with ``callbacks`` (other than a
:ref:`progress bar <training-progress-bar>`), ``patience``,
``restore_best`` or ``plot_steps``. The fuzzy models share the ``fit`` /
``predict`` / ``predict_proba`` API; for PCM and KPCM ``predict_proba``
returns typicalities, whose rows do not sum to 1. KMeansPlusPlus has no
``save``, ``resume`` or ``initial_centroids``.

FCM — Fuzzy C-Means
-------------------

The baseline fuzzy clustering algorithm. Each sample has a membership
degree to every cluster, controlled by the fuzzifier :math:`m`.

.. code-block:: python

   from prosemble.models import FCM
   from prosemble.datasets import load_iris_jax

   dataset = load_iris_jax()
   X = dataset.input_data

   model = FCM(
       n_clusters=3,
       fuzzifier=2.0,       # m > 1; higher = fuzzier
       max_iter=100,
       epsilon=1e-5,        # convergence tolerance
       random_seed=42,
   )
   model.fit(X)

   # Hard labels
   labels = model.predict(X)

   # Fuzzy membership matrix U (n_samples x n_clusters)
   U = model.predict_proba(X)

   # Centroids
   print(model.centroids_.shape)      # (n_clusters, n_features)
   print(f"Iterations: {model.n_iter_}")
   print(f"Objective: {model.objective_:.4f}")

PCM — Possibilistic C-Means
---------------------------

Relaxes the FCM constraint that membership rows sum to 1. Each membership
value represents a "typicality" — how typical a sample is for a cluster,
independent of other clusters.

.. code-block:: python

   from prosemble.models import PCM

   model = PCM(
       n_clusters=3,
       fuzzifier=2.0,
       max_iter=100,
       init_method='fcm',   # initialize from FCM solution
   )
   model.fit(X)

FPCM — Fuzzy Possibilistic C-Means
----------------------------------

Maintains **two** membership matrices simultaneously:

- **U** (fuzzy): rows sum to 1, standard FCM constraint
- **T** (typicality): columns sum to 1 (Pal, Pal & Bezdek, 1997)

.. code-block:: python

   from prosemble.models import FPCM

   model = FPCM(
       n_clusters=3,
       fuzzifier=2.0,       # controls U fuzziness
       eta=2.0,             # controls T fuzziness
       max_iter=100,
   )
   model.fit(X)

   print(model.U_.shape)   # fuzzy membership
   print(model.T_.shape)   # typicality

PFCM — Possibilistic Fuzzy C-Means
----------------------------------

Combines FCM and PCM with explicit weighting parameters ``a`` and ``b``.

.. code-block:: python

   from prosemble.models import PFCM

   model = PFCM(
       n_clusters=3,
       fuzzifier=2.0,
       eta=2.0,
       a=1.0,               # weight for FCM term
       b=1.0,               # weight for PCM term
       max_iter=100,
   )
   model.fit(X)

AFCM — Adaptive Fuzzy C-Means
-----------------------------

Combines FCM memberships :math:`U` with exponential typicalities
:math:`T`, each cluster with its own scale :math:`\gamma_j` (``k``
scales it). The centroids are computed from :math:`aU^m + bT`, with the
weights ``a`` and ``b``. The fitted model has ``U_``, ``T_`` and
``gamma_``.

.. code-block:: python

   from prosemble.models import AFCM

   model = AFCM(n_clusters=3, fuzzifier=2.0, max_iter=100)
   model.fit(X)

HCM — Hard C-Means
------------------

Crisp (non-fuzzy) clustering. Equivalent to K-Means but implemented in
the prosemble framework with ``lax.scan`` training.

.. code-block:: python

   from prosemble.models import HCM

   model = HCM(n_clusters=3, max_iter=100)
   model.fit(X)
   labels = model.predict(X)  # hard labels only

KMeans++ — Smart Initialization
-------------------------------

K-Means with the K-Means++ initialization algorithm for better convergence.

.. code-block:: python

   from prosemble.models import KMeansPlusPlus

   model = KMeansPlusPlus(n_clusters=3, max_iter=100, random_seed=42)
   model.fit(X)

IPCM / IPCM2 — Improved PCM
---------------------------

Two-phase algorithms that improve PCM and avoid coincident clusters.
Every iteration updates the typicalities, the memberships and the
centroids; the two phases run one after the other and differ only in how
the scale :math:`\gamma` of each cluster is computed, first from the
memberships alone, then from memberships and typicalities. ``max_iter``
applies to each phase, so the training can run up to twice ``max_iter``
iterations, and ``n_iter_`` counts those of the first phase only. The
option ``tipifier`` (default 2.0, greater than 1) is the exponent on
the typicalities, as ``fuzzifier`` is on the memberships.

``predict`` of IPCM returns the cluster of the largest membership. IPCM2
and KIPCM2 return the cluster of the largest typicality, which can differ
from the largest value of ``predict_proba``: far from a cluster, the cost
in their memberships no longer grows with the distance.

.. code-block:: python

   from prosemble.models import IPCM, IPCM2

   model = IPCM(n_clusters=3, fuzzifier=2.0, max_iter=100)
   model.fit(X)

Kernel Variants
---------------

Kernel variants (prefix ``K``) operate in kernel-induced feature space
using Gaussian kernels, enabling nonlinear cluster boundaries.

.. code-block:: python

   from prosemble.models import KFCM, KPCM, KFPCM, KPFCM, KAFCM, KIPCM, KIPCM2

   model = KFCM(
       n_clusters=3,
       fuzzifier=2.0,
       sigma=1.0,           # Gaussian kernel bandwidth
       max_iter=100,
   )
   model.fit(X)

All kernel variants accept a ``sigma`` parameter controlling the kernel
bandwidth. Smaller sigma = sharper kernel (more local), larger sigma = smoother.

.. list-table:: Kernel Variants
   :header-rows: 1
   :widths: 20 40 40

   * - Model
     - Base Algorithm
     - Key Difference
   * - ``KFCM``
     - FCM
     - Kernel fuzzy membership
   * - ``KPCM``
     - PCM
     - Kernel possibilistic membership
   * - ``KFPCM``
     - FPCM
     - Kernel fuzzy + typicality
   * - ``KPFCM``
     - PFCM
     - Kernel possibilistic-fuzzy
   * - ``KAFCM``
     - AFCM
     - Kernel adaptive FCM
   * - ``KIPCM``
     - IPCM
     - Kernel improved PCM
   * - ``KIPCM2``
     - IPCM2
     - Kernel improved PCM (variant 2)

Common Patterns
---------------

The patterns below hold for the 14 fuzzy models; KMeansPlusPlus takes
neither ``resume`` nor ``initial_centroids``.

**Resume training:**

.. code-block:: python

   model.fit(X)
   model.fit(X, resume=True)  # continue from the fitted centroids

**Custom initial centroids:**

.. code-block:: python

   import jax.numpy as jnp
   initial = jnp.array([[5.0, 3.5, 1.4, 0.2],
                         [6.3, 2.8, 5.1, 1.5],
                         [5.8, 2.7, 4.2, 1.3]])
   model.fit(X, initial_centroids=initial)

**Objective history:**

.. code-block:: python

   import matplotlib.pyplot as plt
   # The history has max_iter entries; those after n_iter_ only repeat the
   # last state and are not objectives of the returned model.
   history = model.get_objective_history()[:model.n_iter_]
   plt.plot(history)
   plt.xlabel('Iteration')
   plt.ylabel('Objective')
   plt.title('Convergence')

**Fitted attributes** (after ``fit``):

- ``model.centroids_`` — cluster centers
- ``model.U_`` — fuzzy membership matrix (all fuzzy models except PCM
  and KPCM)
- ``model.T_`` — typicality matrix (every model with "P" in its name, and
  AFCM, KAFCM)
- ``model.gamma_`` — scale of each cluster (the models with typicalities
  except FPCM and KFPCM)
- ``model.labels_`` — the hard assignment (HCM)
- ``model.n_iter_`` — iterations run (first phase only for the IPCM
  family)
- ``model.objective_`` — final objective value
- ``model.get_objective_history()`` — objective per iteration, padded to
  ``max_iter`` entries in the compiled loop; ``objective_history_`` holds
  the same array but is ``None`` for FCM, PFCM and KMeansPlusPlus

The PCM-type models have the option ``k``, a factor on the cluster scale
:math:`\gamma`. PCM starts by default from the FCM result
(``init_method='fcm'``); its first step then often changes the centroids
by less than ``epsilon``, so it returns the FCM centroids after one
iteration.
