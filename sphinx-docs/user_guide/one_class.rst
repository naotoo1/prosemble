One-Class Classification
========================

Prosemble provides one-class classification models in four families,
all implemented in JAX; except for ``OCRiemannianRSLVQ``, whose default is
``use_scan=False``, they train with a compiled ``lax.scan`` loop by
default. They follow the same ``fit`` / ``predict`` /
``decision_function`` / ``predict_with_reject`` API. The one-class models
with a kernel distance (``OCDKGLVQ`` and its relatives) are described in
:doc:`kernels`; ``OCAlignmentDensity`` for time series has an API of its
own (see :doc:`time_series`).

The OC-GLVQ, OC-RSLVQ and SVQ-OCC families learn per-prototype
**visibility thresholds** :math:`\theta_k` that define the boundary
between target (normal) and non-target (outlier) samples.  The
contrastive soft models at the end of this guide instead learn a density
of the target class.

The threshold models of the OC-GLVQ and OC-RSLVQ families, with their
neural-gas versions and ``OCDKGLVQ``, ``OCDKGRLVQ`` and ``OCDKGMLVQ``,
need labelled outliers in ``y``. For a normal sample the cost falls as
its threshold grows, and only outliers pull a threshold back. Fitted to
normal samples alone, the thresholds grow for as long as training runs,
until the model accepts every sample; ``fit`` warns when ``y`` holds no
outliers. To learn from normal samples alone, use the contrastive soft
models.

OC-GLVQ — Baseline
------------------

One-Class Generalized Learning Vector Quantization. Replaces the standard
GLVQ competing distance :math:`d^-` with learned per-prototype visibility
thresholds :math:`\theta_k`. Only the nearest prototype contributes to
the loss.

.. code-block:: python

   import jax.numpy as jnp
   from prosemble.datasets import load_iris_jax
   from prosemble.models import OCGLVQ

   # Load data — treat class 0 as target, rest as outliers
   dataset = load_iris_jax()
   X, y_raw = dataset.input_data, dataset.labels
   y = jnp.where(y_raw == 0, 0, 1).astype(jnp.int32)

   model = OCGLVQ(
       n_prototypes=3,
       target_label=0,          # target (normal) class label
       beta=10.0,               # steepness of decision_function
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   # Hard labels
   preds = model.predict(X)

   # Decision scores in [0, 1] — higher = more target-like
   scores = model.decision_function(X)

   # Predict with reject option
   preds = model.predict_with_reject(X, upper=0.7, lower=0.3)
   # Returns: 0 (target), 1 (outlier), -1 (uncertain/rejected)

   # Learned thresholds
   print(model.thetas_)           # (n_prototypes,)
   print(model.visibility_radii)  # same as thetas_

The thresholds are compared with the squared distance, so a prototype
accepts the ball of radius :math:`\sqrt{\theta_k}` around it. ``beta``
sets the steepness of ``decision_function``. It enters the training cost
only when ``transfer_fn=sigmoid_beta`` is given: by default the transfer
function is the identity, and ``beta`` does not change the trained model.

OCGRLVQ — Feature Relevances
----------------------------

Adds per-feature relevance weights :math:`\lambda_j` that reveal which
features matter for target-vs-outlier separation.

.. code-block:: python

   from prosemble.models import OCGRLVQ

   model = OCGRLVQ(
       n_prototypes=3,
       target_label=0,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X, y)

   # Inspect learned relevances
   print(model.relevances_)  # shape: (n_features,), sums to 1

OCGMLVQ — Matrix Metric Learning
--------------------------------

Learns a global linear transformation :math:`\Omega` such that distance
is :math:`d(x, w) = \|\Omega^T(x - w)\|^2`. Captures feature correlations.

.. code-block:: python

   from prosemble.models import OCGMLVQ

   model = OCGMLVQ(
       n_prototypes=3,
       latent_dim=2,            # project to 2D
       target_label=0,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X, y)

   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix.shape)  # Omega @ Omega^T

.. _oc-irma:

Which directions tell the outliers apart: IRMA with OCGMLVQ
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The metric of one OCGMLVQ tends to rest on a few directions, so features
that set the outliers apart along another direction look irrelevant.
:class:`IRMA` (see :ref:`irma`) runs with an OCGMLVQ in every round: each
round has to tell normal samples from labelled outliers without the
directions of the rounds before, and the rounds end when that is no
longer better than chance (balanced accuracy 1/2). The procedure is the
one Lövdal and Biehl (2024) describe for GMLVQ; running it with a
one-class model is an extension of it.

.. code-block:: python

   from prosemble.models import IRMA, OCGMLVQ

   model = IRMA(estimator=OCGMLVQ(n_prototypes=1, lr=0.05, max_iter=1000))
   model.fit(X, y)                    # normal samples and labelled outliers
   model.round_accuracies_            # normal against outlier, round by round
   model.relevances_                  # combined over the rounds, sums to 1
   model.round_model(2)               # the OCGMLVQ of round 2

The fitted model is an OCGMLVQ with the combined metric, so ``predict``,
``decision_function``, saving and ONNX export work as for OCGMLVQ, and
:func:`~prosemble.core.vis.plot_irma_directions` shows the rounds as
normal against outlier.

- **Labelled outliers are needed**, at least two, and they may carry
  several labels. Without them ``fit`` raises an error.
- **Train every round until its map has settled.** With the defaults of
  OCGMLVQ (100 steps at ``lr=0.01``) it usually has not, and the next
  rounds then report what the unfinished one left, spread over features
  without information. On data in which the outliers differ along two
  features out of six, the settled rounds find those two and stop at the
  third (relevance 0.97 on the two); after 100 steps the rounds ran on
  for six and gave a noise feature a relevance of 0.21.
- **Outliers inside the normal region.** OCGMLVQ accepts a sample within
  a radius of its nearest prototype. A direction along which outliers lie
  between groups of normal samples is found only if there are prototypes
  for the groups; with one prototype it is not found and the rounds can
  stop before it. Use more prototypes when the normal class has groups.
- **The directions describe the outliers in the training data.** An
  outlier of another kind can differ along a direction no round reported.
- **Use OCGMLVQ to detect.** On eight datasets with labelled anomalies
  the combined classifier was more accurate than one OCGMLVQ on some and
  less on others (from +0.04 to -0.10 in balanced accuracy); IRMA is for
  understanding where the outliers differ.

OCLGMLVQ — Local Metrics
------------------------

Each prototype gets its own :math:`\Omega_k` matrix, allowing different
regions of the feature space to use different metrics.

.. code-block:: python

   from prosemble.models import OCLGMLVQ

   model = OCLGMLVQ(
       n_prototypes=3,
       latent_dim=2,
       target_label=0,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X, y)

   print(model.omegas_.shape)  # (n_prototypes, n_features, latent_dim)

OCGTLVQ — Tangent Distance
--------------------------

Learns per-prototype invariance subspaces. The tangent distance measures
distance only in directions orthogonal to the invariance subspace:
:math:`d(x, w_k) = \|(I - \Omega_k \Omega_k^T)(x - w_k)\|^2`.

.. code-block:: python

   from prosemble.models import OCGTLVQ

   model = OCGTLVQ(
       n_prototypes=3,
       subspace_dim=2,          # tangent subspace dimension
       target_label=0,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X, y)

``subspace_bound`` cuts each subspace to the part near its prototype (the
restricted tangent distance, see GTLVQ in
:doc:`classification/metric_learning`). ``OCGTLVQ_NG`` and ``SVQOCC_T``
take it as well. There is no bound by default: on wine and on the
handwritten digits, one class against the rest, bounds of 1 and 3 did not
move the AUROC of the three models by more than the spread between runs.

OC-GLVQ with Neural Gas
~~~~~~~~~~~~~~~~~~~~~~~

Neural Gas variants replace hard nearest-prototype selection with
rank-based neighborhood cooperation. All prototypes contribute, weighted
by :math:`h_k = \exp(-\text{rank}_k / \gamma)`. Gamma decays from broad
to sharp during training.

.. code-block:: python

   from prosemble.models import OCGLVQ_NG

   model = OCGLVQ_NG(
       n_prototypes=3,
       target_label=0,
       gamma_init=5.0,          # initial neighborhood range
       gamma_final=0.01,        # final (narrower)
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   print(f"Final gamma: {model.gamma_:.4f}")

All five OC-GLVQ metric variants have NG counterparts:

.. list-table:: OC-GLVQ Neural Gas Variants
   :header-rows: 1
   :widths: 30 30 40

   * - Model
     - Base
     - Metric
   * - ``OCGLVQ_NG``
     - OCGLVQ
     - Euclidean
   * - ``OCGRLVQ_NG``
     - OCGRLVQ
     - Per-feature relevance
   * - ``OCGMLVQ_NG``
     - OCGMLVQ
     - Global :math:`\Omega`
   * - ``OCLGMLVQ_NG``
     - OCLGMLVQ
     - Per-prototype :math:`\Omega_k`
   * - ``OCGTLVQ_NG``
     - OCGTLVQ
     - Tangent subspace

OC-RSLVQ — Probabilistic One-Class
----------------------------------

One-Class Robust Soft LVQ. Replaces hard nearest-prototype selection with
soft responsibilities. All prototypes contribute,
weighted by proximity: :math:`p(k|x) = \text{softmax}(-d_k / 2\sigma^2)`.

.. code-block:: python

   from prosemble.models import OCRSLVQ

   model = OCRSLVQ(
       sigma=1.0,               # Gaussian bandwidth
       n_prototypes=3,
       target_label=0,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   # Decision scores
   scores = model.decision_function(X)
   mean_target = float(jnp.mean(scores[y == 0]))
   mean_outlier = float(jnp.mean(scores[y == 1]))
   print(f"Mean target score:  {mean_target:.4f}")
   print(f"Mean outlier score: {mean_outlier:.4f}")

   # Predict with reject option
   preds = model.predict_with_reject(X, upper=0.7, lower=0.3)

OCMRSLVQ — Matrix Metric
------------------------

Combines OC-RSLVQ's soft Gaussian weighting with a global :math:`\Omega`
projection matrix.

.. code-block:: python

   from prosemble.models import OCMRSLVQ

   model = OCMRSLVQ(
       sigma=1.0,
       n_prototypes=3,
       target_label=0,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   print(f"Omega shape: {model.omega_matrix.shape}")
   print(f"Lambda (relevance matrix):\n{model.lambda_matrix}")

OCLMRSLVQ — Local Matrix Metric
-------------------------------

Per-prototype :math:`\Omega_k` matrices with soft Gaussian weighting.

.. code-block:: python

   from prosemble.models import OCLMRSLVQ

   model = OCLMRSLVQ(
       sigma=1.0,
       n_prototypes=3,
       latent_dim=2,
       target_label=0,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   print(model.omegas_.shape)  # (n_prototypes, n_features, latent_dim)

OC-RSLVQ with Neural Gas
~~~~~~~~~~~~~~~~~~~~~~~~

Combines soft responsibilities with Neural Gas rank-based cooperation.
Prototype weights are the product of responsibility and NG rank:
:math:`w_k = p(k|x) \cdot h_k / \sum_j p(j|x) \cdot h_j`.

.. code-block:: python

   from prosemble.models import OCRSLVQ_NG

   model = OCRSLVQ_NG(
       sigma=1.0,
       n_prototypes=3,
       target_label=0,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   print(f"Final loss: {model.loss_:.4f}")
   print(f"Final gamma: {model.gamma_:.4f}")

.. list-table:: OC-RSLVQ Neural Gas Variants
   :header-rows: 1
   :widths: 30 30 40

   * - Model
     - Base
     - Metric
   * - ``OCRSLVQ_NG``
     - OCRSLVQ
     - Euclidean
   * - ``OCMRSLVQ_NG``
     - OCMRSLVQ
     - Global :math:`\Omega`
   * - ``OCLMRSLVQ_NG``
     - OCLMRSLVQ
     - Per-prototype :math:`\Omega_k`

Matrix NG variants add ``latent_dim``:

.. code-block:: python

   from prosemble.models import OCMRSLVQ_NG, OCLMRSLVQ_NG

   # Global omega + Gaussian + NG
   model = OCMRSLVQ_NG(
       sigma=1.0,
       latent_dim=2,
       n_prototypes=3,
       target_label=0,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   print(f"Omega shape: {model.omega_matrix.shape}")
   print(f"Final gamma: {model.gamma_:.4f}")

SVQ-OCC — Dual-Objective One-Class
----------------------------------

Supervised Vector Quantization One-Class Classification. Balances two
objectives:

- **R cost**: Neural Gas representation learning on target data
- **C cost**: Classification cost via per-prototype responsibilities

Total loss: :math:`E = \alpha \cdot R + (1 - \alpha) \cdot C`

.. code-block:: python

   from prosemble.models import SVQOCC

   model = SVQOCC(
       n_prototypes=3,
       target_label=0,
       alpha=0.5,               # balance: R vs C cost
       cost_function='contrastive',
       response_type='gaussian',
       sigma=0.1,               # Heaviside sigmoid sharpness
       gamma_resp=1.0,          # response bandwidth
       lambda_init=5.0,         # initial NG lambda
       lambda_final=0.01,       # final NG lambda
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X, y)

   scores = model.decision_function(X)
   preds = model.predict(X)

**Cost functions** (``cost_function``):

- ``'contrastive'`` — contrastive score (default)
- ``'brier'`` — Brier score
- ``'cross_entropy'`` — cross-entropy loss

**Response types** (``response_type``):

- ``'gaussian'`` — :math:`p_k = \text{softmax}(-\gamma \cdot d_k)` (default)
- ``'student_t'`` — :math:`p_k \propto (1 + d_k / \nu)^{-(\nu+1)/2}`
- ``'uniform'`` — :math:`p_k = 1/K`

SVQ-OCC and its variants need labelled outliers in ``y`` as well: only
outliers tell the classification cost where to place the thresholds.
Without them the contrastive cost does not change at all, so the
thresholds keep their start values, and the other costs let them grow.
The variants with a learned metric can then adapt it until outliers are
accepted too, because nothing in the training data speaks against it. The
fixed scale of the matrices of SVQOCC_M and SVQOCC_LM (below) limits this,
but does not rule it out.
``fit`` warns when ``y`` holds no outliers.

SVQ-OCC Metric Variants
~~~~~~~~~~~~~~~~~~~~~~~

Like the OC-GLVQ family, SVQ-OCC has metric-adapted variants:

.. list-table:: SVQ-OCC Variants
   :header-rows: 1
   :widths: 25 35 40

   * - Model
     - Metric
     - Key Parameter
   * - ``SVQOCC``
     - Euclidean
     - —
   * - ``SVQOCC_R``
     - Per-feature relevance
     - ``relevances_``
   * - ``SVQOCC_M``
     - Global :math:`\Omega`
     - ``latent_dim``
   * - ``SVQOCC_LM``
     - Per-prototype :math:`\Omega_k`
     - ``latent_dim``
   * - ``SVQOCC_T``
     - Tangent subspace
     - ``subspace_dim``

.. code-block:: python

   from prosemble.models import SVQOCC_R, SVQOCC_M, SVQOCC_LM, SVQOCC_T

   # Relevance variant
   model = SVQOCC_R(n_prototypes=3, target_label=0, max_iter=100, lr=0.01)
   model.fit(X, y)
   print(model.relevances_)      # (n_features,)

   # Matrix variant
   model = SVQOCC_M(n_prototypes=3, target_label=0, latent_dim=2,
                     max_iter=100, lr=0.01)
   model.fit(X, y)
   print(model.omega_matrix.shape)

SVQOCC_M and SVQOCC_LM hold the scale of their matrices fixed
(``normalize_metric=True`` by default; see
:doc:`classification/metric_learning`). The cost of SVQ-OCC does not fix
that scale, and without the rescaling the matrices shrink as training goes
on. At zero every distance is zero and every sample is accepted, and the
gradient vanishes there, so training does not leave it: on 4-D Gaussian
data with labelled outliers, SVQOCC_LM with the Brier cost (3000 steps,
``lr=0.05``) reached a zero matrix and accepted all outliers. With the
fixed scale it accepted 5 %. On iris, wine, breast cancer and digits (each
of three classes as the normal class, 5-fold cross-validation, 100, 1000
and 3000 steps) the fixed scale raised the mean balanced accuracy with the
contrastive cost, by 0.02 to 0.06, and left it unchanged with the Brier
cost. ``normalize_metric=False`` gives the free scale.

Contrastive Soft Models — One-Class Density by Contrast
-------------------------------------------------------

One-class versions of the soft models of the differentiable-kernel,
Wasserstein and Riemannian families.  The target class is described by
an unnormalised mixture density over its prototypes,

.. math::

   p_T(x) = \sum_{k \in T} \exp\left(b_k - \frac{d_k(x)}{2\sigma^2}\right),

where :math:`d_k` is the distance of the family and the offsets
:math:`b_k` are learned.  The model is trained to tell target samples
from samples of a known **reference distribution** :math:`q`, drawn
:math:`\nu` times as often (noise-contrastive estimation), where
:math:`\nu` is the argument ``noise_ratio`` (the argument ``nu`` is
something else, the fraction of training targets that ``predict``
rejects):

.. math::

   P(\text{target} \mid x) = \frac{p_T(x)}{p_T(x) + p_O(x) + \nu\, q(x)}

At the optimum :math:`p_T` is proportional to the density of the target
class, whatever the reference is.  The offsets take the place of the
normalising constants, which these distances do not have in closed form.

Two consequences set these models apart from the threshold models above:

- **They can be fitted to target samples alone.**  The cost has a finite
  optimum without outliers; nothing is gained by accepting everything.
- **Labelled outliers get prototypes of their own** (:math:`p_O` above).
  Near known outliers the score is a likelihood ratio between the two
  groups; elsewhere it is the density of the target class, so outliers of
  a kind never seen in training are still rejected.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Distance
     - Model
   * - Gaussian kernel, one bandwidth per prototype
     - ``OCDKRSLVQ``
   * - 2-Wasserstein to Gaussian prototypes
     - ``OCWRSLVQ``
   * - Riemannian (SO(n), SPD(n), Grassmannian, Poincaré ball)
     - ``OCRiemannianRSLVQ``

.. code-block:: python

   from prosemble.models import OCDKRSLVQ

   # Targets only
   model = OCDKRSLVQ(
       n_prototypes=3,
       noise_ratio=5,       # reference samples per target sample
       noise_scale=2.5,     # width of the reference relative to the targets
       nu=0.05,             # fraction of training targets that predict rejects
       max_iter=300,
       lr=0.02,
   )
   model.fit(X_target)

   log_density = model.score_samples(X_test)     # up to a constant
   scores = model.decision_function(X_test)      # in (0, 1), boundary at 0.5
   labels = model.predict(X_test)

   # With a few labelled outliers
   model = OCDKRSLVQ(n_prototypes=3, n_outlier_prototypes=3, target_label=0,
                     max_iter=300, lr=0.02)
   model.fit(X_train, y_train)      # y: 0 for targets, anything else for outliers

``predict`` accepts a sample when :math:`p_T(x) \ge p_O(x) + c`, and the
level :math:`c` (``threshold_``) is chosen so that a fraction ``nu`` of the
training targets fails this test. A target where the outlier density is
the larger fails it at any level, so with labelled outliers the fraction
of rejected training targets can be larger than ``nu``.

The reference distribution is a Gaussian with independent features around
the target samples for the kernel and Wasserstein models.  On manifolds
it is the uniform distribution on SO(n) and the Grassmannian, and a
Gaussian in the tangent space at a centre of the targets, mapped by the
exponential map, on SPD(n) and in the Poincaré ball:

.. code-block:: python

   from prosemble.models import OCRiemannianRSLVQ
   from prosemble.core.manifolds import SPD

   model = OCRiemannianRSLVQ(manifold=SPD(4), n_prototypes=3,
                             max_iter=150, lr=0.02)
   model.fit(X_target)
   scores = model.decision_function(X_test)

Like the supervised Riemannian models, ``OCRiemannianRSLVQ`` takes each
point as a flattened row: here ``X_target`` has shape ``(n, 16)`` for
4 × 4 matrices.

**Choosing a model.**  ``OCDKRSLVQ`` has one kernel bandwidth per
prototype, which lets a group of labelled outliers be narrower than the
target class around it.  ``OCWRSLVQ`` uses one width for all prototypes
and gives each a learned weight through its variance.

**Correlated features.**  ``OCDKRSLVQ`` and ``OCWRSLVQ`` learn no weights
for the features or their combinations. A sample whose single values are
all normal, but which breaks the relation between correlated features, can
therefore be accepted. Decorrelate the data first: ``StandardScaler``,
``PCA`` with all components, and a second ``StandardScaler`` in a
``Pipeline``:

.. code-block:: python

   import numpy as np
   from prosemble.core import PCA, Pipeline, StandardScaler
   from prosemble.models import OCDKRSLVQ

   # Six sensors that follow two causes
   rng = np.random.default_rng(0)
   mixing = rng.normal(size=(2, 6))
   X = rng.normal(size=(1300, 2)) @ mixing + 0.2 * rng.normal(size=(1300, 6))
   X_target, X_normal = X[:300], X[300:]

   # Every single value is normal, the relation between the sensors is not
   X_fault = np.stack([rng.permutation(sensor) for sensor in X_normal.T], axis=1)

   detector = Pipeline([
       ('scale', StandardScaler()),
       ('rotate', PCA(n_components=6)),
       ('whiten', StandardScaler()),
       ('model', OCDKRSLVQ(n_prototypes=3, nu=0.05, max_iter=300, lr=0.02)),
   ])
   detector.fit(X_target)

   # Fitted without labels, 0 is a target and 1 an outlier
   print((detector.predict(X_normal) == 1).mean())    # false alarms
   print((detector.predict(X_fault) == 1).mean())     # faults found

Common Patterns
---------------

**Data preparation** — one-class models take the label of the target
class as ``target_label``; every other label counts as outlier. Without
``target_label`` the most frequent label is taken as the target, so give
it explicitly when outliers are the majority, as in this example:

.. code-block:: python

   import jax.numpy as jnp
   from prosemble.datasets import load_iris_jax

   dataset = load_iris_jax()
   X, y_raw = dataset.input_data, dataset.labels
   y = jnp.where(y_raw == 0, 0, 1).astype(jnp.int32)

**Decision function** — all models return scores in [0, 1]:

.. code-block:: python

   scores = model.decision_function(X)
   # Higher score = more target-like
   # Lower score = more outlier-like

**Reject option** — three-way classification:

.. code-block:: python

   preds = model.predict_with_reject(X, upper=0.7, lower=0.3)
   # 0: accepted (target)
   # 1: rejected (outlier)
   # -1: uncertain (between lower and upper)

**Resume training:**

.. code-block:: python

   model.fit(X, y)
   model.fit(X, y, resume=True)  # continue from the fitted state

**Fitted attributes** (after ``fit``):

- ``model.prototypes_`` — prototype positions
- ``model.thetas_`` — per-prototype visibility thresholds (squared
  distance units)
- ``model.n_iter_`` — number of iterations run
- ``model.loss_`` — final loss value
- ``model.loss_history_`` — loss per iteration
- ``model.visibility_radii`` — same as ``thetas_``

The contrastive models (``OCDKRSLVQ``, ``OCWRSLVQ``,
``OCRiemannianRSLVQ``) have no ``thetas_`` or ``visibility_radii``; they
hold the learned offsets as ``bias_`` and the decision level as
``threshold_``.

**NG-specific attributes**:

- ``model.gamma_`` — final neighbourhood range (OC-\*-NG models)
- ``model.lambda_`` — final neighbourhood range (SVQ-OCC models)

**Matrix-specific attributes** (M / LM variants):

- ``model.omega_matrix`` — learned :math:`\Omega` projection
- ``model.lambda_matrix`` — :math:`\Omega \Omega^T`, not normalised
- ``model.omegas_`` — per-prototype :math:`\Omega_k` (local variants)

Time series
-----------

For one class of time series, :class:`OCAlignmentDensity` gives each
series its log density under a model of monotone alignments to prototype
series; see :doc:`time_series`.
