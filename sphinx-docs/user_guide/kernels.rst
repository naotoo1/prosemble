Differentiating Kernel Models
=============================

Differentiating kernel models replace Euclidean distances with **kernel-induced
distances** in prototype-based learning. The kernel parameters are adapted via
gradient descent alongside the prototypes, enabling the model to learn an
optimal non-linear similarity measure from data.

Mathematical Background
-----------------------

Gaussian Kernel Distance
~~~~~~~~~~~~~~~~~~~~~~~~

For a Gaussian kernel with bandwidth :math:`\sigma`:

.. math::

   \kappa(x, w) = \exp\!\left(-\frac{\|x - w\|^2}{2\sigma^2}\right)

the induced distance in feature space is:

.. math::

   d_\kappa^2(x, w) = \|\phi(x) - \phi(w)\|^2
                     = 2\bigl(1 - \kappa(x, w)\bigr)
                     = 2\left(1 - \exp\!\left(
                         -\frac{\|x - w\|^2}{2\sigma^2}
                       \right)\right)

This distance is bounded in :math:`[0, 2]` regardless of input magnitude,
making it naturally robust to outliers. The bound has a price: in float32
the distance is exactly 2 once :math:`\|x - w\|` exceeds about six
bandwidths. A sample that far from every prototype has equal distances to
all of them. Since :math:`2(1 - e^{-s})` increases with
:math:`s = \|x - w\|^2 / 2\sigma^2` and is the same function for every
prototype, the nearest prototype in the kernel distance is the one with
the smallest :math:`s`, and :math:`s` does not round to a constant. The
hard kernel models take their winners on it: ``predict``, the nearest
prototype of the one-class models, ``prototype_win_ratios``, the
best-matching unit of DKKohonenSOM and the ONNX graphs. A far sample
therefore goes to its nearest prototype. ``predict_proba`` and the
confidence of the reject option come from the distances, so they stay
uninformative there; the soft models give such a sample equal
posteriors.

Relevance-Weighted Kernel Distance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adding per-feature relevance weights :math:`\lambda_j = \text{softmax}(\text{relevances})_j`:

.. math::

   d_\kappa^2(x, w_k) = 2\left(1 - \exp\!\left(
       -\frac{\sum_j \lambda_j (x_j - w_{kj})^2}{2\sigma_k^2}
   \right)\right)

This combines feature selection with kernel distance, identifying which
input dimensions are most important for classification.

Exponential Kernel Distance
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The exponential kernel uses a learned transformation matrix
:math:`\hat\Lambda = \hat\Omega \hat\Omega^T`:

.. math::

   \kappa_{\exp}(x, w) = \exp\!\bigl(x^T \hat\Lambda\, w\bigr)

Unlike the Gaussian kernel, :math:`\kappa_{\exp}(v, v) \neq 1`, so the full
three-term distance formula is required:

.. math::

   d_\kappa^2(x, w) = \exp\!\bigl(x^T \hat\Lambda\, x\bigr)
                    + \exp\!\bigl(w^T \hat\Lambda\, w\bigr)
                    - 2\exp\!\bigl(x^T \hat\Lambda\, w\bigr)

The exponents grow with the size of :math:`x`, and :math:`\exp` overflows
float32 above 88, so the models with this kernel (DKGMLVQ, DKGMLVQ_NG,
OCDKGMLVQ, OCDKGMLVQ_NG) need standardised data, centred and on unit
scale; on iris multiplied by 10, DKGMLVQ diverges. The kernel also depends
on where the origin is. The Riemannian models with this kernel clip the
exponent at 20.


Supervised Models
-----------------

DKGLVQ
~~~~~~

Differentiating Kernel GLVQ. Each prototype :math:`w_k` has a learnable
bandwidth :math:`\sigma_k` adapted via gradient descent.

.. code-block:: python

   from prosemble.models import DKGLVQ
   from prosemble.datasets import load_iris_jax

   dataset = load_iris_jax()
   X, y = dataset.input_data, dataset.labels

   model = DKGLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       sigma_init='median',   # per-class median distance initialization
       sigma_min=1e-3,        # prevent bandwidth collapse
       random_seed=42,
   )
   model.fit(X, y)

   preds = model.predict(X)
   print(f"Accuracy: {(preds == y).mean():.2%}")
   print(f"Learned bandwidths: {model.kernel_bandwidths}")

The ``sigma_init`` parameter controls initialization:

- ``'median'`` (default): per-class median distance from prototype to class members
- ``'mean'``: per-class mean distance
- ``float``: fixed value for all prototypes

DKGRLVQ
~~~~~~~

Differentiating Kernel GRLVQ. Combines per-feature relevance weighting
with per-prototype kernel bandwidth adaptation.

.. code-block:: python

   from prosemble.models import DKGRLVQ

   model = DKGRLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       sigma_init='median',
       sigma_min=1e-3,
       random_seed=42,
   )
   model.fit(X, y)

   preds = model.predict(X)
   print(f"Accuracy: {(preds == y).mean():.2%}")
   print(f"Relevance profile: {model.relevance_profile}")
   print(f"Learned bandwidths: {model.kernel_bandwidths}")

The ``relevance_profile`` property returns the normalized feature relevance
weights :math:`\lambda = \text{softmax}(\text{relevances})`, identifying
which features are most discriminative.

DKGMLVQ
~~~~~~~

Differentiating Kernel GMLVQ with the exponential kernel. Learns a global
transformation matrix :math:`\hat\Omega` of shape ``(d, latent_dim)``.

.. code-block:: python

   from prosemble.models import DKGMLVQ

   model = DKGMLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       latent_dim=None,          # defaults to input dim
       omega_hat_scale=0.1,      # small init prevents exp overflow
       random_seed=42,
   )
   model.fit(X, y)

   preds = model.predict(X)
   print(f"Omega hat shape: {model.omega_hat_matrix.shape}")
   print(f"Lambda hat shape: {model.lambda_hat_matrix.shape}")

The ``lambda_hat_matrix`` property returns the symmetric positive
semi-definite matrix :math:`\hat\Lambda = \hat\Omega \hat\Omega^T`,
which can be analyzed for feature correlations learned by the model.


DKRSLVQ
~~~~~~~

Differentiable Kernel Robust Soft LVQ, the probabilistic counterpart of
DKGLVQ.  The Gaussian kernel distance with one bandwidth
:math:`\gamma_k` per prototype enters the robust soft LVQ cost:

.. math::

   E = -\sum_i \log
   \frac{\sum_{k: c(k) = y_i} \exp(-d_\kappa^2(x_i, w_k) / 2\sigma^2)}
        {\sum_k \exp(-d_\kappa^2(x_i, w_k) / 2\sigma^2)}

Prototypes, bandwidths and the width :math:`\sigma` are learned together.
The model returns class posteriors and supports rejection.

.. code-block:: python

   from prosemble.models import DKRSLVQ

   model = DKRSLVQ(
       n_prototypes_per_class=2,
       sigma='auto',          # initial width from the data
       adapt_sigma=True,      # learn it during training
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)

   proba = model.predict_proba(X_test)
   labels = model.predict_with_rejection(X_test, confidence=0.8)
   print(model.sigma_, model.kernel_bandwidths)

The kernel distance is bounded by 2, so a sample far from every prototype
receives nearly uniform posteriors rather than a confident label.


DKMRSLVQ and DKLMRSLVQ
~~~~~~~~~~~~~~~~~~~~~~

DKRSLVQ with an adaptive matrix inside the Gaussian kernel:

.. math::

   d_\kappa^2(x, w_k) = 2\left(1 - \exp\left(
       -\frac{(x - w_k)^T \Lambda (x - w_k)}{2\gamma_k^2}
   \right)\right), \qquad \Lambda = \Omega \Omega^T

This is the Gaussian kernel of the linearly mapped data, so it is
positive definite for every :math:`\Omega` and the distance stays in
[0, 2].  **DKMRSLVQ** learns one matrix for all prototypes;
**DKLMRSLVQ** learns one matrix :math:`\Lambda_k` per prototype, which
gives every prototype its own kernel.  :math:`\Omega` starts at the
identity, so with the default ``latent_dim`` training starts from DKRSLVQ;
with a smaller ``latent_dim`` it starts at the first columns of the
identity.

.. code-block:: python

   from prosemble.models import DKMRSLVQ, DKLMRSLVQ

   model = DKMRSLVQ(
       n_prototypes_per_class=2,
       latent_dim=None,       # columns of Omega; default: n_features
       matrix_lr_ratio=0.3,   # the matrix learns at 0.3 * lr
       max_iter=200,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   print(model.lambda_matrix.shape)    # (n_features, n_features)

   local = DKLMRSLVQ(n_prototypes_per_class=2, max_iter=200, lr=0.01)
   local.fit(X_train, y_train)
   print(local.lambda_matrix.shape)    # (n_prototypes, n_features, n_features)

The local model has ``n_prototypes * n_features * latent_dim`` matrix
parameters.  On small datasets it can overfit; ``latent_dim`` limits the
rank of each matrix.

One-Class Models
----------------

The one-class differentiating kernel models combine OC-GLVQ's
:math:`\theta`-based hypothesis testing with kernel distances. In standard
OC-GLVQ, the classifier function is:

.. math::

   \mu_{k^*}(x_i) = s_i \cdot \frac{d(x_i, w_{k^*}) - \theta_{k^*}}{d(x_i, w_{k^*}) + \theta_{k^*}}

where :math:`k^*` is the nearest prototype, :math:`\theta_{k^*}` is a learned
per-prototype visibility threshold, and :math:`s_i = +1` for target,
:math:`-1` for outlier. The OC-DK variants replace the Euclidean distance
:math:`d` with kernel distances.

**Critical design detail:** The :math:`\theta_k` thresholds are initialized
in *kernel distance scale*, not Euclidean scale. Gaussian kernel distances are
bounded in :math:`[0, 2]`, so Euclidean-initialized thetas would be far too
large.

OCDKGLVQ
~~~~~~~~

One-class classification with Gaussian kernel distance and per-prototype
bandwidth adaptation.

.. code-block:: python

   from prosemble.models import OCDKGLVQ
   import jax
   import jax.numpy as jnp

   # Generate one-class dataset
   key = jax.random.PRNGKey(42)
   k1, k2 = jax.random.split(key)
   X_target = jax.random.normal(k1, (100, 4)) * 0.5
   X_outlier = jax.random.normal(k2, (30, 4)) * 0.5 + 3.0
   X = jnp.concatenate([X_target, X_outlier])
   y = jnp.concatenate([jnp.zeros(100, dtype=jnp.int32),
                        jnp.ones(30, dtype=jnp.int32)])

   model = OCDKGLVQ(
       n_prototypes=3,
       max_iter=100,
       lr=0.01,
       sigma_init='median',
       sigma_min=1e-3,
       target_label=0,
       random_seed=42,
   )
   model.fit(X, y)

   scores = model.decision_function(X)
   preds = model.predict(X)
   print(f"Learned bandwidths: {model.kernel_bandwidths}")
   print(f"Visibility radii: {model.visibility_radii}")

OCDKGRLVQ
~~~~~~~~~

One-class classification with relevance-weighted kernel distance,
per-prototype bandwidth, and per-feature relevance learning.

.. code-block:: python

   from prosemble.models import OCDKGRLVQ

   model = OCDKGRLVQ(
       n_prototypes=3,
       max_iter=100,
       lr=0.01,
       sigma_init='median',
       sigma_min=1e-3,
       target_label=0,
       random_seed=42,
   )
   model.fit(X, y)

   scores = model.decision_function(X)
   print(f"Relevance profile: {model.relevance_profile}")
   print(f"Learned bandwidths: {model.kernel_bandwidths}")

The ``relevance_profile`` property returns the softmax-normalized per-feature
weights, identifying which features are most important for the one-class
boundary.

OCDKGMLVQ
~~~~~~~~~

One-class classification with exponential kernel distance and a learned
transformation matrix :math:`\hat\Omega`.

.. code-block:: python

   from prosemble.models import OCDKGMLVQ

   model = OCDKGMLVQ(
       n_prototypes=3,
       max_iter=100,
       lr=0.01,
       latent_dim=None,
       omega_hat_scale=0.1,
       target_label=0,
       random_seed=42,
   )
   model.fit(X, y)

   scores = model.decision_function(X)
   print(f"Omega hat shape: {model.omega_hat_matrix.shape}")
   print(f"Lambda hat (PSD): {model.lambda_hat_matrix.shape}")

Supervised Models with Neural Gas
---------------------------------

The supervised DK-NG variants combine differentiating kernel distances with
Neural Gas class-aware neighborhood cooperation. All **same-class** prototypes
participate in the loss, weighted by their distance rank:

.. math::

   h_k = \exp\left(-\frac{\text{rank}_k}{\gamma}\right), \quad
   \text{only for } \text{label}(w_k) = \text{label}(x)

where :math:`\gamma` decays during training from ``gamma_init`` to
``gamma_final``, and the GLVQ margin is computed per prototype:

.. math::

   \mu_k = \frac{d_\kappa^2(x, w_k) - d^-}{d_\kappa^2(x, w_k) + d^-}

with :math:`d^-` being the nearest different-class prototype distance.

.. code-block:: python

   from prosemble.models import DKGLVQ_NG

   model = DKGLVQ_NG(
       n_prototypes_per_class=3,
       max_iter=100,
       lr=0.01,
       sigma_init='median',
       gamma_init=1.5,
       gamma_final=0.01,
       random_seed=42,
   )
   model.fit(X, y)
   preds = model.predict(X)
   print(f"Final gamma: {model.gamma_}")

The relevance-weighted variant (``DKGRLVQ_NG``) adds per-feature relevance
weights, while the matrix variant (``DKGMLVQ_NG``) uses exponential kernel
distance with learnable :math:`\hat\Omega` transformation.


One-Class Models with Neural Gas
--------------------------------

The OC-DK-NG variants extend the one-class kernel models with Neural Gas
neighborhood cooperation. Instead of only the nearest prototype contributing
to the loss, **all** prototypes participate weighted by their distance rank:

.. math::

   h_k = \exp\left(-\frac{\text{rank}_k}{\gamma}\right)

where :math:`\gamma` decays during training from ``gamma_init`` to
``gamma_final``.

.. code-block:: python

   from prosemble.models import OCDKGLVQ_NG

   model = OCDKGLVQ_NG(
       n_prototypes=3,
       max_iter=100,
       lr=0.01,
       sigma_init='median',
       gamma_init=1.5,
       gamma_final=0.01,
       target_label=0,
       random_seed=42,
   )
   model.fit(X, y)
   print(f"Final gamma: {model.gamma_}")

The relevance-weighted variant (``OCDKGRLVQ_NG``) and matrix variant
(``OCDKGMLVQ_NG``) follow the same pattern, combining their respective
kernel distances with NG cooperation.


Unsupervised Models
-------------------

The unsupervised kernel models use the Gaussian kernel distance for prototype
ranking and BMU selection, but :math:`\sigma` is **set before training**
and not learned. Prototypes live in the original data space.

``kernel_sigma='median'``, the default, takes the median distance between
the training samples, and ``kernel_sigma_`` holds the value used. This is
a rule of the library: the reference of these models does not prescribe a
bandwidth for them. A number sets :math:`\sigma` directly. It has to be of
the size of the distances in the data, which grow with the number of
features: with a much smaller value every sample is far from every
prototype, and DKNeuralGas and DKHeskesSOM leave most prototypes on the
samples they started from.

DKNeuralGas
~~~~~~~~~~~

Neural gas with the Gaussian kernel distance. The distance ranks the
prototypes, and each prototype moves along the gradient of its kernel
distance to the sample:

.. math::

   w_k \leftarrow w_k + \varepsilon \cdot h_\lambda(\text{rank}_k)
   \cdot \kappa(x, w_k) \cdot (x - w_k), \qquad
   \kappa(x, w) = \exp\!\left(-\frac{\|x - w\|^2}{2\sigma^2}\right)

Compared with :class:`NeuralGas` the step carries the factor
:math:`\kappa`, so a sample that lies many :math:`\sigma` away from a
prototype hardly moves it. On clean data the two models quantize about
equally well (kernel distortion within 3 % of each other); with points
far outside the data added to the training set, a tenth of its size, the
kernel model stayed closer to the data in all nine settings tried (three
data sets, three bandwidths). The constant
:math:`2/\sigma^2` of the gradient is part of the learning rate, so
``lr_init`` means the same for every bandwidth, and a very wide kernel
gives :class:`NeuralGas` back, up to the precision of float32: on iris a
bandwidth of 100 gave prototypes within 0.01 of those of NeuralGas, while
at 1000 and above the distances lose their resolution and the ranking
breaks down. ``update='online'`` (the
default) makes one update per sample and ``update='batch'`` one step per
epoch along the mean of the updates, as in :class:`NeuralGas`.

.. code-block:: python

   from prosemble.models import DKNeuralGas
   from prosemble.datasets import load_iris_jax

   dataset = load_iris_jax()
   X = dataset.input_data

   model = DKNeuralGas(
       n_prototypes=10,
       kernel_sigma='median',
       max_iter=100,
       lr_init=0.5,
       lr_final=0.01,
       lambda_final=0.01,
       random_seed=42,
   )
   model.fit(X)

   labels = model.predict(X)
   print(f"Energy: {model.loss_:.4f}")

DKKohonenSOM
~~~~~~~~~~~~

Kohonen SOM with Gaussian kernel distance for BMU selection. The grid
neighborhood is unchanged, and so is the update: the prototypes move
towards the samples as in :class:`KohonenSOM`. With one bandwidth for all
prototypes the kernel distance is an increasing function of the
Euclidean one, so the BMU is the same as in KohonenSOM, and the trained
map does not depend on ``kernel_sigma`` (on iris the prototypes were
within 0.003 of those of KohonenSOM for bandwidths 1 and 10). The BMU is
taken on the exponent of the kernel (see above), so small bandwidths,
where the distances reach the bound of 2, choose the same BMU. They can
still end the training too early, because the loss then hardly changes.
With the default bandwidth the model gives the map of KohonenSOM at
present.

.. code-block:: python

   from prosemble.models import DKKohonenSOM

   model = DKKohonenSOM(
       grid_height=5,
       grid_width=5,
       kernel_sigma='median',
       sigma_init=2.0,
       sigma_final=0.5,
       lr_init=0.5,
       lr_final=0.01,
       max_iter=100,
       random_seed=42,
   )
   model.fit(X)

   bmu_coords = model.bmu_map(X)
   print(f"BMU coordinates shape: {bmu_coords.shape}")

DKHeskesSOM
~~~~~~~~~~~

Heskes SOM with Gaussian kernel distance. The Heskes BMU criterion selects
the unit whose **entire neighborhood** best represents the sample:

.. math::

   c^*(x) = \arg\min_c \sum_k h(k, c) \cdot d_\kappa^2(x, w_k)

The model minimises the Heskes energy
:math:`E = \sum_x \sum_k h(k, c^*(x))\, d_\kappa^2(x, w_k)` with the
kernel distance (Villmann, Haase and Kaden, 2015, eq. 2.1), and its
prototypes follow the gradient of the kernel distance (eq. 2.2),
:math:`\partial d_\kappa^2(x, w) / \partial w = -(2/\sigma^2)\,
\kappa(x, w)\,(x - w)`. Each epoch moves every prototype to the point
where the batch gradient vanishes, with :math:`\kappa` taken at the
current prototypes:

.. math::

   w_k \leftarrow \frac{\sum_x h(k, c^*(x))\, \kappa(x, w_k)\, x}
                      {\sum_x h(k, c^*(x))\, \kappa(x, w_k)}

This is the batch update of HeskesSOM with each sample weighted by its
kernel value as well, so samples many bandwidths away from a prototype
hardly move it. For a large ``kernel_sigma`` the model becomes
HeskesSOM.

.. code-block:: python

   from prosemble.models import DKHeskesSOM

   model = DKHeskesSOM(
       grid_height=5,
       grid_width=5,
       kernel_sigma='median',
       sigma_init=2.0,
       sigma_final=0.5,
       max_iter=100,
       random_seed=42,
   )
   model.fit(X)

   bmu_coords = model.bmu_map(X)
   print(f"Energy: {model.loss_:.4f}")


Choosing a Model
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 40

   * - Model
     - Kernel
     - Learned Params
     - Best For
   * - DKGLVQ
     - Gaussian
     - :math:`w_k, \sigma_k`
     - Per-prototype bandwidth adaptation
   * - DKRSLVQ
     - Gaussian
     - :math:`w_k, \sigma_k`
     - Soft assignments and posterior class probabilities
   * - DKMRSLVQ, DKLMRSLVQ
     - Gaussian (linear map)
     - :math:`w_k, \sigma_k, \Omega` (or :math:`\Omega_k`)
     - Soft model with a learned metric
   * - DKGRLVQ
     - Gaussian (weighted)
     - :math:`w_k, \sigma_k, \lambda`
     - Feature selection + kernel adaptation
   * - DKGMLVQ
     - Exponential
     - :math:`w_k, \hat\Omega`
     - Full metric adaptation in kernel space
   * - DKGLVQ_NG
     - Gaussian
     - :math:`w_k, \sigma_k` (:math:`\gamma` follows a schedule)
     - Supervised kernel + NG cooperation
   * - DKGRLVQ_NG
     - Gaussian (weighted)
     - :math:`w_k, \sigma_k, \lambda` (:math:`\gamma` follows a schedule)
     - Supervised kernel + relevances + NG cooperation
   * - DKGMLVQ_NG
     - Exponential
     - :math:`w_k, \hat\Omega` (:math:`\gamma` follows a schedule)
     - Supervised kernel matrix + NG cooperation
   * - OCDKGLVQ
     - Gaussian
     - :math:`w_k, \sigma_k, \theta_k`
     - One-class with kernel bandwidth adaptation
   * - OCDKGRLVQ
     - Gaussian (weighted)
     - :math:`w_k, \sigma_k, \lambda, \theta_k`
     - One-class with feature selection + kernel
   * - OCDKGMLVQ
     - Exponential
     - :math:`w_k, \hat\Omega, \theta_k`
     - One-class with full metric adaptation in kernel space
   * - OCDKGLVQ_NG
     - Gaussian
     - :math:`w_k, \sigma_k, \theta_k` (:math:`\gamma` follows a schedule)
     - One-class kernel + NG cooperation
   * - OCDKGRLVQ_NG
     - Gaussian (weighted)
     - :math:`w_k, \sigma_k, \lambda, \theta_k` (:math:`\gamma` follows a schedule)
     - One-class kernel + relevances + NG cooperation
   * - OCDKGMLVQ_NG
     - Exponential
     - :math:`w_k, \hat\Omega, \theta_k` (:math:`\gamma` follows a schedule)
     - One-class kernel matrix + NG cooperation
   * - DKNeuralGas
     - Gaussian (fixed :math:`\sigma`)
     - :math:`w_k`
     - Unsupervised clustering with kernel distance
   * - DKKohonenSOM
     - Gaussian (fixed :math:`\sigma`)
     - :math:`w_k`
     - Gives the map of KohonenSOM at present (see above)
   * - DKHeskesSOM
     - Gaussian (fixed :math:`\sigma`)
     - :math:`w_k`
     - Principled SOM with kernel distance

Riemannian Variants
-------------------

Differentiating kernel distances can also be applied on Riemannian manifolds.
Three models combine the RiemannianSRNG framework (prototypes on manifold,
NG rank cooperation, manifold projection) with kernel distance formulas:

- **RiemannianDKGLVQ** — Gaussian kernel on the distance of the model
  (geodesic, chordal on SO(n)):
  :math:`d_\kappa^2(x, w_k) = 2(1 - \exp(-d_{\text{geo}}^2(x, w_k) / 2\sigma_k^2))`
- **RiemannianDKGRLVQ** — Relevance-weighted kernel in tangent space:
  :math:`d_\kappa^2(x, w_k) = 2(1 - \exp(-\sum_j \lambda_j v_j^2 / 2\sigma_k^2))`
  where :math:`v = \text{Log}_{w_k}(x)_{\text{flat}}`
- **RiemannianDKGMLVQ** — Exponential kernel in tangent space:
  :math:`d_\kappa^2(x, w_k) = \exp(v^T \hat\Lambda v) - 1`
  where :math:`\hat\Lambda = \hat\Omega \hat\Omega^T`

All three support SO(n), SPD(n), the Grassmannian(n,k) and the Poincaré
ball (``HyperbolicPoincare``). On SO(n) the chordal distance is a
Euclidean distance between matrices, so there the Gaussian function of it
is a kernel of a feature space; on the other manifolds it is a bounded,
increasing function of the geodesic distance. The tangent-space models
take ``tangent_norm`` and ``log_map`` as described in :doc:`riemannian`.

.. code-block:: python

   from prosemble.core.manifolds import SO
   from prosemble.models import RiemannianDKGLVQ

   manifold = SO(3)
   model = RiemannianDKGLVQ(
       manifold=manifold, n_prototypes_per_class=2,
       max_iter=100, lr=0.01, use_scan=False,
   )
   model.fit(X_train, y_train)
   preds = model.predict(X_test)

   # Inspect learned bandwidths
   print(model.kernel_bandwidths)

Riemannian Metric-Adapted DK Variants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Nine additional models combine metric adaptation (global/local/subspace) with
kernel distance learning on Riemannian manifolds, completing a 3x3 grid
(Gaussian/Relevance/Matrix kernels x SMNG/SLNG/STNG bases):

**Gaussian kernel variants** (per-prototype :math:`\sigma_k`):

- **RiemannianDKSMNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\|\Omega^T v\|^2 / 2\sigma_k^2))`
- **RiemannianDKSLNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\|\Omega_k^T v\|^2 / 2\sigma_k^2))`
- **RiemannianDKSTNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\|(I - \Omega_k\Omega_k^T) \cdot v\|^2 / 2\sigma_k^2))`

**Relevance kernel variants** (:math:`\sigma_k` + relevance :math:`\lambda`):

- **RiemannianDKRSMNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\sum_j \lambda_j (\Omega^T v)_j^2 / 2\sigma_k^2))`
- **RiemannianDKRSLNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\sum_j \lambda_j (\Omega_k^T v)_j^2 / 2\sigma_k^2))`
- **RiemannianDKRSTNG** — :math:`d_\kappa^2 = 2(1 - \exp(-\sum_j \lambda_j r_j^2 / 2\sigma_k^2))`

**Matrix kernel variants** (exponential with :math:`\hat\Lambda = \hat\Omega\hat\Omega^T`):

- **RiemannianDKMSMNG** — :math:`d_\kappa^2 = \exp((\Omega^T v)^T \hat\Lambda\, \Omega^T v) - 1`
- **RiemannianDKMSLNG** — :math:`d_\kappa^2 = \exp((\Omega_k^T v)^T \hat\Lambda\, \Omega_k^T v) - 1`
- **RiemannianDKMSTNG** — :math:`d_\kappa^2 = \exp(r^T \hat\Lambda r) - 1`

Here :math:`v = \text{Log}_{w_k}(x)` flattened, and :math:`r` is the tangent
residual :math:`(I - \Omega_k\Omega_k^T)\,v`, restricted as for STNG when a
bound is set. The three subspace models take ``subspace_bound``, which
defaults to ``'auto'`` here (see :doc:`riemannian`).

.. code-block:: python

   from prosemble.core.manifolds import Grassmannian
   from prosemble.models import RiemannianDKRSMNG

   manifold = Grassmannian(4, 2)
   model = RiemannianDKRSMNG(
       manifold=manifold, n_prototypes_per_class=2,
       max_iter=100, lr=0.01, use_scan=False,
   )
   model.fit(X_train, y_train)
   preds = model.predict(X_test)
   print(model.kernel_bandwidths)
   print(model.relevance_profile)

ONNX Export
-----------

Fifteen kernel models can be exported to ONNX: DKGLVQ, DKGRLVQ, DKGMLVQ,
their ``_NG`` forms, the six one-class OCDK-GLVQ models, DKNeuralGas,
DKKohonenSOM and DKHeskesSOM. The soft models (DKRSLVQ, DKMRSLVQ,
DKLMRSLVQ, OCDKRSLVQ) and the Riemannian kernel models cannot be
exported. The three kernel distance types are implemented as native ONNX
subgraphs. The graph takes batches of ``batch_size`` rows (default 1);
pass ``batch_size=-1`` for any number of rows:

.. code-block:: python

   from prosemble.models import DKGLVQ
   from prosemble.core.onnx_export import export_onnx

   model = DKGLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Export to ONNX — kernel distance computed in the graph
   onnx_model = export_onnx(model, batch_size=-1, path='dkglvq.onnx')

Per-prototype bandwidths :math:`\sigma_k` are clamped at export time
(``sigma_min``), and relevance logits are normalized via a Softmax node in
the ONNX graph.  See the :doc:`/user_guide/deployment` guide for full details.

References
----------

.. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
       quantization in gradient-descent learning. *Neurocomputing*, 147,
       83--95.
