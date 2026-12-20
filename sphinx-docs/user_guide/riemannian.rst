Riemannian Models
=================

Prosemble provides prototype-based learning on Riemannian manifolds.
Prototypes live directly on the manifold. Distances are the geodesic
distances of the manifold, except on SO(n), where the supervised models
use the chordal distance :math:`\|R - S\|_F` (see RiemannianRSLVQ below),
and the models with a metric, a subspace or a kernel, which measure in
the tangent space.

The supervised models take each point as one flattened row of ``X``
(shape ``(n_samples, n_entries)``); RiemannianNeuralGas takes the points
unflattened, with shape ``(n_samples, *manifold.point_shape)``.

Four tutorials work through an example on each manifold and compare it
with a Euclidean representation of the same data:
:doc:`/tutorials/covariance_matrices` (SPD), :doc:`/tutorials/rotations`
(SO(3)), :doc:`/tutorials/subspaces` (Grassmannian) and
:doc:`/tutorials/hyperbolic` (Poincaré disk).

Supported Manifolds
-------------------

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Manifold
     - Points
     - Applications
   * - **SO(n)**
     - :math:`n \times n` rotation matrices
     - Robotics (grasp/pose), 3D vision, structural biology
   * - **SPD(n)**
     - :math:`n \times n` symmetric positive definite matrices
     - EEG/BCI (covariance matrices), diffusion tensor imaging
   * - **Gr(n, k)**
     - :math:`k`-dimensional subspaces of :math:`\mathbb{R}^n`
     - Hyperspectral imaging, video analysis, subspace tracking

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Manifold
     - Points
     - Applications
   * - **HyperbolicPoincare(d)**
     - Vectors in :math:`\mathbb{B}^d = \{x \in \mathbb{R}^d : \|x\| < 1\}`
     - Hierarchical data, taxonomy embeddings, NLP trees

All four are available from ``prosemble.core.manifolds``:

.. code-block:: python

   from prosemble.core.manifolds import SO, SPD, Grassmannian, HyperbolicPoincare

   so3 = SO(3)           # 3x3 rotation matrices
   spd4 = SPD(4)         # 4x4 SPD matrices
   gr5_2 = Grassmannian(5, 2)  # 2D subspaces of R^5
   hyp8 = HyperbolicPoincare(8)  # 8D Poincare ball

HyperbolicPoincare
~~~~~~~~~~~~~~~~~~

The Poincare ball model of hyperbolic geometry.  Points live in the open
unit ball :math:`\mathbb{B}^d = \{x \in \mathbb{R}^d : \|x\| < 1\}` with
the Riemannian metric tensor :math:`g_x = \lambda_x^2 I` where
:math:`\lambda_x = 2/(1 - \|x\|^2)` is the conformal factor.

The geodesic distance is:

.. math::

   d(x, y) = \text{arcosh}\!\left(1 + \frac{2\|x - y\|^2}{(1 - \|x\|^2)(1 - \|y\|^2)}\right)

Prototype updates use the exponential and logarithmic maps based on
Mobius addition:

.. math::

   \text{Exp}_x(v) = x \oplus \left(\tanh\!\left(\frac{\lambda_x \|v\|}{2}\right) \cdot \frac{v}{\|v\|}\right)

.. math::

   \text{Log}_x(y) = \frac{2}{\lambda_x} \text{arctanh}(\|-x \oplus y\|) \cdot \frac{-x \oplus y}{\|-x \oplus y\|}

Hyperbolic space is particularly suited for data with hierarchical or
tree-like structure, as distances grow exponentially toward the boundary.

.. code-block:: python

   from prosemble.models import RiemannianSRNG
   from prosemble.core.manifolds import HyperbolicPoincare
   import jax
   import jax.numpy as jnp

   manifold = HyperbolicPoincare(4)

   # Generate data inside the Poincare ball
   key = jax.random.PRNGKey(0)
   X = jax.random.normal(key, (40, 4)) * 0.3
   X = jax.vmap(manifold.project)(X)  # ensure points lie in ball
   X = X.reshape(40, -1)
   y = jnp.array([0] * 20 + [1] * 20)

   model = RiemannianSRNG(
       manifold=manifold,
       n_prototypes_per_class=2,
       max_iter=50,
       lr=0.01,
   )
   model.fit(X, y)
   labels = model.predict(X)

All supervised Riemannian models (RiemannianSRNG, RiemannianRSLVQ,
RiemannianMRSLVQ, RiemannianSMNG, RiemannianSLNG, RiemannianSTNG) and the
unsupervised RiemannianNeuralGas work with ``HyperbolicPoincare`` without
any code changes.

RiemannianSRNG
--------------

The examples on this page build their own data where it is short to do
so; elsewhere ``X`` and ``y`` stand for points of the manifold the
example names, one flattened point per row.

Supervised Riemannian Neural Gas.  Combines GLVQ-style margin-based
classification with Neural Gas neighbourhood cooperation on the manifold.

The cost of each sample uses all prototypes of its class, weighted by
their rank :math:`k_j` among them, :math:`h(k) = \exp(-k / \gamma)`:

.. math::

   \mathcal{L} = \frac{1}{n} \sum_i \sum_{j:\,c(w_j) = y_i}
   \frac{h(k_j)}{\sum_{l:\,c(w_l) = y_i} h(k_l)}\,
   f\!\left(\frac{d_j(x_i) - d^-(x_i)}{d_j(x_i) + d^-(x_i)}\right)

where :math:`d_j(x_i)` is the squared distance from :math:`x_i` to
prototype :math:`w_j`, :math:`d^-(x_i)` the smallest squared distance to
a prototype of another class, and :math:`f` the ``transfer_fn`` (the
identity by default; ``sigmoid_beta`` gives the sigmoid with steepness
``beta``). The distance is the squared geodesic distance, except on
SO(n), where it is the squared chordal distance.

.. code-block:: python

   from prosemble.models import RiemannianSRNG
   from prosemble.core.manifolds import SO
   import jax
   import jax.numpy as jnp

   # Generate synthetic rotation data
   key = jax.random.PRNGKey(0)
   manifold = SO(3)
   X = jnp.stack([manifold.random_point(jax.random.fold_in(key, i))
                   for i in range(40)])
   X = X.reshape(40, -1)  # flatten to (n_samples, 9)
   y = jnp.array([0] * 20 + [1] * 20)

   model = RiemannianSRNG(
       manifold=manifold,
       n_prototypes_per_class=2,
       max_iter=50,
       lr=0.01,
       gamma_final=0.01,
   )
   model.fit(X, y)
   labels = model.predict(X)

RiemannianRSLVQ
---------------

Riemannian Robust Soft LVQ.  A labelled mixture on the manifold with
components :math:`p(x | k) \propto \exp(-d^2(x, w_k) / 2\sigma^2)`,
trained by maximising the likelihood ratio

.. math::

   \sum_i \log
   \frac{\sum_{k: c(k) = y_i} \exp(-d^2(x_i, w_k) / 2\sigma^2)}
        {\sum_k \exp(-d^2(x_i, w_k) / 2\sigma^2)}

On SPD matrices with the affine-invariant metric this is the model of
Tang et al. (2021).  Here it is available on all four manifolds, the
width :math:`\sigma` can be learned, and prototypes move along geodesics
as described under *Prototype Updates* below.  On SO(n) the distance is
the chordal one, which makes each component a matrix Fisher
distribution centred at its prototype.

.. code-block:: python

   from prosemble.models import RiemannianRSLVQ
   from prosemble.core.manifolds import SPD

   model = RiemannianRSLVQ(
       manifold=SPD(4),
       n_prototypes_per_class=2,
       sigma='auto',          # initial width from the data
       adapt_sigma=True,      # learn it during training
       max_iter=100,
       lr=0.01,
   )
   model.fit(X, y)

   proba = model.predict_proba(X)          # class posteriors
   labels = model.predict_with_rejection(X, confidence=0.8)

The likelihood ratio is at most 1, so on training data that the model
separates it has no finite maximiser: training keeps increasing it by
moving the prototypes away from the data along directions that separate
the classes.  On small training sets this drift helps accuracy, much as
a margin does.  It has two costs.  The drifted prototypes are no longer
typical members of their classes.  On SPD matrices a geodesic distance
:math:`t` stretches the eigenvalues by :math:`e^{\pm t}`, so after a long
run with a large ``lr`` the prototypes can become too ill-conditioned
for float32 arithmetic; training then stops with a warning (see
:ref:`training-divergence`).

``prototype_prior=True`` adds a Riemannian Gaussian prior on each
prototype, centred at the Karcher mean of its class with the class's
mean squared distance to that mean as variance.  The cost then has a
finite minimiser and the prototypes stay near their classes, where they
can be read as typical class members:

.. code-block:: python

   model = RiemannianRSLVQ(manifold=SPD(4), prototype_prior=True,
                           max_iter=300, lr=0.05)

On the SPD(6) task of :doc:`/tutorials/covariance_matrices`, with 40
training matrices per class and ``lr=0.05``, the prior prevented the one
divergence in 50 runs and raised test accuracy by 0.004; with 5 matrices
per class it lowered accuracy from 0.903 to 0.863 (mean over 30 training
sets).  It is therefore off by default.  :class:`~prosemble.models.RiemannianMRSLVQ` takes the same
option.

RiemannianMRSLVQ
----------------

RiemannianRSLVQ with a learned metric in the tangent space.  A sample
is seen from prototype :math:`w_k` through its tangent vector
:math:`\operatorname{Log}_{w_k}(x)`, written in orthonormal coordinates
:math:`u_k(x)` of the tangent space, and each component is a Gaussian in
these coordinates:

.. math::

   p(x | k) \propto \exp\left(
       -\frac{u_k(x)^T \Lambda\, u_k(x)}{2\sigma^2}\right),
   \qquad \Lambda = \Omega \Omega^T

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Manifold
     - Coordinates :math:`u_k(x)`
   * - SO(n)
     - :math:`w_k^T \operatorname{Log}_{w_k}(x) / \sqrt2`
   * - SPD(n)
     - :math:`\log(w_k^{-1/2}\, x\, w_k^{-1/2})`
   * - Grassmannian
     - :math:`\operatorname{Log}_{w_k}(x)`
   * - Poincaré ball
     - :math:`\lambda_{w_k} \operatorname{Log}_{w_k}(x)`

With the exact log map :math:`\|u_k(x)\|` is the geodesic distance, so
:math:`\Lambda = I`, where training starts, is the isotropic component of
RiemannianRSLVQ on SPD(n) and in the Poincaré ball. On SO(n)
RiemannianRSLVQ uses the chordal distance instead, and on the
Grassmannian the default log map is the first-order one, whose length is
:math:`\sin\theta`, not :math:`\theta`.  One matrix is learned for all prototypes, more slowly
than the prototypes (``matrix_lr_ratio``).

.. code-block:: python

   from prosemble.models import RiemannianMRSLVQ
   from prosemble.core.manifolds import SPD

   model = RiemannianMRSLVQ(
       manifold=SPD(4),
       n_prototypes_per_class=2,
       latent_dim=None,       # columns of Omega; default: 16 for SPD(4)
       matrix_lr_ratio=0.3,   # the matrix learns at 0.3 * lr
       max_iter=100,
       lr=0.01,
   )
   model.fit(X, y)
   print(model.lambda_matrix.shape)        # (16, 16)

The matrix acts on the flattened coordinates and adds parameters.  When
the classes are isotropic around their centres it has nothing to learn,
and RiemannianRSLVQ is the better choice.  On synthetic data whose
classes differ along a few tangent directions the matrix models were
more accurate than RiemannianRSLVQ in the Poincaré ball and on the
Grassmannian, and not on SPD(n) or SO(n), so compare both on your data.

Prototype Updates
-----------------

All supervised Riemannian models move their prototypes intrinsically
(``update_rule='riemannian'``, the default).  One training step is:

1. The Euclidean gradient :math:`G` of the loss is converted to the
   Riemannian gradient, which accounts for the metric of the manifold,
   and written in an orthonormal frame of the tangent space at the
   prototype.  In these coordinates the metric is the ordinary Euclidean
   one, so a step of length :math:`\eta` is a geodesic step of length
   :math:`\eta` anywhere on the manifold.
2. The optimizer (``adam`` by default) computes its step :math:`v` in
   these coordinates.
3. The step is limited to :math:`\|v\|_w \le \tau \cdot \text{inj}(w)`,
   a fraction ``tau`` of the injectivity radius, inside which the
   exponential map is one-to-one.
4. The prototype follows the geodesic:
   :math:`w \leftarrow \text{Exp}_w(v)`.

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Manifold
     - Riemannian gradient
     - Orthonormal coordinates
   * - **SO(n)**
     - :math:`2 R\,\text{skew}(R^T G)`
     - :math:`\sqrt{2}\,\text{skew}(R^T G)`
   * - **SPD(n)**
     - :math:`W\,\text{sym}(G)\,W`
     - :math:`W^{1/2}\,\text{sym}(G)\,W^{1/2}`
   * - **Gr(n, k)**
     - :math:`(I - Q Q^T) G`
     - :math:`(I - Q Q^T) G`
   * - **HyperbolicPoincare(d)**
     - :math:`G / \lambda_x^2`
     - :math:`G / \lambda_x`

With ``optimizer='sgd'`` this is Riemannian gradient descent,
:math:`w \leftarrow \text{Exp}_w(-\eta\,\text{grad} f(w))`.

A consequence is that training respects the symmetries of the metric.
On SPD matrices, for example, multiplying all data by a constant
multiplies the learned prototypes by the same constant and changes
nothing else.

``update_rule='projected'`` selects the simpler alternative: an
ordinary Euclidean optimizer step followed by ``manifold.project``.
Models saved before ``update_rule`` existed load with this setting.

.. code-block:: python

   model = RiemannianSRNG(
       manifold=SPD(4),
       n_prototypes_per_class=2,
       update_rule='riemannian',   # default
       tau=0.95,                   # step limit, fraction of injectivity radius
   )

A custom manifold supports the intrinsic update if, in addition to the
:class:`~prosemble.core.protocols.Manifold` protocol, it provides
``gradient_to_frame(point, euclidean_grad)``,
``frame_to_tangent(point, coords)`` and ``tangent_norm(point, tangent)``.
Otherwise the model warns and uses ``'projected'``.

Tangent Vectors
---------------

The matrix and tangent variants (RiemannianSMNG, RiemannianSLNG,
RiemannianSTNG and the differentiating-kernel models built on them)
measure distance on the tangent vector :math:`\text{Log}_{w_k}(x)` from a
prototype to a sample.  The ``log_map`` option selects how it is computed
on SO(n) and on the Grassmannian.

The ``tangent_norm`` option sets the length that vector has before the
matrix acts on it:

* ``'manifold'`` writes the vector in an orthonormal frame of the tangent
  space (:math:`w^T \xi / \sqrt2` on SO(n),
  :math:`w^{-1/2} \xi\, w^{-1/2}` on SPD(n), :math:`\lambda_w \xi` in the
  Poincaré ball). With the exact log map its squared length is the
  squared geodesic distance, so a model that starts from
  :math:`\Omega = I` starts from the distance of the manifold.
* ``'ambient'`` uses the entries of the vector as they are stored. On the
  Grassmannian this is the same thing, and on SO(n) it differs by the
  constant factor 2. On SPD(n) and in the Poincaré ball the length then
  depends on the prototype; in the ball it is the geodesic length times
  :math:`(1 - \|w\|^2)/2`, which goes to zero for a prototype near the
  boundary.

The default is chosen per model and manifold from a comparison of the two
forms (test accuracy, mean over five training sets, one prototype per
class; the covariance and tree data of the tutorials):

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Model
     - Ball, ``'ambient'``
     - Ball, ``'manifold'``
     - SPD(6), ``'ambient'``
     - SPD(6), ``'manifold'``
   * - RiemannianSMNG
     - 0.40
     - **0.81**
     - **0.84**
     - 0.79
   * - RiemannianSLNG
     - 0.16
     - **0.87**
     - **0.80**
     - 0.65
   * - RiemannianSTNG
     - 0.15
     - **0.54**
     - **0.84**
     - 0.76
   * - RiemannianDKGMLVQ
     - 0.91
     - **0.97**
     - 0.59
     - **0.95**
   * - RiemannianDKGRLVQ
     - 0.91
     - **0.94**
     - 0.90
     - **0.96**

The default of each model is in bold: ``'manifold'`` in the Poincaré ball
for every matrix model, and on SPD(n) for RiemannianDKGMLVQ and
RiemannianDKGRLVQ; ``'ambient'`` otherwise. The nine kernel variants of
RiemannianSMNG, RiemannianSLNG and RiemannianSTNG follow the same pattern
and have the defaults of those models: in the ball ``'manifold'`` was
better for eight of them and equal for one (for example 0.23 against 0.86
for RiemannianDKMSLNG), on SPD(6) ``'ambient'`` was better for eight (for
example 0.82 against 0.64 for RiemannianDKSLNG). The numbers of the
tangent variants in this table are for the unrestricted tangent distance;
in the ball these models need the bound described under RiemannianSTNG
below, with which they reach 0.87 to 0.98. RiemannianMRSLVQ always works
in the orthonormal frame.

``log_map='exact'`` is the Riemannian log map, and the default on SO(n).
Its length is the geodesic distance, and on the Grassmannian it depends
only on the subspace, not on the basis used to represent it:

.. math::

   \text{Log}_R(S) = R \log(R^T S), \qquad
   \text{Log}_{Q_1}(Q_2) = B A^T \, \Phi(A A^T),
   \quad A = Q_1^T Q_2, \; B = (I - Q_1 Q_1^T) Q_2,

with :math:`\Phi(\cos^2\theta) = \theta / (\sin\theta \cos\theta)` applied
to the principal angles.

``log_map='first_order'`` is the approximation for nearby points,
:math:`R\,\text{skew}(R^T S)` and :math:`Q_2 - Q_1 Q_1^T Q_2`, and the
default on the Grassmannian.  Its length is :math:`\sin\theta` rather
than :math:`\theta`:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Rotation angle on SO(3)
     - Exact length
     - First-order length
   * - 30°
     - 0.52
     - 0.50
   * - 90°
     - 1.57
     - 1.00
   * - 150°
     - 2.62
     - 0.50
   * - 175°
     - 3.05
     - 0.09

(lengths in units of the geodesic distance).  With the first-order form
a rotation by 150° is as close as one by 30°, and on the Grassmannian a
different basis for the same subspace gives a different vector.

The log map is discontinuous at the cut locus: a rotation by 180°, or a
principal angle of 90°.  Within about 0.1° of it the exact vector is
scaled down continuously to zero.

.. code-block:: python

   from prosemble.models import RiemannianSMNG
   from prosemble.core.manifolds import SO, Grassmannian

   model = RiemannianSMNG(
       manifold=SO(3),
       n_prototypes_per_class=2,
       log_map='exact',          # default on SO(n)
   )

   model = RiemannianSMNG(
       manifold=Grassmannian(6, 2),
       n_prototypes_per_class=2,
       log_map='exact',          # opt-in on the Grassmannian
   )

On the Grassmannian the first-order form stays the default for two
reasons.  The sine of a principal angle is still increasing up to 90°, so
distant subspaces do not appear close.  And the exact log map needs an
eigendecomposition, which ONNX does not provide.  It is worth selecting
when samples of one subspace may come with different bases.

On SO(2) and SO(3) the exact log map has a closed form and is exported to
ONNX.  To export a model on SO(n) with n > 3, train it with
``log_map='first_order'``.  Models saved before ``log_map`` existed load
with ``'first_order'``.  The log maps on SPD and hyperbolic manifolds are
exact in either case.

RiemannianSMNG
--------------

Supervised Matrix Neural Gas on manifolds.  Adds a global metric
adaptation matrix :math:`\Omega` that operates in the tangent space at
each prototype:

.. math::

   d(x, w_k) = \|\Omega^T \text{Log}_{w_k}(x)\|^2

where :math:`\text{Log}_{w_k}` is the Riemannian logarithmic map
(tangent vector from :math:`w_k` to :math:`x`).

.. code-block:: python

   from prosemble.models import RiemannianSMNG
   from prosemble.core.manifolds import SPD

   manifold = SPD(3)
   model = RiemannianSMNG(
       manifold=manifold,
       n_prototypes_per_class=2,
       latent_dim=4,
       max_iter=50,
       lr=0.01,
   )
   model.fit(X, y)

   # Learned relevance matrix
   print(model.relevance_matrix().shape)

RiemannianSLNG
--------------

Supervised Localized Matrix Neural Gas.  Each prototype :math:`w_k` has
its own metric matrix :math:`\Omega_k`:

.. math::

   d(x, w_k) = \|\Omega_k^T \text{Log}_{w_k}(x)\|^2

This allows different prototypes to focus on different tangent directions,
useful when the discriminative structure varies across the manifold.

.. code-block:: python

   from prosemble.models import RiemannianSLNG
   from prosemble.core.manifolds import Grassmannian

   manifold = Grassmannian(5, 2)
   model = RiemannianSLNG(
       manifold=manifold,
       n_prototypes_per_class=2,
       latent_dim=3,
       max_iter=50,
       lr=0.01,
   )
   model.fit(X, y)

RiemannianSTNG
--------------

Supervised Tangent Neural Gas.  Each prototype has a tangent subspace
:math:`\Omega_k`, and distance is measured in the complement of that
subspace (the residual after projection):

.. math::

   d(x, w_k) = \|\text{Log}_{w_k}(x) - \Omega_k \Omega_k^T \text{Log}_{w_k}(x)\|^2

This captures invariance structure — directions spanned by
:math:`\Omega_k` are ignored.

The subspace of a prototype has no end: a sample that lies far away along
it is at distance zero, whichever class it belongs to. ``subspace_bound``
replaces the subspace by the part of it near the prototype, the
restricted tangent distance of Saralajew and Villmann (2016):

.. math::

   d_c(x, w_k) = \min_{\theta \in [-c, c]^s}
   \|\text{Log}_{w_k}(x) - \Omega_k \theta\|^2
   = \|\text{Log}_{w_k}(x) - \Omega_k\, \text{clip}(\Omega_k^T
   \text{Log}_{w_k}(x), -c, c)\|^2

In the Poincaré ball the bound is needed. Seen from a prototype, all
other classes lie in a narrow cone around the direction to the centre of
the ball, and a class of a hierarchy varies along exactly that direction.
The trained subspaces then point to the centre (within 10 degrees for
most prototypes on the tree data of the tutorial) and run through the
other classes. The
default ``subspace_bound='auto'`` is therefore 1.0 in the ball and no
bound elsewhere:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Test accuracy (five training sets)
     - No bound
     - Bound 1.0
     - Default
   * - RiemannianSTNG, tree in the ball
     - 0.54
     - 0.98
     - bound 1.0
   * - RiemannianDKSTNG, tree in the ball
     - 0.44
     - 0.97
     - bound 1.0
   * - RiemannianDKMSTNG, tree in the ball
     - 0.51
     - 0.87
     - bound 1.0
   * - RiemannianDKRSTNG, tree in the ball
     - 0.29
     - 0.90
     - bound 1.0
   * - RiemannianSTNG, covariance matrices on SPD(6)
     - 0.84
     - 0.80
     - no bound
   * - RiemannianDKSTNG, covariance matrices on SPD(6)
     - 0.85
     - 0.75
     - no bound

Bounds of 0.5 and 2.0 gave nearly the same accuracy in the ball as 1.0
for three of the four models; RiemannianDKMSTNG was less stable with them
(0.78 and 0.76). With ``tangent_norm='manifold'`` (the default in the
ball) the bound is in units of geodesic length; with ``'ambient'`` it is
in the units of the stored tangent vector. The Euclidean
GTLVQ takes the same option, with no bound as its default: on the same
tree samples read as points of the plane it rose from 0.82 to 0.98, while
on the handwritten digits, where the directions of the subspace are real
invariances, bounds of 1 and 3 lowered the accuracy from 0.94 to 0.86 and
0.88.

.. code-block:: python

   from prosemble.models import RiemannianSTNG
   from prosemble.core.manifolds import SO

   manifold = SO(3)
   model = RiemannianSTNG(
       manifold=manifold,
       n_prototypes_per_class=2,
       subspace_dim=2,
       max_iter=50,
       lr=0.01,
   )
   model.fit(X, y)

RiemannianNeuralGas
-------------------

Unsupervised Neural Gas on Riemannian manifolds.  Distributes prototypes
to match the data density using rank-based cooperation with geodesic
distances and exponential map updates.

Every sample :math:`x` moves every prototype along the geodesic towards
it, by a share that falls with the rank :math:`k_i` of the prototype
among all prototypes ordered by their distance to :math:`x`:

.. math::

   w_i \leftarrow \operatorname{Exp}_{w_i}\!\bigl(\varepsilon\,
   e^{-k_i/\lambda}\, \operatorname{Log}_{w_i}(x)\bigr)

The step size :math:`\varepsilon` falls from ``lr_init`` to ``lr_final``
and the range :math:`\lambda` from ``lambda_init`` to ``lambda_final``
with every sample. A step longer than ``tau`` times the injectivity
radius of the manifold, measured in its metric, is cut back to that
length. ``update='batch'`` replaces the pass over the samples by one step
per epoch along the mean of the weighted tangent vectors. On clustered
test data on SO(3), SPD(3), the Grassmannian and the Poincaré ball the
default reached a quantization error 28 to 37 % below that of the batch
step in the same number of epochs.

``loss_history_`` holds the neural gas energy at the start of each epoch,

.. math::

   E = \frac{1}{2\,C(\lambda)}\,\frac1n \sum_{x}\sum_{i}
       e^{-k_i(x)/\lambda}\, d^2(x, w_i), \qquad
   C(\lambda) = \sum_{k=0}^{N-1} e^{-k/\lambda}

Because :math:`\lambda` shrinks, the values of two epochs belong to two
different energies and are not a curve of one quantity.

After training the prototypes are connected to a graph. Two prototypes
are neighbours when they are the closest and the second closest prototype
of at least one sample; ``adjacency_`` holds the graph for the training
data and ``topology(X)`` computes it for other data.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from prosemble.models import RiemannianNeuralGas
   from prosemble.core.manifolds import SO

   manifold = SO(3)
   # Points unflattened: shape (n_samples, 3, 3)
   key = jax.random.PRNGKey(0)
   X = jnp.stack([manifold.random_point(jax.random.fold_in(key, i))
                  for i in range(40)])
   model = RiemannianNeuralGas(
       manifold=manifold,
       n_prototypes=5,
       max_iter=50,
       lr_init=0.3,
       lr_final=0.01,
       lambda_final=0.01,
   )
   model.fit(X)

   labels = model.predict(X)       # nearest prototype assignment
   distances = model.transform(X)  # geodesic distance matrix
   graph = model.adjacency_        # (5, 5) booleans: which prototypes are neighbours

.. note::

   By default the Riemannian models run their epochs in a Python loop
   (``use_scan=False``). In RiemannianNeuralGas the pass over the samples
   inside an epoch is compiled.

Choosing a Model
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Model
     - Metric
     - Best For
   * - RiemannianSRNG
     - Geodesic distance (chordal on SO(n))
     - General manifold classification
   * - RiemannianRSLVQ
     - Geodesic distance (chordal on SO(n)), soft assignment
     - Class probabilities on manifolds
   * - RiemannianMRSLVQ
     - Global :math:`\Omega` in tangent space, soft assignment
     - Class probabilities with feature weighting
   * - RiemannianSMNG
     - Global :math:`\Omega` in tangent space
     - Feature selection on manifolds
   * - RiemannianSLNG
     - Per-prototype :math:`\Omega_k`
     - Heterogeneous tangent structure
   * - RiemannianSTNG
     - Tangent subspace projection
     - Invariance learning on manifolds
   * - RiemannianNeuralGas
     - Geodesic distance
     - Unsupervised manifold clustering

.. list-table:: Supported Manifold Selection
   :header-rows: 1
   :widths: 25 35 40

   * - Manifold
     - Geometry
     - Use When
   * - SO(n)
     - Rotation matrices
     - Pose estimation, robotics, structural biology
   * - SPD(n)
     - Positive definite matrices
     - Covariance matrices (EEG/BCI, DTI)
   * - Grassmannian(n, k)
     - Subspaces of :math:`\mathbb{R}^n`
     - Video/image subspace analysis
   * - HyperbolicPoincare(d)
     - Poincare ball :math:`\mathbb{B}^d`
     - Hierarchical/tree-structured data
