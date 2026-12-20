Probabilistic classifiers
=========================

.. currentmodule:: prosemble.models

Probabilistic LVQ models treat each prototype as the centre of a Gaussian
component of a class-conditional mixture. A sample's class probability is
the share of the mixture density that belongs to that class, so
``predict_proba`` returns posterior probabilities rather than scores
derived from distances. Robust soft LVQ (:class:`RSLVQ`) maximises the
likelihood ratio of the correct class,

.. math::

   \ell(x, y) = \log \frac{\sum_{k:\, c(k) = y} \exp f_k(x)}
                          {\sum_{k} \exp f_k(x)},
   \qquad f_k(x) = -\frac{d(x, w_k)}{2\sigma^2},

where :math:`c(k)` is the class of prototype :math:`k`. In :class:`RSLVQ`
and its matrix variants the width :math:`\sigma` is fixed; the
kernel, Wasserstein and Riemannian soft models can also learn it
(``adapt_sigma=True``).

``predict_proba`` returns the class posteriors
:math:`P(c \mid x) = \sum_{k:\, c(k) = c} e^{f_k(x)} / \sum_k e^{f_k(x)}`
whose log-likelihood the cost is. When all prototypes share one distance
and one width, these are the posteriors of a Gaussian mixture. Models with
a metric or a kernel bandwidth per prototype (:class:`LMRSLVQ`,
:class:`DKRSLVQ`, :class:`DKLMRSLVQ`, :class:`WLMRSLVQ`, ...) leave out
the normalising term that each component would need, so their scores are
not log-densities: they are discriminative classifiers, and their
posteriors are valid conditional probabilities but not those of a
normalised mixture.

:class:`SLVQ` trains another cost with the same posteriors: the negative
log of the ratio of the probability of the correct class to that of the
wrong classes, :math:`-\log\big(P(y \mid x) / (1 - P(y \mid x))\big)`.

**Which label** ``predict`` **returns.** Every soft model has a
``decision_rule`` with two values:

- ``'nearest'``: the class of the nearest prototype in the trained
  distance. This is the nearest prototype classifier that Seo and
  Obermayer derive RSLVQ for.
- ``'posterior'``: the class with the largest posterior
  :math:`P(c \mid x)`, which adds up all components of a class.

With one prototype per class the two give the same label. With several,
they can differ near the class borders, where two components of one
class together outweigh the single nearest component of another (for
RSLVQ on iris, on about 3 % of the samples).

:class:`SLVQ`, :class:`RSLVQ`, :class:`MRSLVQ`, :class:`LMRSLVQ` and their
neural gas forms default to ``'nearest'``. The kernel, Wasserstein,
Riemannian and soft-DTW models default to ``'posterior'``. Under either
rule ``predict_proba`` is the posterior, so with ``'nearest'`` its arg
max can differ from ``predict`` near the borders, and with
``'posterior'`` the two always agree. ``predict_with_rejection`` keeps
the label of ``predict`` and rejects it when the posterior of that label
is below the threshold. :class:`PLVQ` always predicts the class with the
largest posterior.

.. code-block:: python

   from prosemble.models import RSLVQ

   model = RSLVQ(n_prototypes_per_class=3, decision_rule='posterior')
   model.fit(X_train, y_train)
   labels = model.predict(X_test)        # arg max of predict_proba

The RSLVQ cost is available with other distances:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Distance
     - Models
   * - Euclidean, learned matrix
     - :class:`RSLVQ`, :class:`MRSLVQ`, :class:`LMRSLVQ`
   * - With Neural Gas cooperation
     - :class:`RSLVQ_NG`, :class:`MRSLVQ_NG`, :class:`LMRSLVQ_NG`
       (:doc:`neural_gas`)
   * - Differentiating kernels
     - :class:`DKRSLVQ`, :class:`DKMRSLVQ`, :class:`DKLMRSLVQ`
       (:doc:`/user_guide/kernels`)
   * - 2-Wasserstein (Gaussian prototypes)
     - :class:`WRSLVQ`, :class:`WMRSLVQ`, :class:`WLMRSLVQ`
       (:doc:`wasserstein`)
   * - Riemannian manifolds
     - :class:`RiemannianRSLVQ`, :class:`RiemannianMRSLVQ`
       (:doc:`/user_guide/riemannian`)
   * - Neural network in front (latent space)
     - :class:`PLVQ` (:doc:`deep`)

All of them can reject uncertain samples. The kernel, Wasserstein,
Riemannian and soft-DTW models can also be calibrated; see
:doc:`/user_guide/probabilities`.

Probabilistic Models (SLVQ, RSLVQ)
----------------------------------

Treat prototypes as Gaussian components. RSLVQ provides robust
log-likelihood training with confidence-based rejection.

.. code-block:: python

   from prosemble.models import RSLVQ

   model = RSLVQ(
       n_prototypes_per_class=2,
       sigma=1.0,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

**MRSLVQ** — Matrix RSLVQ with global Omega metric learning:

.. code-block:: python

   from prosemble.models import MRSLVQ

   model = MRSLVQ(
       n_prototypes_per_class=1,
       latent_dim=2,
       sigma=1.0,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)
   print(model.omega_matrix.shape)   # (n_features, latent_dim)
   print(model.lambda_matrix)        # Omega @ Omega^T

**LMRSLVQ** — Local Matrix RSLVQ with per-prototype Omega matrices:

.. code-block:: python

   from prosemble.models import LMRSLVQ

   model = LMRSLVQ(
       n_prototypes_per_class=1,
       latent_dim=2,
       sigma=1.0,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)
