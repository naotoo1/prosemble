Prototype classifiers
=====================

.. currentmodule:: prosemble.models

Learning vector quantization (LVQ) represents every class by one or more
**prototypes**, points in the input space, and assigns a sample the label of
its nearest prototype. Generalized LVQ (:class:`GLVQ`) trains the prototypes
by gradient descent on the relative distance cost

.. math::

   \mu(x) = \frac{d^+(x) - d^-(x)}{d^+(x) + d^-(x)},

where :math:`d^+` is the distance to the closest prototype of the correct
class and :math:`d^-` the distance to the closest prototype of any other
class. :math:`\mu` is negative exactly when the sample is classified
correctly, and its magnitude is a margin.

The models on this page all use the squared Euclidean distance. They are
the baselines that the other families extend with a learned metric
(:doc:`metric_learning`), a probabilistic cost (:doc:`probabilistic`) or
neighbourhood cooperation (:doc:`neural_gas`).

GLVQ — Baseline
---------------

Generalized Learning Vector Quantization is the foundation model. It
learns prototype positions to minimize the relative distance cost
:math:`\mu = (d^+ - d^-) / (d^+ + d^-)`.

.. code-block:: python

   from prosemble.models import GLVQ
   from prosemble.datasets import load_iris_jax
   from prosemble.core.utils import train_test_split_jax

   dataset = load_iris_jax()
   X, y = dataset.input_data, dataset.labels
   X_train, X_test, y_train, y_test = train_test_split_jax(X, y)

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       random_seed=42,
   )
   model.fit(X_train, y_train)

   predictions = model.predict(X_test)
   probabilities = model.predict_proba(X_test)

GLVQ minimises the mean of :math:`f(\mu(x) + \text{margin})`, where
:math:`f` is ``transfer_fn``: the identity by default, or
``sigmoid_beta`` / ``swish_beta`` from :mod:`prosemble.core.activations`,
whose steepness is ``beta`` (default 10). ``beta`` has no effect with the
identity, and ``fit`` warns when it is set without a transfer function
that uses it. In the one-class models ``beta`` is also the slope of the
score, so there it acts with any transfer function. ``margin`` (default 0) asks for a margin beyond the boundary.

.. code-block:: python

   from prosemble.core.activations import sigmoid_beta

   model = GLVQ(n_prototypes_per_class=2, transfer_fn=sigmoid_beta,
                beta=5.0)

:class:`GLVQ1` and :class:`GLVQ21` are gradient-trained forms of the
classic rules: GLVQ1 minimises :math:`d^+` for correctly classified
samples and :math:`-d^-` for the others, GLVQ21 minimises
:math:`d^+ - d^-` without the normalisation of :math:`\mu`.

**Unequal prototypes per class:**

.. code-block:: python

   model = GLVQ(
       n_prototypes_per_class={0: 3, 1: 2, 2: 1},
       prototypes_initializer='stratified_random',
   )

The keys are class indices (positions in ``classes_``), not the labels:
with labels 3, 7 and 9 write ``{0: 3, 1: 2, 2: 1}``.

**Prototype initializers** (pass as string):

- ``'stratified_random'`` — random samples per class (default)
- ``'class_mean'`` — class centroids; one prototype per class, whatever
  ``n_prototypes_per_class`` says
- ``'class_conditional_mean'`` — class centroids replicated
- ``'stratified_noise'`` — random samples + Gaussian noise
- ``'random_normal'`` — random normal initialization
- ``'uniform'`` — random uniform
- ``'zeros'`` — zero initialization
- ``'ones'`` — ones initialization
- ``'fill_value'`` — the value 0, the same as ``'zeros'``

With ``'class_conditional_mean'``, ``'zeros'``, ``'ones'`` and
``'fill_value'`` all prototypes of one class begin at one point, get
identical gradients and never separate, so several prototypes per
class act as one. Use them with one prototype per class.

You can also pass a callable ``init(X, y, n_per_class, key)`` that returns
``(prototypes, prototype_labels)``. To start from given positions, pass
them to ``fit``: ``fit(X, y, initial_prototypes=W, initial_labels=c)``.

CELVQ — Cross-Entropy
---------------------

Replaces the GLVQ :math:`\mu` cost with cross-entropy loss over class
probabilities derived from distances: the softmax of the negative
distance to the nearest prototype of each class. These probabilities
are trained, but not calibrated, and CELVQ has no ``calibrate``.

.. code-block:: python

   from prosemble.models import CELVQ

   model = CELVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)
   proba = model.predict_proba(X_test)  # softmax of negative class distances

LVQ1 and LVQ2.1 — Classic Non-Gradient
--------------------------------------

Simple competitive learning without explicit gradients. LVQ1 updates only
the nearest prototype; LVQ2.1 updates both nearest correct and incorrect.

LVQ1, LVQ21 and MedianLVQ have their own training loop. They use
``n_prototypes_per_class``, ``max_iter``, ``lr`` (not MedianLVQ),
``epsilon``, ``convergence_epochs``, ``random_seed``,
``prototypes_initializer`` and ``sigma`` (MedianLVQ only). ``fit`` raises a ``ValueError`` that names
any other setting given a value different from its default
(``optimizer``, ``batch_size``, ``callbacks``, ``patience``,
``restore_best``, ``class_weight``, ``lr_scheduler``, ``ema_decay``,
``lookahead``, ``freeze_params``, ``mixed_precision``, ``transfer_fn``,
``margin``, ...), also when it was set with ``set_params``. Training
measures the squared Euclidean distance, so a ``distance_fn`` other than
the default is refused as well. ``use_scan`` makes no difference: the
loop always stops at convergence. ``fit`` takes no ``sample_weight``,
``validation_data`` or ``resume``, and there is no ``partial_fit``.

.. code-block:: python

   from prosemble.models import LVQ1, LVQ21

   model = LVQ1(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
   )
   model.fit(X_train, y_train)

Median LVQ
----------

Every prototype is a training sample of its own class, so each one can
be inspected as a real example. With :math:`d^+_i` the distance of
sample :math:`x_i` to the nearest prototype of its class and
:math:`d^-_i` to the nearest prototype of another class, MedianLVQ
maximises

.. math::

   \ln \sum_i \left( \frac{1}{1 + \exp\!\left(-\frac{d^-_i - d^+_i}
   {\sigma\,(d^+_i + d^-_i)}\right)} + 1 \right),

a smooth count of the correctly classified samples. Training follows the
generalised EM scheme of Nebel and Villmann: weights on the samples are
fixed, then each prototype in turn moves to the sample of its class that
raises a lower bound of the cost most, and only if it does. The cost
therefore never decreases (``loss_history_`` holds its negative), and
training stops when no prototype moves. Several prototypes of one class
end on different samples.

``sigma`` sets how sharply the sigmoid counts; smaller values come closer
to the exact count. It has no default, as the papers chose it on held-out
data: ``fit`` refuses to run without it. MedianLVQ has no learning rate
and refuses ``lr``. The papers
treat two classes; for more, :math:`d^-_i` is the nearest prototype of
any other class.

.. code-block:: python

   from prosemble.models import MedianLVQ

   model = MedianLVQ(
       n_prototypes_per_class=3,
       sigma=0.1,
       max_iter=50,
       random_seed=42,
   )
   model.fit(X_train, y_train)
   # model.prototypes_ are training samples
