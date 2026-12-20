Performance and scaling
=======================

Prosemble models are JAX programs, so they run unchanged on CPU, GPU and
TPU. This page covers compiled inference, accelerators, data-parallel
training on several devices, mixed precision and gradient checkpointing.

JIT-Compiled Inference
----------------------

For models that measure distance with ``distance_fn`` alone (GLVQ, the
LVQ and neural-gas models without a learned metric), ``predict`` runs
through a JIT-compiled function: the first call compiles it and later
calls with the same input shape reuse it. Models with a learned metric, a
backbone, a kernel or a manifold compute their distances with ordinary
JAX calls, which are not compiled as one function.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # First call: compiles the prediction function
   preds = model.predict(X_test)

   # Later calls with the same shape reuse it
   preds = model.predict(X_test)

GPU Acceleration
----------------

JAX automatically uses available GPUs. Check your device:

.. code-block:: python

   import jax
   print(jax.devices())        # one entry per device
   print(jax.default_backend())  # 'gpu' or 'cpu'

All prosemble operations (training, inference, distance computation) run
on whatever device JAX is configured to use. No code changes needed.

.. _multi-device:

Multi-Device Data Parallelism
-----------------------------

For large datasets, prosemble supports data-parallel training across
several GPUs or TPUs with JAX's sharding API.

All supervised models accept ``devices``, including the image and Siamese
models, whose convolutional or MLP backbones gain the most from it.


.. code-block:: python

   import jax
   from prosemble.models import GLVQ

   # Use all available devices
   devices = jax.devices()

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       devices=devices,
       use_scan=False,
   )
   model.fit(X_train, y_train)

When ``devices`` is specified:

- Training data is **sharded** along the batch dimension across devices
- Model parameters and optimizer state are **replicated** on all devices
- Gradients are automatically aggregated (all-reduced) across devices
- After training, parameters are moved back to a single device for inference

**Requirements:**

- ``batch_size`` (if set) must be divisible by the number of devices
- The number of training samples must be divisible by the number of
  devices; otherwise JAX raises an error when the data are sharded. This
  also holds for the rows of every ``partial_fit`` call.

``partial_fit()`` also works with multi-device models:

.. code-block:: python

   model.fit(X_batch1, y_batch1)
   model.partial_fit(X_batch2, y_batch2)  # data is automatically sharded

Mixed Precision
---------------

Supervised models accept ``mixed_precision='bfloat16'`` or ``'float16'``.
With it, the parameters are rounded to the 16-bit type before each loss
evaluation, and the stored parameters stay in float32. The data stay in
float32, so JAX carries out the distance and loss arithmetic in float32.
The option therefore trains with rounded parameters but does not make
training faster or use less memory. With ``'float16'`` the loss is
multiplied by 2\ :sup:`15` before differentiation and the gradients are
divided by the same factor.

.. code-block:: python

   import jax.numpy as jnp
   from prosemble.models import GLVQ

   # bfloat16
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       mixed_precision='bfloat16',
   )
   model.fit(X_train, y_train)

   # float16, with loss scaling
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       mixed_precision='float16',
   )
   model.fit(X_train, y_train)

   # Prototypes remain in float32
   assert model.prototypes_.dtype == jnp.float32

Gradient Checkpointing
----------------------

With ``gradient_checkpointing=True`` the loss function is wrapped in
``jax.checkpoint``, so the values of the forward pass are recomputed in
the backward pass instead of being kept.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       gradient_checkpointing=True,
   )
   model.fit(X_train, y_train)

The whole loss is wrapped as one block, so the complete forward pass is
rebuilt at once during the backward pass, and the peak memory is not
lower. In a test with SiameseGLVQ (four hidden layers of 512 units,
20000 rows of 100 features, on a CPU) the peak memory was the same or
higher with the option and training took about 1.5 times as long. The
results are the same as without it. All supervised models accept the
option.
