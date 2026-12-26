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

All supervised models trained by gradient descent accept ``devices``,
including the image and Siamese models, whose convolutional or MLP
backbones gain the most from it.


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
With it, the parameters and the data are cast to the 16-bit type for
the forward and the backward pass, and the gradients update parameters
that stay in float32. The ratio :math:`(d^+ - d^-)/(d^+ + d^-)` of the
GLVQ-type losses is formed in float32, because two distances that are
zero in 16 bits would give 0/0 there. Whether training gets faster
depends on the hardware: GPUs and TPUs have fast 16-bit arithmetic,
CPUs usually do not. With ``'float16'`` the loss is multiplied by
2\ :sup:`15` before differentiation, so that small gradients do not
round to zero, and the gradients are divided by the same factor; when a
gradient overflows with the factor, the step is computed again without
it.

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

With ``gradient_checkpointing=True`` the network of a model with a
backbone (the Siamese and Image models, LVQMLN, PLVQ) runs its L layers
in segments of about :math:`\sqrt{L}` layers. The backward pass keeps
only the input of each segment and computes the activations inside a
segment again, which costs about one more forward pass.

.. code-block:: python

   from prosemble.models import SiameseGLVQ

   model = SiameseGLVQ(
       hidden_sizes=[512] * 16,
       latent_dim=2,
       max_iter=100,
       gradient_checkpointing=True,
   )
   model.fit(X_train, y_train)

For 20000 rows of 100 features on a CPU with JAX 0.12.1, the temporary
memory of one training step of SiameseGLVQ fell from 696 MB to 328 MB
with 16 hidden layers of 512 units and from 205 MB to 164 MB with four,
and a step took 1.14 and 1.16 times as long. A network of one or two
layers gains nothing. The saving depends on the compiler of the JAX
version: with JAX 0.10.2 (the newest for Python 3.11) the same steps
took more memory with the option, 860 MB and 287 MB. To see what it
does on your setup, compare
``jax.jit(f).lower(...).compile().memory_analysis().temp_size_in_bytes``
with and without it. The results are the same as without the option. All supervised
models trained by gradient descent accept it; models without a network are
not affected.
