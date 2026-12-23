Saving and deployment
=====================

A fitted model can be saved and loaded, quantized to a smaller file,
exported as a compiled JAX function, or exported to ONNX to run without
JAX or Prosemble. :doc:`/tutorials/reproducible_model` takes one model
through saving, loading and the three storage formats.

Checkpointing and Resume
------------------------

``save`` writes a fitted model to one ``.npz`` file and ``load`` builds it
again. The file holds everything the predictions depend on: the fitted
arrays, the settings of the model and the distance it was trained with.
This holds for every model class except ``KNN``, ``NPC``, ``SOM``,
``BGPC`` and ``KMeansPlusPlus`` (also named ``Kmeans``), which have no
``save`` or ``load``. For the models with a network
(``LVQMLN``, ``PLVQ``, the Siamese and the image models) the weights of
the network are in the file as well.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Save
   model.save('my_model.npz')

   # Load
   loaded = GLVQ.load('my_model.npz')

   # Resume training from checkpoint
   loaded.fit(X_train, y_train, resume=True)

For the supervised models the file holds ``n_prototypes_per_class``,
``max_iter``, ``lr``, ``epsilon``, ``convergence_epochs``,
``random_seed``, ``margin``, ``mixed_precision``, the initializer when it
was given by name, the settings of the model's own family (for example
``beta`` or ``latent_dim``), the distance and ``transfer_fn``. It also
holds the training settings ``optimizer``, ``lr_scheduler``,
``lr_scheduler_kwargs``, ``batch_size``, ``patience``, ``restore_best``,
``class_weight``, ``freeze_params``, ``ema_decay``, ``lookahead``,
``gradient_accumulation_steps``, ``gradient_checkpointing`` and
``use_scan``, so a loaded model trains on as the saved one did. A
setting that is not plain data, such as an optimizer built with optax,
cannot be written to the file: ``save`` names it in a warning, and the
loaded model uses the default unless you set it again. ``callbacks`` and
``devices`` belong to the session and are not saved.

.. code-block:: python

   loaded.set_params(callbacks=[my_callback])   # not saved in the file
   loaded.fit(X_train, y_train, resume=True)

For the supervised models the file also holds the state of the optimizer
(the moment estimates of Adam, for example). ``fit(resume=True)``
continues from it when it fits the optimizer of the loaded model, and
starts the optimizer afresh when it does not, for instance after the
optimizer was changed.

The models whose neighbourhood range shrinks during training (the
neural-gas variants and the ``SVQOCC`` models) also store how far it has
shrunk and by which factor it goes on, so training continued after
``load`` runs like training continued in memory.

The distance of a loaded model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A model trained with another distance than the default one keeps it:

.. code-block:: python

   from prosemble.core.distance import manhattan_distance_matrix

   model = GLVQ(n_prototypes_per_class=2, distance_fn=manhattan_distance_matrix)
   model.fit(X_train, y_train)
   model.save('manhattan.npz')

   loaded = GLVQ.load('manhattan.npz')
   loaded.distance_fn is manhattan_distance_matrix      # True

This works for the distance, kernel and similarity functions that come
with prosemble, also when they are wrapped in ``functools.partial`` with
numbers or strings as arguments. The file stores their name, not their
code.

A distance you wrote yourself is not stored. ``save`` warns about it, and
``load`` stops with an error until you hand the function over:

.. code-block:: python

   def scaled_manhattan(X, W):
       return 0.5 * manhattan_distance_matrix(X, W)

   model = GLVQ(n_prototypes_per_class=2, distance_fn=scaled_manhattan)
   model.fit(X_train, y_train)
   model.save('scaled.npz')            # UserWarning: give it again on load

   GLVQ.load('scaled.npz')             # ValueError
   loaded = GLVQ.load('scaled.npz', distance_fn=scaled_manhattan)

The reason is safety: a model file you received from somebody else must
not be able to make Python import and run code. ``load`` only looks up
names in ``prosemble.core.distance``, ``prosemble.core.kernel`` and
``prosemble.core.similarities``.

.. note::

   Files written by prosemble 2.5.0 and earlier do not name the distance.
   They are loaded with the default distance, as those versions did. If
   such a model was trained with another distance, its predictions after
   loading are not those of the trained model unless you pass the
   distance: ``GLVQ.load(path, distance_fn=manhattan_distance_matrix)``.

.. note::

   Files of ``LVQMLN``, ``PLVQ``, the Siamese and the image models written
   by prosemble 2.5.0 and earlier do not contain the network. They cannot
   be restored, and ``load`` stops with an error that says so. Train such
   a model again and save it with a current version.

Model Quantization
------------------

Quantizing stores the parameters of a model with fewer bits, which makes
the file smaller. It is a matter of storage only. The parameters of a
quantized model are float32 arrays that hold the rounded numbers, and
every prediction is computed in float32:

.. code-block:: python

   model.fit(X_train, y_train)

   model.save('model_int8.npz', quantize='int8')
   model.save('model_f16.npz', quantize='float16')

   loaded = GLVQ.load('model_int8.npz')
   loaded.is_quantized                  # True
   loaded.prototypes_.dtype             # float32
   loaded.predict(X_test)

``save`` does not change the model in memory. There are three formats:

.. list-table::
   :header-rows: 1
   :widths: 16 14 70

   * - Format
     - Bits
     - What rounding can change
   * - ``'int8'``
     - 8
     - Each number by at most ``(largest - smallest) / 510``, where
       largest and smallest are taken per feature (per index of the last
       axis) for an array with two or more axes, and over the whole array
       for a one-dimensional one, such as a relevance vector. The smallest and the largest value are kept
       exactly.
   * - ``'float16'``
     - 16
     - Each number by at most 0.05 % of its size (numbers below ``6e-5``
       in size: by at most ``3e-8``). Numbers above 65504 in size cannot
       be stored, and ``save`` raises a ``ValueError`` for them.
   * - ``'bfloat16'``
     - 16
     - Each number by at most 0.4 % of its size.

The error of the two float formats grows with the size of a number, that
of ``'int8'`` with the spread of a feature. For prototypes far from the
origin, such as temperatures in kelvin, ``'int8'`` therefore keeps more
than its eight bits suggest, and ``'bfloat16'`` less.

To see what a format costs before a file leaves your hands, quantize a
copy in memory. It holds the numbers the file would hold and predicts
exactly like the model loaded from that file:

.. code-block:: python

   import copy

   rounded = copy.deepcopy(model).quantize('int8')
   (rounded.predict(X_test) == model.predict(X_test)).mean()

A :class:`~prosemble.models.GMLVQ` with ten prototypes on the 64 features
of the scikit-learn digits data takes 52.6 kB as a full file, 10.2 kB as
``'float16'`` and 8.0 kB as ``'int8'``; one or two of its 1797 predictions
change.

``model.quantized_dtype`` gives the format a model is rounded to (or
``None``), and ``model.dequantize()`` makes it an ordinary float32 model
again; the rounded numbers stay as they are, and ``save`` then writes the
model in full.

A quantized file is meant for predicting. It leaves out the state of the
optimizer, which for Adam is twice the size of the parameters, so
``fit(resume=True)`` on a model loaded from it starts the optimizer anew,
and the model is an ordinary float32 model again once it has been trained
further. The weights of the network of ``LVQMLN``, ``PLVQ``, the Siamese
and the image models are not quantized; only their prototypes are.

.. note::

   In prosemble 2.5.0 and earlier a quantized model computed with the
   stored codes themselves. A model loaded from an ``'int8'`` file, or
   quantized in memory with ``quantize('int8')``, predicted from the codes
   without their scale, and its predictions were wrong without any error.
   ``'float16'`` models computed in half precision and gave infinite
   distances for data with values in the thousands. ``'bfloat16'`` files
   could not be loaded. Files written by those versions are read
   correctly now.

Export for Deployment
---------------------

``export_predict`` turns the ``predict`` of a fitted model into a compiled
function with ``jax.export``, which can be serialized and called later
without the model object or prosemble. It exists for the supervised
classifiers and the neural-gas and SOM models, RiemannianNeuralGas
included, but not for the fuzzy clustering models or
``OCAlignmentDensity``. The
model must have been fitted with numeric labels, because the function
returns the labels as numbers, and the function accepts only batches of
the size given at export:

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Export compiled predict function for batches of exactly 32 samples
   exported = model.export_predict(batch_size=32)

   # Serialize to bytes
   blob = exported.serialize()

   # Later, in a separate process with JAX but without prosemble:
   import jax
   loaded = jax.export.deserialize(blob)
   preds = loaded.call(X_batch)

The exported function contains only the compiled XLA computation and
the fitted parameters; calling it needs JAX, but not prosemble.

ONNX Export
-----------

Prosemble can export fitted models to `ONNX <https://onnx.ai/>`_ format for
cross-platform deployment. The exported model runs anywhere ONNX Runtime
is available, without JAX or prosemble.

Of the 133 model classes, 107 can be exported, and for all of them the
ONNX model reproduces ``predict()``. The graph of ``IPCM`` computes the
typicalities and memberships of the fitted centroids and takes the
cluster of the largest membership; that of ``IPCM2`` takes the cluster of
the largest typicality.

Installation
~~~~~~~~~~~~

ONNX export requires the ``onnx`` package.  For inference, install
``onnxruntime`` as well:

.. code-block:: bash

   pip install onnx onnxruntime

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from prosemble.models import GLVQ
   from prosemble.core.onnx_export import export_onnx

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Export to ONNX; batch_size=-1 accepts any number of samples
   onnx_model = export_onnx(model, batch_size=-1, path='glvq_model.onnx')

The ``export_onnx`` function accepts:

- ``model`` — a fitted prosemble model
- ``batch_size`` — fixed batch dimension (default ``1``; use ``-1`` for
  dynamic batch size)
- ``opset_version`` — ONNX opset version (default ``17``)
- ``path`` — optional file path to save the ONNX model
- ``reject_threshold`` — optional float to enable reject option (see below)

The supervised models also have the method ``model.export_onnx(batch_size,
opset_version, path, reject_threshold)``, which takes the same arguments
and gives the same graph.

Running with ONNX Runtime
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   import onnxruntime as ort

   session = ort.InferenceSession('glvq_model.onnx')
   X_test_np = np.asarray(X_test, dtype=np.float32)

   onnx_preds = session.run(None, {'X': X_test_np})[0]

The ONNX model takes a single input ``X`` of shape ``(batch_size, n_features)``
and returns an integer array of predicted labels.

Full Workflow Example
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from prosemble.models import GMLVQ
   from prosemble.datasets import load_iris_jax
   from prosemble.core.onnx_export import export_onnx
   import onnxruntime as ort

   # Train
   dataset = load_iris_jax()
   X, y = dataset.input_data, dataset.labels
   model = GMLVQ(
       n_prototypes_per_class=1, max_iter=100,
       lr=0.01, latent_dim=2,
   )
   model.fit(X, y)

   # Export
   onnx_model = export_onnx(model, batch_size=-1, path='gmlvq.onnx')

   # Run with ONNX Runtime
   session = ort.InferenceSession('gmlvq.onnx')
   X_np = np.asarray(X, dtype=np.float32)
   onnx_preds = session.run(None, {'X': X_np})[0]

   # Verify
   jax_preds = model.predict(X)
   assert np.array_equal(jax_preds, onnx_preds)

Supported Models
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Family
     - Count
     - Models
   * - Supervised LVQ (squared Euclidean)
     - 9
     - GLVQ, GLVQ1, GLVQ21, LVQ1, LVQ21, MedianLVQ, CELVQ, SLVQ, RSLVQ
   * - Supervised LVQ (global omega)
     - 3
     - GMLVQ, IRMA, MRSLVQ
   * - Supervised LVQ (local omega)
     - 2
     - LGMLVQ, LMRSLVQ
   * - Supervised LVQ (relevance-weighted)
     - 1
     - GRLVQ
   * - Supervised LVQ (tangent)
     - 1
     - GTLVQ
   * - Supervised NG (squared Euclidean)
     - 4
     - SNG, SRNG, CELVQ_NG, RSLVQ_NG
   * - Supervised NG (global omega)
     - 3
     - SMNG, MCELVQ_NG, MRSLVQ_NG
   * - Supervised NG (class-wise omega)
     - 1
     - SCMNG
   * - Supervised NG (local omega)
     - 3
     - SLNG, LCELVQ_NG, LMRSLVQ_NG
   * - Supervised NG (tangent)
     - 2
     - STNG, TCELVQ_NG
   * - Supervised DK (Gaussian kernel)
     - 2
     - DKGLVQ, DKGLVQ_NG
   * - Supervised DK (relevance kernel)
     - 2
     - DKGRLVQ, DKGRLVQ_NG
   * - Supervised DK (exponential kernel)
     - 2
     - DKGMLVQ, DKGMLVQ_NG
   * - One-class DK (Gaussian kernel)
     - 2
     - OCDKGLVQ, OCDKGLVQ_NG
   * - One-class DK (relevance kernel)
     - 2
     - OCDKGRLVQ, OCDKGRLVQ_NG
   * - One-class DK (exponential kernel)
     - 2
     - OCDKGMLVQ, OCDKGMLVQ_NG
   * - Unsupervised
     - 4
     - NeuralGas, GrowingNeuralGas, KohonenSOM, HeskesSOM
   * - Unsupervised DK
     - 3
     - DKNeuralGas, DKKohonenSOM, DKHeskesSOM
   * - Fuzzy clustering
     - 8
     - FCM, PCM, FPCM, PFCM, AFCM, HCM, IPCM, IPCM2
   * - One-class GLVQ
     - 10
     - OCGLVQ, OCGLVQ_NG, OCGRLVQ, OCGRLVQ_NG, OCGMLVQ, OCGMLVQ_NG, OCLGMLVQ, OCLGMLVQ_NG, OCGTLVQ, OCGTLVQ_NG
   * - One-class RSLVQ
     - 6
     - OCRSLVQ, OCRSLVQ_NG, OCMRSLVQ, OCMRSLVQ_NG, OCLMRSLVQ, OCLMRSLVQ_NG
   * - SVQ-OCC
     - 5
     - SVQOCC, SVQOCC_R, SVQOCC_M, SVQOCC_LM, SVQOCC_T
   * - MLP encoder + WTAC
     - 4
     - SiameseGLVQ, SiameseGMLVQ, SiameseGTLVQ, LVQMLN
   * - CNN encoder + WTAC
     - 3
     - ImageGLVQ, ImageGMLVQ, ImageGTLVQ
   * - PLVQ (Gaussian mixture)
     - 1
     - PLVQ
   * - CBC (reasoning matrices)
     - 2
     - CBC, ImageCBC
   * - Riemannian distance: chordal on SO(n), geodesic in the Poincare ball
       and on SPD(2), SPD(3)
     - 1
     - RiemannianSRNG
   * - Riemannian tangent-space metric: SO(n), Grassmannian, Poincare ball
     - 3
     - RiemannianSMNG, RiemannianSLNG, RiemannianSTNG
   * - Riemannian soft models (same distances and manifolds as above)
     - 3
     - RiemannianRSLVQ, OCRiemannianRSLVQ (distance); RiemannianMRSLVQ
       (tangent-space metric)
   * - Wasserstein
     - 7
     - WGLVQ, WGRLVQ, WGMLVQ, WRSLVQ, WMRSLVQ, WLMRSLVQ, OCWRSLVQ
   * - Soft DK (Gaussian kernel, plain or mapped)
     - 4
     - DKRSLVQ, DKMRSLVQ, DKLMRSLVQ, OCDKRSLVQ
   * - Soft-DTW (time series)
     - 2
     - SoftDTWRSLVQ, SoftDTWMRSLVQ

The counts add up to 107.

Encoder Models
~~~~~~~~~~~~~~

Models with MLP or CNN backbones (Siamese, Image, LVQMLN, PLVQ, ImageCBC)
are fully supported.  The ONNX graph encodes the backbone as standard ops:

- **MLP**: ``MatMul`` :math:`\rightarrow` ``Add`` :math:`\rightarrow`
  ``Activation`` per layer
- **CNN**: ``Conv`` (SAME padding) :math:`\rightarrow` ``Activation``
  per layer :math:`\rightarrow` ``GlobalAveragePool`` :math:`\rightarrow`
  ``Linear``

Prototypes are pre-computed in the latent space at export time, so only the
input needs to be encoded at runtime.  Supported activations: Sigmoid, ReLU,
Tanh, LeakyReLU, SELU.

Distance Functions in ONNX
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Distance
     - ONNX Implementation
     - Models
   * - Squared Euclidean
     - Expansion trick
     - GLVQ family, NG, NeuralGas, FCM, OC, SVQ-OCC, Encoders, CBC
   * - Global Omega
     - Project then squared Euclidean
     - GMLVQ, IRMA, MRSLVQ, SMNG, SCMNG, OCGMLVQ, SVQOCC_M
   * - Local Omega
     - Batched MatMul per prototype
     - LGMLVQ, SLNG, OCLGMLVQ, SVQOCC_LM
   * - Tangent
     - Batched project-reconstruct
     - GTLVQ, STNG, OCGTLVQ, SVQOCC_T
   * - Relevance-weighted
     - Element-wise weighted squared diff
     - GRLVQ, OCGRLVQ, SVQOCC_R
   * - Gaussian Kernel (per-prototype :math:`\sigma`)
     - :math:`2(1 - \exp(-\|x-w\|^2 / 2\sigma_k^2))`
     - DKGLVQ, DKGLVQ_NG, OCDKGLVQ, OCDKGLVQ_NG, DKRSLVQ, OCDKRSLVQ
   * - Gaussian Kernel of mapped data
     - :math:`2(1 - \exp(-\|\Omega^\top(x-w)\|^2 / 2\sigma_k^2))`, with one
       :math:`\Omega` or one :math:`\Omega_k` per prototype
     - DKMRSLVQ, DKLMRSLVQ
   * - Relevance Kernel
     - :math:`2(1 - \exp(-\sum_j \lambda_j(x_j - w_j)^2 / 2\sigma_k^2))`
     - DKGRLVQ, DKGRLVQ_NG, OCDKGRLVQ, OCDKGRLVQ_NG
   * - Exponential Kernel
     - :math:`\exp(x^\top\hat\Lambda x) + \exp(w^\top\hat\Lambda w) - 2\exp(x^\top\hat\Lambda w)`
     - DKGMLVQ, DKGMLVQ_NG, OCDKGMLVQ, OCDKGMLVQ_NG
   * - SO(n) Chordal
     - Broadcast subtract + Frobenius norm
     - RiemannianSRNG, RiemannianRSLVQ, OCRiemannianRSLVQ
   * - Poincare ball geodesic
     - :math:`\operatorname{arcosh}(1 + 2\|x - w\|^2 / ((1 - \|x\|^2)(1 - \|w\|^2)))`, squared
     - RiemannianSRNG, RiemannianRSLVQ, OCRiemannianRSLVQ
   * - SPD(2), SPD(3) affine-invariant
     - :math:`\sum_i \log^2 \lambda_i(W^{-1/2} X W^{-1/2})`, with :math:`W^{-1/2}`
       computed at export and the eigenvalues in closed form
     - RiemannianSRNG, RiemannianRSLVQ, OCRiemannianRSLVQ
   * - SO(2), SO(3) Tangent (exact)
     - Skew-symmetric part scaled by angle / sin(angle), from the trace + metric adaptation
     - RiemannianSMNG/SLNG/STNG and RiemannianMRSLVQ (SO), default ``log_map='exact'``
   * - SO(n) Tangent (first order)
     - Skew-symmetric log map + metric adaptation
     - RiemannianSMNG/SLNG/STNG and RiemannianMRSLVQ (SO) with ``log_map='first_order'``
   * - Grassmannian Tangent
     - Projection log map + metric adaptation
     - RiemannianSMNG/SLNG/STNG and RiemannianMRSLVQ (Gr), default ``log_map='first_order'``
   * - Poincare ball Tangent
     - Log map through Mobius addition + metric adaptation
     - RiemannianSMNG/SLNG/STNG and RiemannianMRSLVQ (ball)
   * - Squared 2-Wasserstein
     - The squared Euclidean, relevance or omega graph, plus one constant
       per prototype: :math:`\sum_j s_{kj}^2`, or
       :math:`\sum_j s_{kj}^2 \Lambda_{jj}` for the pushforward distance of
       WMRSLVQ and WLMRSLVQ
     - WGLVQ, WGRLVQ, WGMLVQ, WRSLVQ, WMRSLVQ, WLMRSLVQ, OCWRSLVQ
   * - Soft-DTW divergence
     - :math:`\operatorname{sdtw}_\gamma(x, w) - \tfrac12 \operatorname{sdtw}_\gamma(w, w)`,
       the recursion as a ``Scan`` over the anti-diagonals; for
       SoftDTWMRSLVQ the series are first mapped by :math:`\Omega`
     - SoftDTWRSLVQ, SoftDTWMRSLVQ

On SO(n) the tangent graph holds either the tangent vector
:math:`\operatorname{Log}_W(X)` (``tangent_norm='ambient'``) or its
coordinates in the orthonormal frame, :math:`W^\top \operatorname{Log}_W(X) / \sqrt 2`
(``tangent_norm='manifold'`` and RiemannianMRSLVQ); in the Poincare ball
the coordinates are the tangent vector times :math:`2 / (1 - \|W\|^2)`.
The graph follows the setting the model was trained with.

On SPD(3) the eigenvalues of the symmetric matrix
:math:`M = W^{-1/2} X W^{-1/2}` come from the trigonometric formula for
the roots of its characteristic polynomial, with the invariants computed
as Habera and Zilian [HZ2026]_ propose, so that the formula stays accurate
when eigenvalues nearly coincide, which is the case for a sample close to
a prototype. In their discriminant formula (Algorithm 8) the term
:math:`r_{10}` must read :math:`M_{01} d_1 d_2 + M_{02} M_{21} d_2 +
M_{01} M_{02} M_{20} - M_{01}^2 M_{10}`: with the minus sign printed
before :math:`M_{02} M_{21} d_2` the sum differs from
:math:`4 J_2^3 - 27 J_3^2`. The triple angle is taken in :math:`[0, \pi]`,
the range of the arccos in their Eq. (3). On data from the tests the
exported distances agree with float64 eigenvalues to a relative 1e-4,
as closely as the model's own float32 distances do.

.. [HZ2026] M. Habera and A. Zilian. Numerically stable evaluation of
   closed-form expressions for eigenvalues of 3 x 3 matrices.
   arXiv:2511.00292v2, 2026.

For the soft-DTW models the graph runs the recursion of soft-DTW in one
ONNX ``Scan``, one step per anti-diagonal of the cost matrix, with the
same soft minimum, band and starting values as the model. The indices of
each diagonal are computed inside the step, so the file holds little
more than the prototypes, whatever the length of the series, and, as
``predict``, the exported model takes series of any length. The term
:math:`\tfrac12 \operatorname{sdtw}_\gamma(w, w)` of each prototype is
computed at export; the term of the sample is left out, as in the model,
since it is the same for every prototype. On six UCR datasets with
series of length 96 to 637 the exported labels equal those of
``predict``, the exported soft-DTW values are within a relative 1.1e-6
of a float64 computation (the model's own float32 values within
3.8e-6), and the files are smaller than 9 KB.

Not Supported
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Models
     - Count
     - Reason
   * - Riemannian kernel models (the twelve ``RiemannianDK*`` classes)
     - 12
     - Not implemented
   * - OCAlignmentDensity
     - 1
     - Has no ``export_onnx``
   * - Kernel fuzzy clustering (KFCM, KPCM, KFPCM, KPFCM, KAFCM, KIPCM, KIPCM2)
     - 7
     - Kernel fuzzy membership requires iterative kernel-distance update incompatible with ONNX
   * - RiemannianNeuralGas
     - 1
     - Matrix logarithm via Schur decomposition has no ONNX operator
   * - Riemannian models on SPD(n) with n > 3, and RiemannianSMNG/SLNG/STNG
       and RiemannianMRSLVQ on any SPD(n)
     - (config)
     - Eigendecomposition (eigh) has no ONNX operator; for n = 2 and 3
       the distance models use closed-form eigenvalues instead
   * - RiemannianSRNG, RiemannianRSLVQ and OCRiemannianRSLVQ + Grassmannian manifold
     - (config)
     - SVD-based geodesic distance has no ONNX operator
   * - RiemannianSMNG/SLNG/STNG and RiemannianMRSLVQ with ``log_map='exact'`` on the Grassmannian or on SO(n), n > 3
     - (config)
     - The exact log map needs an eigendecomposition (eigh), which has no ONNX operator; train with ``log_map='first_order'`` to export
   * - KNN
     - 1
     - k-nearest-neighbor logic, not prototype-based
   * - NPC
     - 1
     - Different predict pattern
   * - KMeansPlusPlus (also named Kmeans), SOM, BGPC
     - 3
     - Not built on the prototype model base classes

Export with Reject Option
~~~~~~~~~~~~~~~~~~~~~~~~~

Supervised models can be exported with a built-in reject option. When
``reject_threshold`` is provided, the ONNX model outputs two tensors:

- ``predictions`` (INT64): class labels with ``-1`` for rejected samples
- ``confidence`` (FLOAT): confidence scores in ``[0, 1]``

The confidence is the relative margin

.. math::

   \text{confidence}(x) = \frac{d^-(x) - d^+(x)}{d^-(x) + d^+(x)},

where :math:`d^+(x)` is the distance to the nearest prototype, whose
class is predicted, and :math:`d^-(x)` the distance to the nearest
prototype of any other class. It is 0 on the decision boundary and 1 at a
prototype, so a threshold of 0 or below rejects nothing.

For :class:`SLVQ`, :class:`RSLVQ`, :class:`MRSLVQ`, :class:`LMRSLVQ`,
their neural gas forms, :class:`WRSLVQ`, :class:`WMRSLVQ`,
:class:`WLMRSLVQ`, :class:`DKRSLVQ`, :class:`DKMRSLVQ`,
:class:`DKLMRSLVQ`, :class:`RiemannianRSLVQ`,
:class:`RiemannianMRSLVQ`, :class:`SoftDTWRSLVQ` and
:class:`SoftDTWMRSLVQ` the confidence is instead the posterior
:math:`P(c \mid x)` of the returned label, and the label follows the
model's ``decision_rule``, so the exported model rejects exactly as
``predict_with_rejection`` does. After ``calibrate`` the confidence is the
calibrated posterior and the label stays that of the trained model, as in
``predict_with_rejection``.

Samples with confidence below the threshold are rejected (prediction = -1).

.. code-block:: python

   from prosemble.models import GLVQ
   from prosemble.core.onnx_export import export_onnx

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Export with reject option (threshold = 0.2)
   onnx_model = export_onnx(
       model, batch_size=-1, reject_threshold=0.2, path='glvq_reject.onnx',
   )

   # Run with ONNX Runtime
   import onnxruntime as ort
   import numpy as np

   session = ort.InferenceSession('glvq_reject.onnx')
   results = session.run(None, {'X': X_test_np})

   predictions = results[0]   # class labels or -1
   confidence = results[1]    # confidence scores

   # Analyze
   rejected = predictions == -1
   print(f"Rejected: {rejected.sum()} / {len(predictions)}")
   print(f"Accuracy on accepted: {(predictions[~rejected] == y_test[~rejected]).mean():.3f}")

Works with all supervised model distance types: Euclidean, relevance-weighted,
omega-projected, local omega, tangent, and all differentiating kernel variants.

``reject_threshold`` raises a ``ValueError`` for the one-class,
unsupervised and clustering models, and for ``CBC``, ``ImageCBC``,
``PLVQ`` and the four Riemannian models RiemannianSRNG, RiemannianSMNG,
RiemannianSLNG and RiemannianSTNG. RiemannianRSLVQ, RiemannianMRSLVQ
and the soft-DTW models take it.
