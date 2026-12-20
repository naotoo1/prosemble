Deep, Siamese and image models
==============================

.. currentmodule:: prosemble.models

These models put a neural network in front of the prototype layer. They
can separate classes that no metric on the raw features separates, at a
cost in interpretability: the decision is still a comparison with
prototypes, but in a learned feature space. Where the prototypes live
matters for explanation. :class:`LVQMLN` and :class:`PLVQ` keep prototypes
in the latent space; the Siamese and image models keep them in the input
space, where they can be inspected like the data.

Deep Variants (LVQMLN, PLVQ)
----------------------------

Add a trainable MLP backbone for nonlinear feature extraction.
Prototypes live in the latent space (not the input space), whose width
is ``latent_dim`` (default 2); the backbone applies ``activation``
(default sigmoid) after every layer, the last one included.
``transform(X)`` returns the latent representation. :class:`PLVQ` is the
probabilistic form: a soft assignment with width ``sigma`` in the latent
space, trained with the RSLVQ cost (``loss_type='rslvq'``, default) or
the likelihood-ratio cost (``'nllr'``).

.. code-block:: python

   from prosemble.models import LVQMLN

   model = LVQMLN(
       n_prototypes_per_class=2,
       hidden_sizes=[64, 32],  # MLP architecture
       latent_dim=2,           # width of the latent space
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

Siamese Variants
----------------

Like LVQMLN, but prototypes are in the **input space** and pass through
the same backbone as input data. This makes prototypes interpretable.

.. code-block:: python

   from prosemble.models import SiameseGLVQ, SiameseGMLVQ, SiameseGTLVQ

   model = SiameseGLVQ(
       n_prototypes_per_class=2,
       hidden_sizes=[64, 32],
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)
   # model.prototypes_ is in the original input space

``SiameseGTLVQ`` and ``ImageGTLVQ`` take ``subspace_bound``, the
restricted tangent distance described for GTLVQ in
:doc:`metric_learning`. The bound is then in the units of the latent
space, whose scale the backbone sets while it trains, so look at the size
of the coefficients :math:`\Omega_k^T (f(x) - f(w_k))` of a trained model
before choosing one. On the handwritten digits a bound that clipped more
than half of the coefficients moved the test accuracy by about a point
(0.915 to 0.93 for ``SiameseGTLVQ``, 0.88 to 0.86 for ``ImageGTLVQ``).

Image LVQ
---------

Siamese architecture with a CNN backbone for image classification. The
images are passed flattened, one per row of length
``height * width * channels``, and ``input_shape`` (default
``(28, 28, 1)``) tells the model how to fold them back.

.. code-block:: python

   from prosemble.models import ImageGLVQ, ImageGMLVQ, ImageGTLVQ

   model = ImageGLVQ(
       input_shape=(8, 8, 1),   # height, width, channels
       n_prototypes_per_class=2,
       max_iter=50,
       lr=0.001,
   )
   # X_train: shape (n_samples, 64), one flattened 8 x 8 image per row
   model.fit(X_train, y_train)
   model.prototypes_.shape   # (n_prototypes, 8, 8, 1)

CBC — Classification-By-Components
----------------------------------

Uses classless components with learned reasoning matrices for explainable
classification.

.. code-block:: python

   from prosemble.models import CBC

   model = CBC(
       n_components=6,
       n_classes=3,
       max_iter=100,
       lr=0.001,
   )
   model.fit(X_train, y_train)

``n_classes`` must be given (default 2) and is not checked against the
labels: with fewer classes than in ``y``, the model predicts only the
first ones without an error. ``components_`` holds the learned components
and ``reasonings_`` how each component speaks for or against each class.
The rows of ``predict_proba`` of CBC do not sum to 1: they are the
reasoning scores of the classes, not probabilities. :class:`ImageCBC` is
the same model with a CNN backbone; it takes flattened images and
``input_shape`` like the image models above.
