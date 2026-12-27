Choosing a model
================

.. currentmodule:: prosemble.models

Prosemble has over 130 models, but most belong to a few families that combine
the same choices: the task, the distance, and whether the model is hard or
soft. Start from the task, then from what you need the model to tell you.

Classification
--------------

.. list-table::
   :header-rows: 1
   :widths: 38 27 35

   * - You want
     - Start with
     - Then try
   * - A simple, interpretable baseline
     - :class:`GLVQ`
     - :class:`CELVQ`, :class:`MedianLVQ` (prototypes are training samples)
   * - To know which features matter
     - :class:`GMLVQ`
     - :class:`GRLVQ` (one weight per feature), :class:`LGMLVQ` (local
       metrics)
   * - To find the features that carry class information, also those a
       single model does not need
     - :class:`IRMA`
     - Classify with :class:`GMLVQ`; :class:`IRMA` is for the analysis
   * - Probabilities you can trust, or to reject uncertain samples
     - :class:`DKLMRSLVQ`, calibrated
     - :class:`WLMRSLVQ`, :class:`RSLVQ`
   * - Classes made of several clusters, many prototypes per class
     - :class:`SRNG` or :class:`SMNG`
     - :class:`CELVQ_NG`, :class:`RSLVQ_NG`
   * - Non-linear boundaries without a neural network
     - :class:`DKGMLVQ`
     - The other :doc:`differentiating-kernel models </user_guide/kernels>`
   * - Data on a manifold (rotations, covariance matrices, hyperbolic
       embeddings)
     - :class:`RiemannianSRNG`
     - :class:`RiemannianRSLVQ`
   * - Time series
     - :class:`SoftDTWRSLVQ`
     - A few values of ``gamma``; two prototypes per class
   * - Multivariate time series, and which channels matter
     - :class:`SoftDTWMRSLVQ`
     - :class:`SoftDTWRSLVQ` (all channels weighted alike)
   * - Images
     - :class:`ImageGLVQ`
     - :class:`ImageGMLVQ`, :class:`ImageCBC`

One-class classification and anomaly detection
----------------------------------------------

When new samples must be accepted as normal or flagged as outliers:

* With normal samples only, start with :class:`OCDKRSLVQ` or
  :class:`OCWRSLVQ`: these contrastive soft models learn a density and
  need no outliers.
* With some labelled outliers as well, :class:`OCGLVQ` learns prototypes
  and a threshold for each and is a good default; :class:`OCGMLVQ` adds a
  learned metric, and :class:`OCRSLVQ` weights all prototypes softly.
* :class:`SVQOCC` combines a Neural Gas ranking with response probabilities.
* :class:`OCAlignmentDensity` for time series: a normalised density of
  series under monotone alignment (:doc:`/user_guide/time_series`).

See :doc:`/user_guide/one_class`.

Clustering and topology
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 38 27 35

   * - You want
     - Start with
     - Then try
   * - Soft cluster memberships
     - :class:`FCM`
     - :class:`AFCM`, kernel variants such as :class:`KFCM`
   * - Clusters robust to noise and outliers
     - :class:`PFCM`
     - :class:`PCM`, :class:`IPCM`
   * - Hard clusters
     - :class:`KMeansPlusPlus`
     - :class:`HCM`
   * - A map of the data for visualization
     - :class:`KohonenSOM`
     - :class:`HeskesSOM`
   * - Prototypes that follow the data's shape
     - :class:`NeuralGas`
     - :class:`GrowingNeuralGas` (grows the graph up to ``max_nodes``)

Every model
-----------

The tables below name every model in :mod:`prosemble.models`, one family
at a time. Within a family the models share a cost and differ in the
distance, so the same few words come back:

* **Relevance** (R): one learned weight per feature.
* **Matrix** (M): one learned linear map, shared by all prototypes; it
  also weighs combinations of features.
* **Local matrix** (L or LM): one learned map per prototype.
* **Tangent** (T): each prototype ignores the differences that lie in a
  learned subspace.
* **Neural Gas** (NG): several prototypes learn from each sample,
  weighted by their distance rank, not only the nearest one.

Supervised LVQ: the Euclidean baselines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`GLVQ`
     - You want a first prototype classifier. It is trained by gradient
       descent on a cost that is negative for every correctly classified
       sample.
   * - :class:`GLVQ1`
     - You want the classic LVQ1 rule, but trained with the optimizers,
       callbacks and other options of GLVQ.
   * - :class:`GLVQ21`
     - You want the classic LVQ2.1 rule in the same gradient form, without
       the window of the original rule: every sample moves both
       prototypes. Unlike GLVQ, its cost is not divided by the sum of the
       two distances.
   * - :class:`LVQ1`
     - You want the original LVQ1 update: only the nearest prototype
       moves. It has its own training loop and refuses the gradient
       options.
   * - :class:`LVQ21`
     - You want the original LVQ2.1 update, which moves the nearest
       correct and the nearest wrong prototype, without the window of the
       original rule: every sample moves both. Own training loop, like
       LVQ1.
   * - :class:`MedianLVQ`
     - Every prototype must be a real training sample. Requires
       ``sigma``; has no learning rate.
   * - :class:`CELVQ`
     - You want class scores from a softmax over the classes, trained
       with cross-entropy. The scores are not calibrated.

Details: :doc:`/user_guide/classification/lvq`.

Metric learning
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`GRLVQ`
     - You want one weight per feature, a ranking of the features that is
       easy to read.
   * - :class:`GMLVQ`
     - You want to know which features, and which combinations of them,
       separate the classes. One matrix for all prototypes;
       ``latent_dim`` also gives a low-dimensional view.
   * - :class:`LGMLVQ`
     - Different regions of the data need different metrics. One matrix
       per prototype, so more parameters to fit.
   * - :class:`GTLVQ`
     - A class varies along a few directions that should not count, such
       as shifts or strokes in images. Each prototype learns such a
       subspace (``subspace_dim``).
   * - :class:`IRMA`
     - You want every direction that carries class information, not only
       those a single GMLVQ uses. For analysis, not for classification;
       see below.

**IRMA in more detail.** :class:`IRMA` answers the question "which
features carry class information at all?". A single :class:`GMLVQ` uses
the features it needs; a feature that is redundant with those looks
irrelevant even when it carries information. IRMA works in rounds. Each
round trains a GMLVQ that may not use the directions found in the rounds
before, and the rounds stop when the cross-validated balanced accuracy is
no longer significantly above chance. Read ``round_relevances_`` (the
relevance of every feature in every round, with ``round_relevances_std_``
for the spread over the folds) and ``round_accuracies_`` (the balanced
accuracy of every round). A feature is irrelevant only if it is low in
every round, not just in the first. A low relevance in every round does
not prove it. A weak feature can keep a small share in every round and
still carry class information, because each round closes the whole
direction it used. To test such a feature, pass the directions of the
features already known to matter as ``initial_directions`` to ``fit``, and
check whether the first round is still above chance. Draw all rounds at
once with :func:`~prosemble.core.vis.plot_irma_directions`, imported as
``from prosemble.core import plot_irma_directions``.
``IRMA(estimator=OCGMLVQ(...))`` runs every round with a
:class:`OCGMLVQ` and finds the directions in which labelled outliers
differ from the normal class, and ``IRMA(estimator=WGMLVQ(...))`` runs
every round with a :class:`WGMLVQ`. IRMA has a ``predict``, but to
classify use :class:`GMLVQ` (or :class:`OCGMLVQ` to detect outliers). The
tutorial :doc:`/tutorials/all_relevant_features` goes through a full
analysis; the IRMA section of
:doc:`/user_guide/classification/metric_learning` explains every option.

Details: :doc:`/user_guide/classification/metric_learning` and
:doc:`/user_guide/interpretation`.

Probabilistic soft models
~~~~~~~~~~~~~~~~~~~~~~~~~

Each prototype is the centre of a Gaussian component (for models with a
metric or kernel width per prototype, such as :class:`LMRSLVQ`, a
component without its normalising term), and
``predict_proba`` returns class posteriors. All of them can reject
uncertain samples.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`RSLVQ`
     - You want class posteriors from a mixture of Gaussians around the
       prototypes, with a fixed width ``sigma``. The basic soft model.
   * - :class:`SLVQ`
     - You want the same posteriors as RSLVQ, trained with another cost:
       the log of the odds of the correct class.
   * - :class:`MRSLVQ`
     - You want RSLVQ with one learned matrix, so that the posteriors
       come with feature relevances.
   * - :class:`LMRSLVQ`
     - You want RSLVQ with one learned matrix per prototype.

The kernel, Wasserstein, Riemannian and time-series families below have
soft models of their own; unlike these four, they can learn ``sigma`` and
be calibrated. Details: :doc:`/user_guide/classification/probabilistic`
and :doc:`/user_guide/probabilities`.

Neural Gas classifiers
~~~~~~~~~~~~~~~~~~~~~~

These models pay off with several prototypes per class. In SNG to STNG
the rank is taken among the prototypes of the sample's class, so with one
prototype per class there is no cooperation and they train like their
LVQ counterparts (with ``lr_ratio=1.0``; the default 0.5 moves the
wrong-class prototype at half the rate). In the RSLVQ_NG family the rank is taken among all
prototypes.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`SNG`
     - You want GLVQ with several prototypes per class that cooperate.
       Euclidean distance.
   * - :class:`SRNG`
     - As SNG, with one weight per feature (GRLVQ with cooperation).
   * - :class:`SMNG`
     - As SNG, with one matrix for all prototypes (GMLVQ with
       cooperation).
   * - :class:`SCMNG`
     - As SMNG, but with one matrix per class: fewer parameters than one
       per prototype, and the prototypes of a class adapt the same
       matrix.
   * - :class:`SLNG`
     - As SNG, with one matrix per prototype (LGMLVQ with cooperation).
   * - :class:`STNG`
     - As SNG, with a tangent subspace per prototype (GTLVQ with
       cooperation).
   * - :class:`RSLVQ_NG`
     - You want the soft RSLVQ cost with cooperation. With a large
       ``gamma_init`` training starts as RSLVQ, and as the range shrinks
       it ends learning from the misclassified samples only. At the
       default ``gamma_init`` (half the prototypes per class) the nearest
       prototypes carry most of the weight from the start.
   * - :class:`MRSLVQ_NG`
     - As RSLVQ_NG, with one matrix for all prototypes.
   * - :class:`LMRSLVQ_NG`
     - As RSLVQ_NG, with one matrix per prototype.

Details: :doc:`/user_guide/classification/neural_gas`.

Cross-entropy Neural Gas
~~~~~~~~~~~~~~~~~~~~~~~~

The cross-entropy cost of :class:`CELVQ` with Neural Gas cooperation:
every class enters the cost through a softmax, so every prototype
receives a gradient. The scores are trained, not calibrated.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`CELVQ_NG`
     - You want CELVQ with several cooperating prototypes per class.
       Euclidean distance.
   * - :class:`MCELVQ_NG`
     - As CELVQ_NG, with one matrix for all prototypes.
   * - :class:`LCELVQ_NG`
     - As CELVQ_NG, with one matrix per prototype.
   * - :class:`TCELVQ_NG`
     - As CELVQ_NG, with a tangent subspace per prototype.

Details: :doc:`/user_guide/classification/neural_gas`.

Differentiating-kernel models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A kernel distance replaces the Euclidean one, and its parameters are
learned with the prototypes. This gives non-linear class boundaries
without a neural network. The Gaussian kernel distance is bounded, so a
far-away sample cannot pull a prototype hard.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`DKGLVQ`
     - You want GLVQ with a Gaussian kernel, one learned bandwidth per
       prototype.
   * - :class:`DKGRLVQ`
     - As DKGLVQ, with one weight per feature inside the kernel.
   * - :class:`DKGMLVQ`
     - You want a learned matrix inside an exponential kernel. Needs
       standardised data: large inputs overflow the kernel.
   * - :class:`DKGLVQ_NG`
     - As DKGLVQ, with Neural Gas cooperation among the prototypes of a
       class.
   * - :class:`DKGRLVQ_NG`
     - As DKGRLVQ, with Neural Gas cooperation.
   * - :class:`DKGMLVQ_NG`
     - As DKGMLVQ, with Neural Gas cooperation. Needs standardised data.
   * - :class:`DKRSLVQ`
     - You want class posteriors and rejection from a Gaussian kernel
       model. A sample far from every prototype gets nearly equal
       posteriors instead of a confident label.
   * - :class:`DKMRSLVQ`
     - As DKRSLVQ, with one learned matrix inside the kernel, which also
       gives feature relevances.
   * - :class:`DKLMRSLVQ`
     - As DKRSLVQ, with one matrix per prototype, so every prototype has
       its own kernel. Can overfit small datasets; ``latent_dim`` limits
       the rank of each matrix.

The one-class and unsupervised kernel models are in the one-class and
topology tables below. Details: :doc:`/user_guide/kernels`.

Distributional (Wasserstein) prototypes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each prototype is a Gaussian with its own spread, and the distance to a
sample is the 2-Wasserstein distance.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`WGLVQ`
     - You want each prototype to carry a learned spread. Only the total
       variance of a prototype enters the distance, so do not read the
       variances as a spread per feature.
   * - :class:`WGRLVQ`
     - As WGLVQ, with one weight per feature.
   * - :class:`WGMLVQ`
     - As WGLVQ, with one matrix for all prototypes.
   * - :class:`WRSLVQ`
     - You want class posteriors with distributional prototypes. The
       variance of a prototype acts as a learned weight of its component.
   * - :class:`WMRSLVQ`
     - As WRSLVQ, with one learned matrix; the variance of a feature then
       counts in proportion to its weight in the matrix.
   * - :class:`WLMRSLVQ`
     - As WMRSLVQ, with one matrix per prototype.

Details: :doc:`/user_guide/classification/wasserstein`.

Riemannian models
~~~~~~~~~~~~~~~~~

For data that are points of a manifold: rotations (SO(n)), symmetric
positive definite matrices such as covariance matrices (SPD(n)),
subspaces (Grassmannian) or hierarchies embedded in the Poincaré ball.
The prototypes stay on the manifold. Pass ``manifold=`` and one flattened
point per row.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`RiemannianSRNG`
     - You want a first classifier on a manifold. GLVQ cost with Neural
       Gas cooperation, using the distance of the manifold (chordal on
       SO(n)).
   * - :class:`RiemannianRSLVQ`
     - You want class posteriors and rejection on a manifold.
       ``prototype_prior=True`` keeps the prototypes near their classes.
   * - :class:`RiemannianMRSLVQ`
     - As RiemannianRSLVQ, with a learned matrix in the tangent space.
       Worth it only when the classes differ along a few tangent
       directions; compare it with RiemannianRSLVQ on your data.
   * - :class:`RiemannianSMNG`
     - As RiemannianSRNG, with one matrix acting on the tangent vector
       from prototype to sample.
   * - :class:`RiemannianSLNG`
     - As RiemannianSMNG, with one matrix per prototype, when the useful
       directions change across the manifold.
   * - :class:`RiemannianSTNG`
     - As RiemannianSRNG, with a tangent subspace per prototype that is
       ignored. In the Poincaré ball it uses a bound on the subspace by
       default.

The kernel forms below put a Gaussian or exponential kernel on the
distance of one of the models above. The Gaussian forms learn one
bandwidth per prototype; the exponential forms learn a matrix
:math:`\hat\Omega` inside the kernel.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`RiemannianDKGLVQ`
     - You want RiemannianSRNG with a Gaussian kernel of the manifold
       distance, one bandwidth per prototype.
   * - :class:`RiemannianDKGRLVQ`
     - As RiemannianDKGLVQ, with a weight per entry of the tangent vector
       inside the kernel.
   * - :class:`RiemannianDKGMLVQ`
     - You want an exponential kernel with a learned matrix on the
       tangent vector.
   * - :class:`RiemannianDKSMNG`
     - You want RiemannianSMNG (one matrix) inside a Gaussian kernel.
   * - :class:`RiemannianDKSLNG`
     - You want RiemannianSLNG (one matrix per prototype) inside a
       Gaussian kernel.
   * - :class:`RiemannianDKSTNG`
     - You want RiemannianSTNG (tangent subspaces) inside a Gaussian
       kernel.
   * - :class:`RiemannianDKRSMNG`
     - As RiemannianDKSMNG, with a weight per projected coordinate as
       well.
   * - :class:`RiemannianDKRSLNG`
     - As RiemannianDKSLNG, with a weight per projected coordinate as
       well.
   * - :class:`RiemannianDKRSTNG`
     - As RiemannianDKSTNG, with a weight per coordinate of the residual
       as well.
   * - :class:`RiemannianDKMSMNG`
     - As RiemannianSMNG, followed by an exponential kernel with a second
       learned matrix.
   * - :class:`RiemannianDKMSLNG`
     - As RiemannianSLNG, followed by an exponential kernel with a second
       learned matrix.
   * - :class:`RiemannianDKMSTNG`
     - As RiemannianSTNG, followed by an exponential kernel with a
       learned matrix on the residual.

Details: :doc:`/user_guide/riemannian`, and the Riemannian section of
:doc:`/user_guide/kernels` for the kernel forms.

Time series
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`SoftDTWRSLVQ`
     - You classify time series whose patterns can shift or stretch in
       time. The prototypes are series you can plot, and the model gives
       class posteriors. ``gamma`` sets the smoothing of the alignment.
   * - :class:`SoftDTWMRSLVQ`
     - Your series have several channels and you want to know which
       channels matter (``channel_relevances``).

For one class of series, see :class:`OCAlignmentDensity` below.
Details: :doc:`/user_guide/time_series`.

Neural-network embeddings and components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A neural network maps the data before the prototype layer. This can
separate classes that no metric on the raw features separates, at a cost
in interpretability.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`LVQMLN`
     - You want GLVQ after a small network. The prototypes live in the
       network's output space, not in the input space.
   * - :class:`PLVQ`
     - As LVQMLN, with a soft assignment and class posteriors in the
       output space.
   * - :class:`SiameseGLVQ`
     - You want a network in front, but prototypes in the input space
       that you can inspect like data. Samples and prototypes pass
       through the same network.
   * - :class:`SiameseGMLVQ`
     - As SiameseGLVQ, with a learned matrix after the network.
   * - :class:`SiameseGTLVQ`
     - As SiameseGLVQ, with a tangent subspace per prototype after the
       network.
   * - :class:`ImageGLVQ`
     - You classify images. A convolutional network in front;
       prototypes are images. Pass flattened images and ``input_shape``.
   * - :class:`ImageGMLVQ`
     - As ImageGLVQ, with a learned matrix after the network.
   * - :class:`ImageGTLVQ`
     - As ImageGLVQ, with a tangent subspace per prototype.
   * - :class:`CBC`
     - You want classes explained by shared parts: components without a
       class, and learned reasoning on how each one speaks for or
       against each class. Give ``n_classes`` (default 2, not checked against ``y``);
       ``predict_proba`` rows
       are scores, not probabilities.
   * - :class:`ImageCBC`
     - CBC for images, with a convolutional network in front.

Details: :doc:`/user_guide/classification/deep`.

One-class models: thresholds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each prototype learns a threshold on the distance that separates normal
samples from outliers. **These models need
labelled outliers in** ``y``: without them the thresholds of the
OC-GLVQ and OC-RSLVQ families grow until every sample is accepted, and
those of SVQ-OCC are not fitted to any boundary. For normal samples only, use the density models
further down.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`OCGLVQ`
     - You have normal samples and some labelled outliers. Euclidean
       distance, one threshold per prototype.
   * - :class:`OCGRLVQ`
     - As OCGLVQ, with one weight per feature: which features tell
       outliers apart.
   * - :class:`OCGMLVQ`
     - As OCGLVQ, with one matrix for all prototypes. Also the model
       that ``IRMA(estimator=...)`` runs with.
   * - :class:`OCLGMLVQ`
     - As OCGLVQ, with one matrix per prototype.
   * - :class:`OCGTLVQ`
     - As OCGLVQ, with a tangent subspace per prototype.
   * - :class:`OCGLVQ_NG`
     - As OCGLVQ, with Neural Gas cooperation: all prototypes learn from
       each sample, weighted by rank.
   * - :class:`OCGRLVQ_NG`
     - As OCGRLVQ, with Neural Gas cooperation.
   * - :class:`OCGMLVQ_NG`
     - As OCGMLVQ, with Neural Gas cooperation.
   * - :class:`OCLGMLVQ_NG`
     - As OCLGMLVQ, with Neural Gas cooperation.
   * - :class:`OCGTLVQ_NG`
     - As OCGTLVQ, with Neural Gas cooperation.
   * - :class:`OCDKGLVQ`
     - As OCGLVQ, with a Gaussian kernel distance and one bandwidth per
       prototype.
   * - :class:`OCDKGRLVQ`
     - As OCDKGLVQ, with one weight per feature inside the kernel.
   * - :class:`OCDKGMLVQ`
     - As OCGLVQ, with an exponential kernel and a learned matrix. Needs
       standardised data.
   * - :class:`OCDKGLVQ_NG`
     - As OCDKGLVQ, with Neural Gas cooperation.
   * - :class:`OCDKGRLVQ_NG`
     - As OCDKGRLVQ, with Neural Gas cooperation.
   * - :class:`OCDKGMLVQ_NG`
     - As OCDKGMLVQ, with Neural Gas cooperation.
   * - :class:`OCRSLVQ`
     - You want the threshold model with soft responsibilities: all
       prototypes contribute, weighted by a Gaussian of their distance
       (width ``sigma``).
   * - :class:`OCMRSLVQ`
     - As OCRSLVQ, with one matrix for all prototypes.
   * - :class:`OCLMRSLVQ`
     - As OCRSLVQ, with one matrix per prototype.
   * - :class:`OCRSLVQ_NG`
     - As OCRSLVQ, with the soft weights multiplied by Neural Gas rank
       weights.
   * - :class:`OCMRSLVQ_NG`
     - As OCRSLVQ_NG, with one matrix for all prototypes.
   * - :class:`OCLMRSLVQ_NG`
     - As OCRSLVQ_NG, with one matrix per prototype.
   * - :class:`SVQOCC`
     - You want to balance two goals with ``alpha``: prototypes that
       represent the normal data (a Neural Gas cost) and a good
       normal-against-outlier decision. ``cost_function`` and
       ``response_type`` choose the form of the second.
   * - :class:`SVQOCC_R`
     - As SVQOCC, with one weight per feature.
   * - :class:`SVQOCC_M`
     - As SVQOCC, with one matrix for all prototypes.
   * - :class:`SVQOCC_LM`
     - As SVQOCC, with one matrix per prototype.
   * - :class:`SVQOCC_T`
     - As SVQOCC, with a tangent subspace per prototype.

Details: :doc:`/user_guide/one_class`, and :doc:`/user_guide/kernels`
for the kernel models.

One-class models: density of the normal class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These models learn a density of the normal class. **They can be fitted
to normal samples alone.**

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`OCDKRSLVQ`
     - You have only normal samples, or a few labelled outliers as well.
       Gaussian kernel with one bandwidth per prototype, so a group of
       outliers can be narrower than the normal class around it.
   * - :class:`OCWRSLVQ`
     - As OCDKRSLVQ, with Gaussian (Wasserstein) prototypes: one width
       for all, and a learned weight for each prototype through its
       variance.
   * - :class:`OCRiemannianRSLVQ`
     - As OCDKRSLVQ, for points of a manifold. Pass ``manifold=`` and
       flattened points.
   * - :class:`OCAlignmentDensity`
     - You have normal time series and want to flag anomalous ones. It
       gives each series a log density under alignment to prototype
       series. Fitted by EM on normal series only; ``predict`` returns 1
       for normal and -1 for anomalous.

Details: :doc:`/user_guide/one_class` and :doc:`/user_guide/time_series`.

Fuzzy and possibilistic clustering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No labels. Memberships (rows sum to 1) say how a sample is shared
between clusters; typicalities (no such constraint) say how typical it is
of each cluster, and keep outliers from pulling the centres.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`FCM`
     - You want soft cluster memberships. ``fuzzifier`` sets how soft.
   * - :class:`PCM`
     - You want typicalities instead of memberships, so outliers get low
       values for every cluster. Starts from the FCM result.
   * - :class:`FPCM`
     - You want both memberships and typicalities; here the typicalities
       of each cluster sum to 1 over the samples.
   * - :class:`PFCM`
     - You want memberships and typicalities with weights ``a`` and ``b``
       on the two terms.
   * - :class:`AFCM`
     - As PFCM, with exponential typicalities.
   * - :class:`IPCM`
     - You want a PCM that avoids clusters collapsing onto each other.
       Two phases; ``tipifier`` is the exponent of the typicalities.
   * - :class:`IPCM2`
     - As IPCM, with exponential typicalities.
   * - :class:`KFCM`
     - As FCM, with a Gaussian kernel (width ``sigma``) for clusters
       that are not round.
   * - :class:`KPCM`
     - As PCM, with a Gaussian kernel.
   * - :class:`KFPCM`
     - As FPCM, with a Gaussian kernel.
   * - :class:`KPFCM`
     - As PFCM, with a Gaussian kernel.
   * - :class:`KAFCM`
     - As AFCM, with a Gaussian kernel.
   * - :class:`KIPCM`
     - As IPCM, with a Gaussian kernel.
   * - :class:`KIPCM2`
     - As IPCM2, with a Gaussian kernel.

Details: :doc:`/user_guide/clustering`.

Topology and unsupervised prototypes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No labels. The prototypes learn the shape of the data, and neighbouring
prototypes stay related.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`NeuralGas`
     - You want prototypes spread over the data by density, without a
       fixed grid.
   * - :class:`GrowingNeuralGas`
     - You do not know how many prototypes you need. Nodes are added up
       to ``max_nodes`` and an edge graph is learned. Not compiled.
   * - :class:`KohonenSOM`
     - You want a 2-D map of the data for visualisation. Prototypes sit
       on a fixed grid; ``bmu_map`` gives each sample's grid position.
   * - :class:`HeskesSOM`
     - As KohonenSOM, but the winner is the unit whose whole
       neighbourhood fits the sample best, which gives the map an
       energy that training lowers.
   * - :class:`RiemannianNeuralGas`
     - As NeuralGas, for points of a manifold. Takes the points
       unflattened; ``adjacency_`` holds the learned graph.
   * - :class:`DKNeuralGas`
     - As NeuralGas, with a Gaussian kernel of one width
       ``kernel_sigma``, so samples far from a prototype hardly move it.
   * - :class:`DKKohonenSOM`
     - KohonenSOM with a Gaussian kernel distance. Its one kernel width
       is shared by all prototypes, so the winners are those of
       KohonenSOM and at present it gives the same map.
   * - :class:`DKHeskesSOM`
     - As HeskesSOM, with samples weighted by a Gaussian kernel, so far
       samples hardly move a prototype. A very wide kernel gives
       HeskesSOM back.

Details: :doc:`/user_guide/topology`, :doc:`/user_guide/kernels` for the
kernel forms and :doc:`/user_guide/riemannian` for RiemannianNeuralGas.

Utilities and simple baselines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Simple reference methods. KNN, NPC, KMeansPlusPlus, SOM and BGPC have no
``save``, ``get_params`` or ONNX export, and do not work with
``clone`` or ``GridSearchCV``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Model
     - Use when
   * - :class:`KNN`
     - You want a k-nearest-neighbour baseline (``n_neighbors``,
       default 5). It keeps all training samples; nothing is learned.
   * - :class:`NPC`
     - You want a nearest-class-mean baseline: one prototype per class at
       the mean of its samples. Give ``n_classes`` (default 3, not inferred
       from ``y``); labels must be ``0`` to ``n_classes - 1``.
   * - :class:`HCM`
     - You want hard clusters (k-means) that can be saved and resumed.
       ``init_method='kmeans++'`` gives the k-means++ start.
   * - :class:`KMeansPlusPlus`
     - You want k-means with the k-means++ start and nothing else: it
       picks the starting centres and then runs HCM. No ``save``,
       ``resume`` or ``initial_centroids``.
   * - :class:`Kmeans`
     - Another name for KMeansPlusPlus; the two are the same class.
   * - :class:`SOM`
     - A minimal self-organizing map on a square grid, trained one random
       sample at a time. After ``fit_label_map(y)`` each unit carries the
       label most of its samples have, and ``predict`` gives the label of
       the nearest labelled unit. For a map to inspect, save or export, use
       KohonenSOM.
   * - :class:`BGPC`
     - You want graded possibilistic clustering: exponential memberships
       whose normalisation lies between fuzzy and possibilistic, with
       schedules for its two parameters.

Details: :doc:`/user_guide/classification/index` for KNN and NPC,
:doc:`/user_guide/clustering` for HCM and KMeansPlusPlus, and
:doc:`/api/models` for SOM and BGPC.

Settings that matter
--------------------

* **Prototypes per class.** One or two are often enough; use more, with a
  Neural Gas model, when a class is spread over several regions.
* **Scale the features.** Distances depend on the units of the features;
  standardise them first, for example with
  :class:`~prosemble.core.pipeline.StandardScaler` in a
  :class:`~prosemble.core.pipeline.Pipeline`.
* **Iterations and learning rate.** ``max_iter`` and ``lr`` trade training
  time for fit; check ``loss_history_`` to see whether training has
  converged.
* **Tune on held-out data.** Use
  :class:`~prosemble.core.model_selection.GridSearchCV` or
  :class:`~prosemble.core.model_selection.RandomizedSearchCV`, and report
  the accuracy of the tuned model from
  :func:`~prosemble.core.model_selection.nested_cross_val_score`; see
  :doc:`/user_guide/model_selection`.
* **Validate without a held-out set.**
  :func:`~prosemble.core.model_selection.mutation_validation_score`
  measures the ability of a learner to withstand perturbation in the target
  space. The entire data set is used for training without compromise, which
  suits small data sets.
* **Look past the accuracy.**
  :func:`~prosemble.core.evaluation.evaluate` gives the confusion matrix
  with recall and precision per class, which shows what an accuracy hides.
* **Compare models on the same splits.** A
  :class:`~prosemble.core.study.Study` trains every candidate on identical
  folds, keeps the runs on disk and tests a difference with the overlap of
  the folds taken into account; see :doc:`/user_guide/studies`.
