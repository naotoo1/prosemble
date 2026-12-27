Changelog
=========

.. currentmodule:: prosemble.models

Notable changes in each release. Pull request numbers link to the
details on GitHub.

2.5.2 (unreleased)
------------------

**New models and features**

*Models*

* The ``estimator`` of :class:`IRMA` also accepts :class:`WGMLVQ`: every
  round then trains prototypes that have a variance. ``round_variances_``
  holds the variances of each round, and ``round_model`` returns the
  :class:`WGMLVQ` of a round.
* :class:`CBC` and :class:`ImageCBC` take ``n_classes`` from ``y`` by
  default. A given number that differs from the classes in ``y`` raises an
  error.
* :class:`KNN`, :class:`NPC`, :class:`SOM`, :class:`BGPC` and
  :class:`KMeansPlusPlus` have ``get_params`` and ``set_params`` and work
  with ``clone``, cross-validation and the parameter searches.
* ``predict_proba`` of :class:`KNN` sums to 1 also when the training set
  holds fewer samples than ``n_neighbors``.
* ``fit(resume=True)`` of the supervised models keeps the classes of the
  model when ``y`` holds only some of them, and raises an error for a label
  the model was not fitted with.
* The clustering models warn when centroids lie in the same place, and name
  these centroids and the number of distinct clusters.

*Agent skill*

* The package contains an agent skill: a guide with which AI assistants
  choose, train, evaluate and interpret the models of the installed version.
  See :doc:`/getting_started/ai_assistants`.

*Training*

* Models of the same class with equal settings share their compiled training
  loop. Cross-validation, parameter searches and repeated fits compile once
  for each setting and each size of the training set, and the number of
  compiled functions kept in memory is bounded. The trained models are the
  same.
* Settings that the training loop reads, such as ``max_iter``, ``margin`` and
  ``epsilon``, take effect in the next ``fit`` also when they are set directly
  on a fitted model. ``set_params`` changes any setting.

*Model selection and evaluation*

* Mutation validation (Otoo, 2023, viXra:2308.0112):
  ``mutation_validation_score`` gives a single interpretable score which
  measures the ability of a learner to withstand perturbation in the target
  space while the input space remains unadulterated. It uses the whole data
  set in training and evaluation and complements existing validation schemes
  such as cross-validation and holdout. ``mutate_labels`` implements the
  global, uniformly class-aware and balanced class-aware perturbation of
  the labels. See :doc:`/user_guide/model_selection`.
* ``scoring='neg_log_loss'`` in ``cross_val_score``,
  ``nested_cross_val_score``, ``GridSearchCV`` and ``RandomizedSearchCV``
  scores the probabilities of ``predict_proba``.

2.5.1 (2026-12-25)
------------------

**New models and features**

*Models*

* :class:`IRMA`, Iterated Relevance Matrix Analysis: finds the directions
  that separate the classes round by round and combines them into one
  metric. ``transform`` projects data on the directions, ``round_model``
  returns the classifier of a round, ``initial_directions`` blocks known
  effects, ``min_accuracy`` ends the rounds, and ``estimator`` sets the
  matrix-learning model of the rounds: :class:`GMLVQ` for two or more
  classes, :class:`OCGMLVQ` for one-class problems.
* ``subspace_bound`` on every model with a tangent subspace: the restricted
  tangent distance of Saralajew and Villmann (2016). The default is 1.0 for
  the Riemannian models in the Poincaré ball and no bound elsewhere.
* ``normalize_metric`` holds the trace of a learned relevance matrix fixed,
  so that training adapts only the shape of the distance.
* ``tangent_norm`` of the Riemannian matrix models selects the norm of the
  tangent vector: the Riemannian norm (``'manifold'``) or that of its
  stored entries (``'ambient'``).
* ``decision_rule`` of the soft models: ``'nearest'`` prototype or largest
  ``'posterior'``.
* ``strict_distance`` of the maps and neural gas models: ``fit`` raises an
  error for a ``distance_fn`` that the training does not use, instead of a
  warning.
* ``alpha_final`` and ``full_schedule`` in :class:`BGPC`.
* ``topology(X)`` and ``adjacency_`` of :class:`RiemannianNeuralGas` give
  the neighbourhood graph of the prototypes; ``export_predict`` is
  available.

*Training progress*

* ``fit`` shows a progress bar in terminals and notebooks: the epoch, the
  time, the loss and, for classifiers, the training accuracy. The compiled
  training loop is kept, and the trained model is the same.
  ``set_progress_bar(False)`` switches the bar off, and ``ProgressBar`` in
  ``callbacks`` sets it up. See :doc:`/user_guide/training`.
* ``verbose=2`` prints the score of each fold in ``GridSearchCV`` and
  ``RandomizedSearchCV``.
* :class:`GrowingNeuralGas` trains faster.

*Model selection and evaluation*

* :class:`~prosemble.core.study.Study` compares models over datasets, folds
  and seeds. Finished runs are stored and verified, so a study can be
  resumed, extended and run by several processes. See
  :doc:`/user_guide/studies`.
* Cross-validation schemes ``StratifiedKFold``, ``KFold``,
  ``RepeatedKFold``, ``RepeatedStratifiedKFold``, ``LeaveOneOut``,
  ``GroupKFold`` and ``TimeSeriesSplit``; ``cv`` also takes any object with
  a ``split`` method or a list of index pairs.
* ``RandomizedSearchCV``, ``nested_cross_val_score``,
  ``cross_val_predict``, and ``scoring='balanced_accuracy'``.
* ``evaluate`` and ``confusion_matrix`` for labels of any kind, and
  ``corrected_resampled_ttest`` (Nadeau and Bengio) for two classifiers on
  the same folds.
* ``AccuracyHistory`` records accuracy and balanced accuracy per epoch.
* ``plot_confusion_matrix``, ``plot_training_curves``,
  ``plot_relevances`` and ``plot_irma_directions``.
* ``train_test_split_jax(..., stratify=True)``.

*Reproducibility*

* ``model_fingerprint``, ``file_fingerprint``, ``run_record``,
  ``save_run_record`` and ``compare_models`` in
  ``prosemble.core.reproducibility``. See
  :doc:`/user_guide/reproducibility`.
* Saved models record the versions of prosemble, JAX and NumPy
  (``saved_with_``).

*ONNX export*

* Export of the soft-DTW models, the seven Wasserstein models, the Gaussian
  kernel soft models and further Riemannian models. The
  :doc:`deployment guide </user_guide/deployment>` lists every model and
  manifold.
* ``reject_threshold`` in the ``export_onnx`` method. The graphs return the
  labels of ``predict`` and ``predict_with_rejection``.

*Platforms*

* Python 3.14 and 3.15 are supported. On 3.15 the ``onnx`` extra does not
  install yet, as ``onnxruntime`` has no wheels for it; exporting needs only
  ``onnx``.
* The package declares the lowest versions it is tested with: NumPy 1.25,
  SciPy 1.11.1, scikit-learn 1.3, Matplotlib 3.7, JAX 0.5.3, Chex 0.1.87 and
  Optax 0.2.7.

**Results that differ from 2.5.0**

The entries below describe the current behaviour. Models and functions
listed here can return other values than version 2.5.0; repeat a
computation when it has to be compared with a new one.

*Training of the models*

* :class:`GrowingNeuralGas` implements the complete algorithm of Fritzke
  (1995): nodes without edges are removed, edge ages are reset after the
  ageing step, and a new node takes the reduced error of the node with the
  largest error.
* :class:`NeuralGas`, :class:`DKNeuralGas` and
  :class:`RiemannianNeuralGas` update the prototypes once per sample.
  ``update='batch'`` gives one step per epoch, as in 2.5.0.
  ``loss_history_`` is the normalised neural gas energy.
* :class:`DKNeuralGas` follows the gradient of the kernel distance, and
  :class:`DKHeskesSOM` moves its prototypes to the kernel-weighted mean
  (Villmann, Haase and Kaden, 2015).
* ``kernel_sigma`` of DKNeuralGas, DKHeskesSOM and DKKohonenSOM is by
  default the median distance between the training samples.
  ``kernel_sigma=1.0`` gives the bandwidth of 2.5.0.
* ``lr_ratio`` of the supervised neural gas models scales the update of the
  wrong prototype only; matrices, relevances and kernel widths follow the
  full gradient (Hammer, Strickert and Villmann, 2003). Results with
  ``lr_ratio=1.0`` are unchanged.
* :class:`MedianLVQ` is trained by the generalised EM scheme of Nebel and
  Villmann, in which the cost never decreases. The option ``sigma`` has to
  be set.
* :class:`RSLVQ`, :class:`SLVQ`, :class:`MRSLVQ`, :class:`LMRSLVQ`,
  :class:`PLVQ` and the RSLVQ neural gas models compute their cost in the
  log domain, which keeps the gradient for samples at large distances.
* :class:`SVQOCC_M` and :class:`SVQOCC_LM` hold the scale of their matrices
  fixed; ``normalize_metric=False`` gives the training of 2.5.0. The
  thresholds of SVQOCC_R, SVQOCC_T, SVQOCC_M and SVQOCC_LM start in the
  distance the model uses, and the cross-entropy cost of the SVQOCC models
  is computed in log space.
* :class:`OCWRSLVQ`, :class:`OCDKRSLVQ` and :class:`OCRiemannianRSLVQ`
  trained with labelled outliers start every class at even odds against the
  reference, and ``nu`` is the fraction of training targets rejected for low
  density. Training without outliers is unchanged.
* The Riemannian matrix models use the Riemannian norm of the tangent
  vector by default in the Poincaré ball; RiemannianDKGMLVQ,
  RiemannianDKGRLVQ, RiemannianDKMSMNG and RiemannianDKMSLNG also use it on
  SPD(n). ``tangent_norm='ambient'`` gives the norm of 2.5.0.
* :class:`BGPC` implements the Basic Graded Possibilistic Clustering of
  Masulli and Rovetta (2006), with new defaults for features scaled to
  [0, 1].
* :class:`SNG` trains with the given ``distance_fn``.
* :class:`SOM` uses ``sigma`` as its starting radius; the default, now 4.0,
  gives the maps of 2.5.0. ``fit_label_map`` labels each unit by majority
  vote.
* In :class:`HCM` and ``KMeansPlusPlus`` an empty cluster keeps its
  centroid, and ``random_seed`` applies to PCM and PFCM.

*Training options*

* Supervised training converges after ``convergence_epochs`` (default 5)
  consecutive epochs with a change below ``epsilon``;
  ``convergence_epochs=1`` gives the rule of 2.5.0. The clustering models
  stop at ``epsilon`` in the compiled loop as well.
* ``patience`` counts the epochs without improvement over the best loss.
  ``restore_best`` returns all learned quantities of the best epoch.
* ``ema_decay`` is bias-corrected (Kingma and Ba, 2015), ``lookahead``
  closes with an outer step, and both count updates and keep the
  constraints of the model.
* Mini-batch training uses every row once per epoch, draws rows in
  proportion to ``sample_weight`` and ``class_weight``, and also applies
  with ``callbacks``. Learning-rate schedules, and the neighbourhood
  schedule of the SVQOCC models, extend over the whole training.
* ``optimizer='lbfgs'`` is available in every training loop,
  ``mixed_precision`` also casts the data, and ``gradient_checkpointing``
  works by segments of layers.
* The weights of ``curriculum_weights`` are constants for the gradient.
* ``set_params`` takes effect in the next ``fit``, and a second ``fit``
  equals the first ``fit`` of a new model.
* Copies made for cross-validation, searches and calibration keep the
  ``optimizer`` and ``callbacks`` of the model.

*Predictions and derived quantities*

* ``predict_proba``, ``predict_with_rejection``, ``prototype_win_ratios``
  and ``export_predict`` use the distance the model was trained with, and
  agree with ``predict``.
* ``predict_proba`` of the soft models returns the class posterior of the
  trained model.
* :class:`GRLVQ` and :class:`SRNG` predict with their learned relevances.
* ``predict`` of :class:`IPCM2` and :class:`KIPCM2` returns the cluster of
  the largest typicality.
* ``lambda_matrix`` returns :math:`\Lambda = \Omega \Omega^T`, the matrix of
  the distance. Relevance profiles and eigenvectors computed from it change;
  distances and predictions do not.
* The kernel models find the nearest prototype on the exponent of the
  kernel, which also orders the prototypes for samples far from all of them.
* Models quantized to ``'int8'``, ``'float16'`` or ``'bfloat16'`` compute in
  float32 with the rounded parameters; ``'int8'`` uses one scale per
  feature.
* ``predict_proba`` of :class:`KNN` has its columns in the order of
  ``classes_``, and :class:`NPC` predicts only classes with training
  samples.
* ONNX graphs return the original class labels.

*Manifolds*

* The distance and ``log_map`` of the Poincaré ball are accurate up to the
  boundary. ``SO(n).distance`` returns :math:`\pi` for a rotation by 180
  degrees in one plane, ``SO(n).project`` the nearest rotation, and
  ``SO(n).random_point`` draws from the uniform distribution. The numerical
  bounds on SPD(n) are relative to the largest eigenvalue.

**Input checks**

* Every model refuses NaN and infinite values in ``X``, labels that are not
  whole numbers, and invalid ``sample_weight``, with a message that names the
  problem. A classifier needs at least two classes.
* Settings without effect are reported: :class:`LVQ1`, :class:`LVQ21` and
  :class:`MedianLVQ` refuse settings of the gradient-trained models, unknown
  names in ``freeze_params``, ``lr_scheduler_kwargs`` and ``clone`` raise an
  error, and so does ``gradient_accumulation_steps`` without ``batch_size``.
* The tangent models refuse a ``subspace_dim`` that spans the whole space.
* The threshold one-class models warn when ``y`` holds no outliers, and
  every model warns when ``beta`` has no effect.
* A training step that is not finite is not applied.

**Saving and loading**

* Every model with ``save`` can be loaded with all fitted attributes,
  training settings and its distance function, and training can be
  continued. A distance function of your own is passed to ``load``.
* Files written by 2.5.0 load with these limits:

  - The file does not name the distance. Pass ``distance_fn`` to ``load``
    for a model trained with another one than the default.
  - The models with a network (LVQMLN, PLVQ, the Siamese and image models)
    have to be trained again, as the file does not hold the network.
  - Models with a neighbourhood range can predict, but not continue
    training.

**Documentation**

* :doc:`/getting_started/choosing_a_model` covers every model, and the API
  reference every public function.
* New tutorials: :doc:`/tutorials/all_relevant_features`,
  :doc:`/tutorials/irma_time_series`,
  :doc:`/tutorials/evaluating_classifiers` and
  :doc:`/tutorials/reproducible_model`, with six example scripts.
* :doc:`/benchmarks/index` describes the benchmarks of the repository and
  how to run them.

2.5.0 (2026-11-18)
------------------

**New models and features**

* :class:`OCAlignmentDensity`: a one-class density model of time series.
  Series are generated by prototype series through monotone alignments and
  Gaussian noise, a normalised density fitted by EM. With a one-class
  benchmark on the UCR and UEA archives
  (`#123 <https://github.com/naotoo1/prosemble/pull/123>`_).
* :class:`SoftDTWMRSLVQ`: a soft-DTW prototype classifier for multivariate
  time series that learns a metric over the channels, with a benchmark on
  the UEA multivariate archive (`#122 <https://github.com/naotoo1/prosemble/pull/122>`_).
* Soft (probabilistic) variants of the kernel, Wasserstein and Riemannian
  families: :class:`DKRSLVQ`, :class:`DKMRSLVQ`, :class:`DKLMRSLVQ`,
  :class:`WRSLVQ`, :class:`WMRSLVQ`, :class:`WLMRSLVQ`,
  :class:`RiemannianRSLVQ`, :class:`RiemannianMRSLVQ`
  (`#110 <https://github.com/naotoo1/prosemble/pull/110>`_).
* One-class soft models trained by contrast with a reference distribution,
  which can be fitted to normal samples alone: :class:`OCDKRSLVQ`,
  :class:`OCWRSLVQ`, :class:`OCRiemannianRSLVQ`
  (`#111 <https://github.com/naotoo1/prosemble/pull/111>`_,
  `#112 <https://github.com/naotoo1/prosemble/pull/112>`_,
  `#113 <https://github.com/naotoo1/prosemble/pull/113>`_).
* Temperature calibration of the soft models, ``calibrate``
  (`#114 <https://github.com/naotoo1/prosemble/pull/114>`_).
* :mod:`prosemble.core.evaluation`: Friedman, Nemenyi and Holm-adjusted
  Wilcoxon tests, expected calibration error and selective accuracy; a
  36-dataset classification benchmark
  (`#115 <https://github.com/naotoo1/prosemble/pull/115>`_).
* :class:`SoftDTWRSLVQ`, a soft prototype classifier for time series under
  the soft-DTW divergence, with a benchmark on 24 UCR datasets
  (`#116 <https://github.com/naotoo1/prosemble/pull/116>`_).
* ``prototype_prior`` option of :class:`RiemannianRSLVQ` and
  :class:`RiemannianMRSLVQ`: a Riemannian Gaussian prior at the Karcher
  mean of each class gives the cost a finite minimiser and keeps the
  prototypes near their classes. Off by default, because on small training
  sets the unregularised drift is more accurate (`#126 <https://github.com/naotoo1/prosemble/pull/126>`_).
* Intrinsic prototype updates for the supervised Riemannian models
  (`#106 <https://github.com/naotoo1/prosemble/pull/106>`_).
* The documentation was reorganised: getting-started pages, a user guide
  by task, tutorials, benchmarks, and one API page per model and function,
  with tutorials on covariance matrices, SO(3), the Grassmannian and the
  Poincaré disk (`#117 <https://github.com/naotoo1/prosemble/pull/117>`_, `#119 <https://github.com/naotoo1/prosemble/pull/119>`_, `#120 <https://github.com/naotoo1/prosemble/pull/120>`_, `#121 <https://github.com/naotoo1/prosemble/pull/121>`_, `#127 <https://github.com/naotoo1/prosemble/pull/127>`_).

**Fixes**

* ``optimizer='dpsgd'`` is rejected with an explanation. It never worked
  (the optimizer was built without its required clipping and noise
  arguments), and differentially private SGD needs per-example gradients,
  which the training loops do not compute. Looking it up also raised a
  deprecation warning every time a model was created (`#128 <https://github.com/naotoo1/prosemble/pull/128>`_).
* ``optimizer='noisy_sgd'`` takes its noise key from ``random_seed``, as
  recent optax versions require (`#128 <https://github.com/naotoo1/prosemble/pull/128>`_).
* ``max_iter=1`` no longer crashes the ``lax.scan`` training loops of the
  supervised and unsupervised models (full-batch and mini-batch), NeuralGas,
  KohonenSOM and HeskesSOM: the convergence check took the argmax of an
  empty array of loss changes (`#125 <https://github.com/naotoo1/prosemble/pull/125>`_).
* Training of the supervised gradient-trained models stops at the first
  non-finite loss or parameter update, warns, and keeps the parameters with
  the lowest training loss. Before, such an update silently left NaN
  prototypes and a model that predicted one class. This happened to
  :class:`RiemannianRSLVQ` on SPD matrices with a large ``lr``: on training
  data that it separates, its likelihood-ratio cost has no finite minimiser,
  so the prototypes drift away from the data until they are too
  ill-conditioned for float32. Runs that stay finite are unchanged
  (`#126 <https://github.com/naotoo1/prosemble/pull/126>`_).
* The contrastive one-class models (:class:`OCDKRSLVQ`, :class:`OCWRSLVQ`)
  scale the steps of their prototypes and kernel bandwidths by the spread
  of the target features, so that ``lr`` is relative to the data. On data
  with a small spread in many dimensions the first steps used to throw the
  prototypes beyond the targets, and :class:`OCDKRSLVQ` then gave every
  sample the same score (`#124 <https://github.com/naotoo1/prosemble/pull/124>`_).
* ``devices`` (multi-device training) and ``gradient_checkpointing`` are
  accepted by all supervised models; 76 did not accept them. Models that
  learn more than prototypes failed to predict after multi-device
  training (`#118 <https://github.com/naotoo1/prosemble/pull/118>`_).
* Four cases of silently wrong training results
  (`#104 <https://github.com/naotoo1/prosemble/pull/104>`_).
* Frozen parameters were updated by their raw gradient
  (`#107 <https://github.com/naotoo1/prosemble/pull/107>`_).
* Exact logarithm map for the tangent-space Riemannian models on SO(n)
  (`#108 <https://github.com/naotoo1/prosemble/pull/108>`_).
* A plain ``pip install`` is importable, and CI runs the full test suite
  (`#105 <https://github.com/naotoo1/prosemble/pull/105>`_).
* Dependency updates for security advisories
  (`#99 <https://github.com/naotoo1/prosemble/pull/99>`_, `#100 <https://github.com/naotoo1/prosemble/pull/100>`_, `#101 <https://github.com/naotoo1/prosemble/pull/101>`_, `#102 <https://github.com/naotoo1/prosemble/pull/102>`_, `#103 <https://github.com/naotoo1/prosemble/pull/103>`_,
  `#109 <https://github.com/naotoo1/prosemble/pull/109>`_).

**Development**

* CI builds the documentation for every pull request and fails on any
  Sphinx warning (`#129 <https://github.com/naotoo1/prosemble/pull/129>`_).
* The test suite runs in parallel in CI (pytest-xdist, now part of the
  ``all`` and ``dev`` extras). The tests clear JAX's compiled functions
  after each module, which keeps the memory of each worker from growing
  through the suite (`#129 <https://github.com/naotoo1/prosemble/pull/129>`_).

2.4.0 (2026-08-30)
------------------

* Wasserstein LVQ (:class:`WGLVQ`, :class:`WGRLVQ`, :class:`WGMLVQ`) and the
  Poincaré-ball manifold for hyperbolic data
  (`#88 <https://github.com/naotoo1/prosemble/pull/88>`_).
* Separate learning rates for correct- and wrong-class prototypes in the
  supervised Neural Gas models (``lr_ratio``)
  (`#89 <https://github.com/naotoo1/prosemble/pull/89>`_,
  `#90 <https://github.com/naotoo1/prosemble/pull/90>`_).
* New models :class:`SCMNG`
  (`#90 <https://github.com/naotoo1/prosemble/pull/90>`_) and :class:`SNG`
  (`#93 <https://github.com/naotoo1/prosemble/pull/93>`_).
* One-class models: square-root reparameterisation of the thresholds,
  Voronoi-local initialisation, and formulations aligned with the original
  papers (`#98 <https://github.com/naotoo1/prosemble/pull/98>`_).

2.3.0 (2026-05-24)
------------------

* Twelve Riemannian differentiating-kernel models
  (`#85 <https://github.com/naotoo1/prosemble/pull/85>`_).
* Custom LVQ optimizers, the reject option, curriculum learning, prototype
  regularization and geodesic utilities
  (`#86 <https://github.com/naotoo1/prosemble/pull/86>`_).
* ONNX export with the reject option for supervised models
  (`#87 <https://github.com/naotoo1/prosemble/pull/87>`_).

2.2.0 (2026-05-23)
------------------

* Nine one-class and Neural Gas differentiating-kernel models, and ONNX
  export for all fifteen differentiating-kernel models
  (`#84 <https://github.com/naotoo1/prosemble/pull/84>`_).

2.1.2 (2026-05-23)
------------------

* Six differentiating-kernel models
  (`#83 <https://github.com/naotoo1/prosemble/pull/83>`_).

2.1.1 (2026-05-21)
------------------

* Multi-device data parallelism, gradient checkpointing and custom
  gradient rules (`#81 <https://github.com/naotoo1/prosemble/pull/81>`_).

2.1.0 (2026-05-16)
------------------

* Supervised Neural Gas models on Riemannian manifolds, and ONNX export,
  including Riemannian models on SO(n) and the Grassmannian
  (`#78 <https://github.com/naotoo1/prosemble/pull/78>`_,
  `#79 <https://github.com/naotoo1/prosemble/pull/79>`_).
* Complete parameter documentation and MathJax rendering in all model
  docstrings (`#68 <https://github.com/naotoo1/prosemble/pull/68>`_ to
  `#77 <https://github.com/naotoo1/prosemble/pull/77>`_).

2.0.0 (2026-05-10)
------------------

* :class:`SMNG`, :class:`SLNG` and :class:`STNG` registered as public
  models.

1.1.0 to 1.1.3 (2026-05-09 to 2026-05-10)
-----------------------------------------

* JAX-native :class:`~prosemble.core.pipeline.Pipeline` and
  :class:`~prosemble.core.model_selection.GridSearchCV`
  (`#58 <https://github.com/naotoo1/prosemble/pull/58>`_).
* One-class RSLVQ with Neural Gas cooperation
  (`#59 <https://github.com/naotoo1/prosemble/pull/59>`_).
* The cross-entropy Neural Gas family
  (`#60 <https://github.com/naotoo1/prosemble/pull/60>`_), matrix RSLVQ
  (:class:`MRSLVQ`, :class:`LMRSLVQ`,
  `#62 <https://github.com/naotoo1/prosemble/pull/62>`_) and the RSLVQ-NG
  family (`#64 <https://github.com/naotoo1/prosemble/pull/64>`_).

1.0.0 (2026-05-03)
------------------

* Complete migration to JAX, with 62 models
  (`#57 <https://github.com/naotoo1/prosemble/pull/57>`_).

Earlier releases
----------------

Releases 0.8.0 to 0.9.2 (2023–2024) predate the JAX implementation. See
the `GitHub releases <https://github.com/naotoo1/prosemble/releases>`_.
