Changelog
=========

.. currentmodule:: prosemble.models

Notable changes in each release. Pull request numbers link to the
details on GitHub.

Unreleased
----------

**New models and features**

* Python 3.14 and 3.15 are supported and tested in continuous
  integration. On 3.15 the ``onnx`` extra does not install yet, as
  ``onnxruntime`` has no wheels for it; exporting needs only ``onnx``
  (see :doc:`/getting_started/installation`).
* ``normalize_metric=True`` holds the scale of the learned matrices fixed:
  after every update each matrix is rescaled so that
  :math:`\operatorname{tr}(\Lambda)` stays at its value for the identity
  start, and only the shape of the distance is learned. In the 22 models
  with a full matrix, from GMLVQ to SVQOCC_LM (list in
  :doc:`/user_guide/classification/metric_learning`). Off by default,
  except in SVQOCC_M and SVQOCC_LM (under "Changed behaviour"); results
  without it are unchanged. The setting is saved with the model.
* IRMA runs with another model: ``IRMA(estimator=...)``. With an
  OCGMLVQ it finds the directions in which labelled outliers differ from
  a normal class, and the fitted model is an OCGMLVQ with the combined
  metric (``predict``, saving and ONNX export as there);
  ``plot_irma_directions`` shows such a model as normal against outlier.
  ``IRMA(estimator=GMLVQ(...))`` equals IRMA with the same settings, whose
  results are unchanged. The rounds of all models share one
  implementation.
* ONNX export of SoftDTWRSLVQ and SoftDTWMRSLVQ, which export refused
  before. The soft-DTW recursion runs as an ONNX ``Scan`` over the
  anti-diagonals of the cost matrix, so the file size does not grow with
  the length of the series, and the exported model, as ``predict``,
  takes series of any length. The labels equal ``predict``, and with
  ``reject_threshold`` the exported model rejects as
  ``predict_with_rejection`` does, with the calibrated confidence after
  ``calibrate``.
* ONNX export of RiemannianSRNG, RiemannianRSLVQ and OCRiemannianRSLVQ on
  SPD(2) and SPD(3), which export refused before. The graph computes
  :math:`W^{-1/2}` of each prototype at export and the eigenvalues of
  :math:`W^{-1/2} X W^{-1/2}` in closed form, with the numerically
  stable invariants of Habera and Zilian (arXiv:2511.00292); the printed
  discriminant formula there has a sign error in its term :math:`r_{10}`,
  which the deployment guide states. The exported labels equal
  ``predict`` and ``predict_with_rejection``. Larger SPD matrices and the
  tangent-space models on SPD(n) stay refused.
* ONNX export of the Gaussian kernel soft models DKRSLVQ, DKMRSLVQ,
  DKLMRSLVQ and OCDKRSLVQ. The graph computes the kernel of the plain
  difference or of its image under the learned map (one map, or one per
  prototype), takes the nearest prototype on the kernel exponent as
  ``predict`` does, and the posterior on the kernel distance. The exported
  labels equal ``predict`` and ``predict_with_rejection``, also far from
  every prototype, where the kernel distance rounds to 2.
* ONNX export of RiemannianRSLVQ, RiemannianMRSLVQ and OCRiemannianRSLVQ,
  which export refused before. RiemannianRSLVQ and OCRiemannianRSLVQ are
  exported on SO(n), with the chordal distance, and in the Poincare
  ball, with the geodesic distance; RiemannianMRSLVQ on SO(n), the
  Grassmannian and the Poincare ball, with the tangent coordinates in
  the orthonormal frame. The soft models have the reject option, with
  the calibrated posterior after ``calibrate``. On the Grassmannian and
  on SPD(n) the distance models are still refused: their distances need
  a singular value or eigendecomposition.
* RiemannianSMNG, RiemannianSLNG and RiemannianSTNG on SO(n) with
  ``tangent_norm='manifold'`` are exported; the export refused them
  before.
* ONNX export of the seven Wasserstein models (WGLVQ, WGRLVQ, WGMLVQ,
  WRSLVQ, WMRSLVQ, WLMRSLVQ, OCWRSLVQ), which export refused before. The
  graph adds the variance term of each prototype to its metric distance;
  for the soft models it uses the learned width, and after ``calibrate``
  the confidence of the reject option is the calibrated posterior. The
  exported labels equal ``predict`` and ``predict_with_rejection``.
* The method ``export_onnx`` of the supervised models takes
  ``reject_threshold``, as the function
  ``prosemble.core.onnx_export.export_onnx`` already did.
* ``decision_rule`` on the 17 soft models (SLVQ, RSLVQ, MRSLVQ, LMRSLVQ,
  their neural gas forms, and the kernel, Wasserstein, Riemannian and
  soft-DTW RSLVQ models): ``'nearest'`` predicts the class of the nearest
  prototype, ``'posterior'`` the class with the largest posterior. Each
  model keeps the rule it used before as its default, so ``predict`` does
  not change. ``predict_proba`` is the posterior under both rules.
  ``predict_with_rejection``, ``export_predict`` and the ONNX graphs
  follow the rule.
* :class:`~prosemble.core.study.Study` trains every model on every
  dataset, fold and seed, writes each run to disk when it has finished
  and trains only the missing runs when called again, so a comparison
  survives an interruption and can be extended by models, datasets or
  seeds. All models and seeds get the same folds. Each run carries a
  signature over the settings of its model, the fingerprint of its data,
  its fold and its seed; a finished run with another signature stops the
  study with the names and values of what changed
  (``StudyChangedError``) and nothing is overwritten. One study can be
  run by several processes at once. Runs keep their predictions, their warnings,
  the epochs trained and the time taken; ``score_table`` gives the mean
  per dataset and model, ``compare`` tests two models on one dataset. See
  :doc:`/user_guide/studies`.
* ``corrected_resampled_ttest`` in ``prosemble.core.evaluation``: the t-test
  of Nadeau and Bengio for the scores of two classifiers on the same
  cross-validation folds. The ordinary paired t-test treats the folds as
  independent; in a simulation without a true difference it reported one
  in 55.6 % of the cases for ten times repeated 10-fold cross-validation,
  the corrected test in 4.2 %.
* Reproducibility tools in ``prosemble.core.reproducibility``:
  ``model_fingerprint`` (SHA-256 of the fitted parameters: equal exactly
  for bit-identical models), ``run_record`` and ``save_run_record``
  (versions, platform, settings, seed and fingerprints of model, data and
  splits as JSON), ``file_fingerprint`` to pin data files, and
  ``compare_models`` for runs from different machines, which are rarely
  bit-identical. With a guide page and a checklist for published results.
* ``train_test_split_jax(..., stratify=True)`` keeps the class proportions
  in the test set.
* Saved models record the versions of prosemble, JAX and NumPy they were
  produced with (``saved_with_`` after ``load``).
* :class:`IRMA`: Iterated Relevance Matrix Analysis. Finds the directions
  that separate the classes round by round, each round a :class:`GMLVQ`
  that cannot use the earlier directions, until the accuracy is at chance.
  Shows which features carry class information beyond the dominant
  direction, projects data on the directions (``transform``), returns the
  classifier of any round (``round_model``), and combines the directions
  into one metric. With a benchmark against :class:`GMLVQ`.
* ``plot_irma_directions``: every direction in one figure, with the samples
  along it, the relevance of the features with its standard deviation over
  the cross-validation folds, the accuracy of its round, and the relevances
  of all rounds combined with the accuracy of that classifier.
* ``IRMA.fit(..., initial_directions=...)`` blocks given directions from
  the first round on, for example a known device or site effect, and
  ``IRMA(min_accuracy=...)`` also ends the rounds when the accuracy of a
  round is not above a chosen value. ``blocked_directions_`` holds what was
  blocked.
* Benchmark of :class:`GLVQ`, :class:`GMLVQ` and :class:`IRMA` on test data
  with noisy, missing or corrupted features
  (``benchmarks/irma/robustness.py``).
* ``balanced_accuracy_score_jax``, and ``scoring='balanced_accuracy'`` in
  ``cross_val_score`` and ``GridSearchCV``.
* ``AccuracyHistory``: a callback that records the accuracy and the
  balanced accuracy after every epoch, on the training data and on
  validation data, for the supervised prototype models.
  ``plot_training_curves(model, history=...)`` draws it next to the loss.
* Cross-validation schemes in ``prosemble.core.model_selection``:
  ``StratifiedKFold``, ``KFold``, ``RepeatedKFold``,
  ``RepeatedStratifiedKFold``, ``LeaveOneOut``, ``GroupKFold`` and
  ``TimeSeriesSplit``. ``cv`` of ``cross_val_score`` and ``GridSearchCV``
  accepts them, any object with a ``split`` method, or a list of index
  pairs, and both take ``groups``. An integer ``cv`` gives the same folds
  as before.
* ``RandomizedSearchCV``: tries a chosen number of parameter settings drawn
  at random from lists or distributions, as an alternative to
  ``GridSearchCV`` for many parameters or continuous ranges.
* ``nested_cross_val_score``: the accuracy of a model whose hyperparameters
  are tuned by a grid or a random search, with every test set kept away
  from the search.
* ``cross_val_predict``: for every sample the prediction of a model that
  was not trained on it.
* ``confusion_matrix`` and ``evaluate`` in ``prosemble.core.evaluation``:
  the confusion matrix for labels of any kind, with the row-normalised
  matrix, recall, precision and F1 per class, accuracy and balanced
  accuracy. Scores that would divide by zero are NaN.
* ``plot_confusion_matrix``, ``plot_training_curves`` (training and
  validation loss per epoch) and ``plot_relevances`` (feature relevances as
  sorted bars for every model with a relevance vector or matrix).
* ``strict_distance`` in KohonenSOM, HeskesSOM, NeuralGas and
  GrowingNeuralGas, and in their kernel forms DKKohonenSOM, DKHeskesSOM and
  DKNeuralGas. These models train with the squared Euclidean distance (the
  kernel forms with the kernel distance) and use ``distance_fn`` only to
  assign samples afterwards. ``fit`` now gives a warning when ``distance_fn``
  is another function; with ``strict_distance=True`` it raises a ValueError.
  Off by default; results are unchanged.
* Restricted tangent distance (Saralajew and Villmann, 2016):
  ``subspace_bound`` on every model with a tangent subspace:
  :class:`GTLVQ`, :class:`STNG`, :class:`TCELVQ_NG`, :class:`OCGTLVQ`,
  :class:`OCGTLVQ_NG`, :class:`SVQOCC_T`, :class:`SiameseGTLVQ`,
  :class:`ImageGTLVQ`, :class:`RiemannianSTNG`,
  :class:`RiemannianDKSTNG`, :class:`RiemannianDKMSTNG` and
  :class:`RiemannianDKRSTNG`. The tangent distance measures the distance
  to the whole subspace of a prototype, so a sample far away along it is
  at distance zero; with a bound :math:`c` the distance is to the part of
  the subspace with coefficients in :math:`[-c, c]`. In the Poincaré ball
  an unbounded subspace of a hierarchy can turn towards the centre and run
  through the other classes; there the Riemannian models now use a bound
  of 1.0 by default. On the other manifolds and for the Euclidean models
  the default is no bound, as before. Models with a bound export
  to ONNX.

**Changed behaviour**

* In the supervised neural gas models whose distance has parameters (SRNG,
  SMNG, SCMNG, SLNG, STNG, the kernel versions DKGLVQ_NG, DKGMLVQ_NG,
  DKGRLVQ_NG and the Riemannian ones), ``lr_ratio`` scaled every gradient
  that passes through the closest wrong-class prototype's distance,
  including that of the matrices, relevances and kernel widths. Hammer,
  Strickert and Villmann (2003) give the ratio to the prototype update
  only (their eq. 2) and update the parameters of the distance with the
  full gradient (eq. 3). The scaled metric update was not the gradient of
  the cost: with the default ``lr_ratio=0.5`` it pulled the matrix of SMNG
  and SLNG towards zero at every step (on diabetes, SMNG's sum of squared
  matrix entries fell from 8 to 0.0002 in 300 steps). The ratio now scales
  the wrong prototype's update alone, as in the paper. Results with
  ``lr_ratio=1.0`` and the prototype updates are unchanged. Over 12
  datasets (5-fold, 300 steps) the mean accuracy changed by +0.8 points
  for SMNG, +0.4 for SLNG, +1.6 for SRNG and -1.2 for STNG, none of them
  significant.
* ``lr_ratio`` is no longer listed among the parameters of RSLVQ_NG,
  MRSLVQ_NG and LMRSLVQ_NG, which do not take it.
* RiemannianDKGLVQ, RiemannianDKGMLVQ and RiemannianDKGRLVQ took
  ``lr_ratio`` (documented default 0.5) but did not use it, so they always
  trained with equal rates. They now use it, in the same way, and its
  default is 1.0, the rate they trained with: results with the default
  are unchanged.
* On SPD(n), RiemannianDKMSMNG and RiemannianDKMSLNG measure the tangent
  vector in the orthonormal frame by default (``tangent_norm='manifold'``,
  before ``'ambient'``): with the ``lr_ratio`` fix above, it classified
  better on every training set of the covariance data of the tutorials.
  ``tangent_norm='ambient'`` gives the old setting, and saved models keep
  the setting they were trained with.
* SVQOCC_M and SVQOCC_LM use ``normalize_metric=True`` by default. Their
  cost does not fix the scale of the matrices, which shrank during
  training; at zero every sample is accepted and training cannot leave
  it. SVQOCC_LM with the Brier cost reached a zero matrix in 3000 steps
  and accepted every outlier. On iris, wine, breast cancer and digits
  (three normal classes each, 5-fold, 100 to 3000 steps) the fixed scale
  raised the mean balanced accuracy with the contrastive cost by 0.02 to
  0.06 and left it unchanged with the Brier cost. ``normalize_metric=False``
  gives the old training. Files saved by 2.5.0 load with False, the value
  they were trained with.
* :class:`GrowingNeuralGas` follows the algorithm of its paper (Fritzke,
  1995). Since version 1.0.0 it differed in five points: nodes that had
  lost all their edges were kept; the edge between the two nearest nodes
  was renewed before the ageing, so its age was 1 and not 0; the
  second-nearest node moved even when it was not connected yet; an edge
  was removed when its age reached ``max_age``, not when it exceeded it;
  and a new node got half the sum of the errors of its two neighbours, not
  the halved error of the node with the largest one. The old training is
  not kept as an option; version 2.5.0 has it. Over eight datasets
  (30 nodes, five seeds) the error on held-out samples stayed the same
  within the variation between seeds, except for two half-moons, where it
  fell by 5.5 % and the graph had the two parts of the data for every seed.
* The threshold one-class models (OCGLVQ and the 21 models built on it)
  warn when ``y`` holds no outliers. Only outliers keep their
  thresholds from growing; fitted to normal samples alone they came to
  accept every sample, with no sign of it (after 300 steps on 4-D
  Gaussian data, 12 of the 22 accepted all of a far-away outlier group).
  The warning names OCDKRSLVQ and OCWRSLVQ, which learn from normal
  samples alone.
* SVQOCC, SVQOCC_R, SVQOCC_M, SVQOCC_LM and SVQOCC_T warn as well when
  ``y`` holds no outliers. Without them the thresholds are not fitted to a
  boundary, and the variants with a learned metric came to accept most or
  all of a far-away outlier group.
* The warning that ``beta`` has no effect, and the no-outlier warnings
  above, point at the user's call to ``fit``; the ``beta`` warning
  pointed at a line inside prosemble.
* :class:`MedianLVQ` is trained by the generalised EM scheme of its
  papers (Nebel and Villmann). It maximises a smooth count of correctly
  classified samples, and a prototype moves only when the move raises
  the bound, so the cost never decreases. Before, the weights were ad
  hoc and each prototype was chosen on its own, so the prototypes of a
  class collapsed onto one sample. On standardised iris with three
  prototypes per class and a 30 % test split, 3 of the 9 prototypes
  were distinct and the test accuracy was 0.80; now all 9 are distinct
  and the test accuracy is 0.93 to 0.98 for ``sigma`` from 0.05 to 0.5.
  The new ``sigma`` option has no default and must be set before
  ``fit``. ``loss_history_`` is now the negative log cost.
* ``predict_with_rejection`` of SLVQ, RSLVQ, MRSLVQ, LMRSLVQ and their
  neural gas forms labelled an accepted sample with the class of the
  largest posterior, while ``predict`` gave the class of the nearest
  prototype; near the class borders an accepted label could differ from
  ``predict``. It now keeps the label of ``predict`` and rejects it when
  the posterior of that label is below the threshold. Their ONNX graphs
  with ``reject_threshold`` used the relative distance margin of GLVQ as
  confidence; they now use the same posterior and reject as
  ``predict_with_rejection`` does.
* ``LVQ1``, ``LVQ21`` and ``MedianLVQ`` accepted the settings of the
  gradient-trained models (``optimizer``, ``batch_size``,
  ``class_weight``, ``lr_scheduler``, ``callbacks``, ``patience``,
  ``restore_best``, ``ema_decay``, ``lookahead``, ``freeze_params``,
  ``mixed_precision``, ...) and ignored them; ``distance_fn`` was used by
  ``predict`` but not in training, and MedianLVQ ignored ``lr``. ``fit``
  now raises a ``ValueError`` naming each of these settings that differs
  from its default.
* Supervised models end training for convergence after five epochs in a
  row whose loss changed by less than ``epsilon``, where they ended at
  the first such epoch. A single small change occurs by chance while the
  loss is still falling: of 36 trainings of GLVQ, GRLVQ and GMLVQ the old
  rule ended 29 early, with a test accuracy up to 0.019 away from that of
  the full training; the new rule ended 20, all with the accuracy of the
  full training. The number of epochs is the new setting
  ``convergence_epochs`` of every supervised model: 5 by default, 1 for
  the earlier rule, None to always run ``max_iter`` epochs. Trainings
  that ended early by chance now run longer, and their results can
  change slightly.

**Fixes**

* The package now declares the versions it needs. It allowed Optax from
  0.2.0, but training by gradient steps stopped with an error below
  0.2.7; that version needs JAX 0.5.3 or later. SciPy was imported but not
  declared. The lower limits are now NumPy 1.25, SciPy 1.11.1,
  scikit-learn 1.3, Matplotlib 3.7, JAX 0.5.3, Chex 0.1.87 and Optax
  0.2.7, and the tests are run with exactly these versions as well.
* A wheel built from a source tree without its git history left out
  ``prosemble.core``, ``prosemble.models`` and ``prosemble.datasets``.
  The wheels on PyPI (checked from 0.8.0 on) were complete. The wheel is no
  longer marked as compatible with Python 2.
* ``log_map`` of ``HyperbolicPoincare`` was too short near the boundary of
  the ball: for two points of radius 0.999 at distance 0.96 its length was
  0.46, and at radius 0.9999 it was 0.004. The Möbius addition is now
  computed without cancellation and the length without rounding to the
  boundary, so it equals ``distance``. Its gradient is finite where the
  two points coincide. The tangent-space models and their ONNX graphs use
  the same formula. Results for points further inside the ball do not
  change beyond rounding.
* ``SO(n).project`` returned a reflection instead of a rotation for even
  ``n`` when the determinant of the matrix is negative, and for odd ``n``
  a rotation that is not the nearest one. It now returns the nearest
  rotation. Matrices with a positive determinant give the same result as
  before.
* ``curriculum_weights`` with ``mode='soft'`` and ``'linear'`` was
  differentiated together with the loss, so a gradient step could raise
  the loss of a hard sample to lower its weight. The weights are now
  constants for the gradient.
* ``sklearn.base.clone`` refused 104 models: the constructor stored
  ``lr_scheduler_kwargs=None`` as ``{}``, and scikit-learn requires every
  setting to be kept as given. It is now kept as given.
* OCAlignmentDensity had no ``get_params`` and ``set_params``, so
  :func:`~prosemble.core.model_selection.clone`,
  ``cross_val_score`` and ``GridSearchCV`` of
  :mod:`prosemble.core.model_selection` refused it. It now has both, as
  every other model.
* ``partial_fit`` of the one-class models OCDKRSLVQ, OCWRSLVQ and
  OCRiemannianRSLVQ read the labels 0, 1 and 2 as target, outlier and
  reference, whatever ``target_label`` was, so with ``target_label=1`` the
  loss was infinite. It now uses the target label of ``fit``, completes the
  batch with samples of the reference distribution, as ``fit`` does, and
  accepts a batch without ``y``.
* A parameter setting whose score is NaN could leave the ranking of
  ``GridSearchCV`` and ``RandomizedSearchCV`` unsorted, so that a worse
  setting was chosen. Such settings are now ranked last, with a warning,
  and an error is raised when no setting has a score.
* Keywords in ``lr_scheduler_kwargs`` that the schedule does not know were
  ignored without a word, for example ``end_value`` with
  ``'cosine_decay'``. ``fit`` now refuses them and names the keywords the
  schedule takes.
* After a training with ``batch_size`` that diverged in the Python loop,
  the model kept the optimizer state of the failed epoch, and the next
  ``partial_fit`` turned the prototypes into NaN; when only the last
  update of the epoch failed, the prototypes were NaN at once. It now
  keeps the parameters of the best finite epoch and the state before the
  failed one. ``partial_fit`` itself no longer applies an update
  that is not finite: it warns and leaves the model as it was.
* ``export_predict`` of the one-class models returned wrong labels unless
  the two labels were 0 and 1.
* The neighbourhood range of the SVQOCC models with ``batch_size`` shrank
  in every update by the factor meant for an epoch and was at
  ``lambda_final`` after a few epochs. It now gets there after
  ``max_iter`` epochs, as without ``batch_size``.
* Labels that did not occur in ``fit`` were accepted in
  ``validation_data`` and ``partial_fit`` when the classes were
  0, 1, ..., C-1. They now raise an error, as for other classes.
* ``predict_proba`` of :class:`KNN` returned wrong columns for labels other
  than 0, 1, ..., C-1. The columns now follow the new attribute
  ``classes_``.
* :class:`NPC` could predict a class without training samples, for example
  class 2 when ``NPC()``, whose default is three classes, was fitted on two.
  It is no longer predicted. Labels outside 0, ..., ``n_classes`` - 1 raise
  an error; their samples were left out without a notice.
* SVQOCC, SVQOCC_R, SVQOCC_M, SVQOCC_LM and SVQOCC_T with
  ``cost_function='cross_entropy'`` did not train. In float32 the
  acceptance of a sample well inside its threshold rounds to 1, so
  :math:`\log(1 - r)` was :math:`-\infty` from the first step, and training
  stopped as diverged with the initial parameters. The same cost is now
  computed in log space, where it stays finite; on two test sets the
  models now accept all normal samples and reject the outliers. The other
  two costs are unchanged.
* SVQOCC_R accepted almost every sample of data with more than a few
  features. Its thresholds started at the mean Euclidean distance, while
  the model compares them with a distance whose weights sum to 1, which is
  smaller by a factor of the number of features; from there the thresholds
  got no gradient. SVQOCC_M and SVQOCC_LM did the same with a
  ``latent_dim`` well below the number of features. The thresholds of the
  four variants now start at the mean over the targets of the distance the
  model itself uses. SVQOCC_R and SVQOCC_T give other results than before,
  SVQOCC_M and SVQOCC_LM only with ``latent_dim`` below the number of
  features.
* IRMA with ``beta`` set and the identity transfer function said
  that ``beta`` has no effect up to nine times, mostly under the names of
  its internal round models. It now says it once, as IRMA, before the
  rounds.
* OCWRSLVQ, OCDKRSLVQ and OCRiemannianRSLVQ trained with labelled
  outliers could accept no target at all. All offsets started from one
  value averaged over targets and outliers; outliers far outside the
  reference pulled it down by about 30 nats, so the targets started as
  reference samples and training did not recover (iris and digits, one
  class against the rest: 0 % of the test targets accepted). Each class
  now starts at even odds against the reference. The decision level
  ``threshold_`` is now the ``nu``-quantile of the quantity ``predict``
  compares, :math:`\log(p_T - p_O)`, instead of the target density
  alone, so ``nu`` is again the fraction of training targets rejected
  for low density; when more than ``nu`` of the targets lie where the
  outlier density is the larger, the level is :math:`-\infty` (before, the
  quantile could interpolate to nan, and every score was nan). One class
  against the rest, means over three splits: 86 to 94 % of the test
  targets are accepted on iris and digits (0 % before), 84 to 92 % on
  wine and breast cancer, at an AUROC of 0.992 to 1.000. Models fitted
  without labelled outliers do not change.
* The class posteriors of the soft models (``predict_proba``,
  ``predict_with_rejection`` and ``class_log_posterior``) lost precision
  for large logits, as calibration with a small temperature gives: with
  logits of size 2000 they were up to 9e-5 away from the exact value.
  The largest logit of each sample is now subtracted first, which does
  not change the posterior; the error is below 2e-6 there, and about
  1e-7 on the calibrated models of the iris and wine data, where it was
  about 1e-6.
* ONNX export of RiemannianSRNG, RiemannianSMNG, RiemannianSLNG and
  RiemannianSTNG in the Poincare ball stopped with an ``AttributeError``.
  They are exported now, with the geodesic distance and the tangent
  vectors of the ball, and their labels equal ``predict``.
* ``optimizer='lbfgs'`` failed in every training loop, because its line
  search needs the loss and a way to evaluate it, which the update was
  not given. It now trains, also with ``freeze_params``, where the frozen
  entries are zeroed before the line search.
* A learning-rate schedule counted optimizer updates but had the length
  ``max_iter``, which is the number of epochs. With mini-batches a decay
  reached its end within the first epochs and the remaining epochs ran
  at the final rate. The default length is now the number of updates of
  the training.
* ``gradient_accumulation_steps`` without ``batch_size`` only divided the
  number of updates, because every step saw the same data. It now raises
  a ValueError.
* ``fit(resume=True)`` after ``set_params(freeze_params=...)``, and
  ``fit(resume=True)`` of a loaded one-class soft model (OCDKRSLVQ,
  OCWRSLVQ), failed with an optimizer state of the wrong structure. The
  saved state is now matched to the optimizer of the new fit and a fresh
  state is used when it does not fit.
* ``save`` kept neither the training settings nor ``transfer_fn``: a
  loaded model trained with the defaults (``partial_fit`` moved frozen
  parameters) and lost its transfer function. Both are now in the file;
  a setting that is not plain data is named in a warning.
* ``mixed_precision`` cast only the parameters, so most of the computation
  stayed in float32, and image models failed with a type error. The data
  is now cast as well. The GLVQ ratio ``(d_a - d_b) / (d_a + d_b)`` is
  formed in float32 (:func:`prosemble.core.losses.glvq_mu`), because its
  guard ``1e-10`` is zero in float16 and two zero distances gave NaN;
  results in float32 are unchanged up to the last digit. A float16 step
  whose scaled gradient overflows is computed again without the scale.
* ``gradient_checkpointing`` checkpointed the loss as a whole, which keeps
  every activation for the backward pass and saved no memory. The
  network layers are now run in segments of about sqrt(L) layers; for
  16 layers of width 512 the temporary memory of a training step falls
  from 696 MB to 328 MB with JAX 0.12.1 on a CPU. With JAX 0.10.2, the
  newest for Python 3.11, it rises instead (to 860 MB).
* The neural-gas, growing-neural-gas and SOM models (with their kernel
  forms and RiemannianNeuralGas) accepted ``callbacks`` without calling
  them; NeuralGas, DKNeuralGas, GrowingNeuralGas, RiemannianNeuralGas,
  KIPCM and KIPCM2 accepted ``patience`` and ``restore_best`` without
  using them. All now act on them. ``restore_best`` of the SOM models
  returned the prototypes one update after the epoch of the lowest loss;
  it now returns the prototypes that loss was measured at.
* ``KNN``, ``NPC``, ``SOM``, ``BGPC`` and ``OCAlignmentDensity`` accepted
  NaN in ``X``; they now refuse it like the other models.
* ``BGPC`` did not follow its source, the Basic Graded Possibilistic
  Clustering of Masulli and Rovetta (2006), and its defaults gave
  memberships far above 1 and centroids that ran together. The possibility
  level :math:`\alpha` is now fixed at ``alpha_init`` (default 0.7 instead
  of 1); before, a wrong formula made it negative. The width :math:`\beta`
  now falls, with ``beta_final=0.005`` instead of 10 as default, for
  features scaled to [0, 1], and the distance is squared. New options:
  ``alpha_final`` lets :math:`\alpha` move linearly to another value, a
  variation in the paper, and ``full_schedule=True`` runs all iterations
  whatever ``tol`` is. Values of :math:`\alpha` outside (0, 1] are refused,
  and a growing :math:`\beta` gives a warning. Results of ``BGPC`` change.
* A ``BGPC`` that was fitted a second time predicted with the centroids of
  the first fit. ``predict``, ``predict_proba`` and ``get_typicality`` now
  use those of the last fit.
* ``PCM`` and ``PFCM`` with ``init_method='random'`` drew another start at
  every ``fit`` of the same object. A second fit now repeats the first, as
  in the other models.
* ``SNG`` trained with the squared Euclidean distance whatever
  ``distance_fn`` was, and used ``distance_fn`` only in ``predict``. It now
  trains with it too. The default is unchanged.
* ``RiemannianNeuralGas`` has ``export_predict``.
* The Gaussian kernel distance :math:`2(1 - e^{-s})` rounds to 2 in
  float32 for every prototype once :math:`s` exceeds about 17 (about six
  bandwidths), so a sample far from all prototypes went to the first
  one. ``predict``, the nearest prototype of the one-class kernel models,
  ``prototype_win_ratios``, the best-matching unit of DKKohonenSOM and
  the ONNX graphs now take the winner on :math:`s`, which orders the
  prototypes in the same way and does not round to a constant.
* The same at the other end for the exponential kernel (DKGMLVQ,
  DKGMLVQ_NG, OCDKGMLVQ, OCDKGMLVQ_NG): the term
  :math:`e^{x^T \hat\Lambda x}`, common to all prototypes, hid the others
  for a sample far from the prototypes, the distances were equal or
  overflowed, and the sample went to the first prototype. In
  RiemannianDKGMLVQ, RiemannianDKMSMNG, RiemannianDKMSLNG and
  RiemannianDKMSTNG the distances :math:`e^q - 1` were equal once
  :math:`q` exceeded 20. ``predict``, ``prototype_win_ratios``, the
  nearest prototype of the one-class models and the ONNX graphs now find
  the winner without the common term and without the limit, and
  ``decision_function`` of the two one-class models no longer returns NaN
  for such samples.
* DKHeskesSOM moved its prototypes to the plain neighbourhood mean, the
  update of HeskesSOM, so the kernel entered only the choice of the
  winner. It now moves them to the kernel-weighted mean at which the
  batch gradient of the kernel Heskes energy vanishes (Villmann, Haase
  and Kaden, 2015, eq. 2.1 and 2.2).
* ``predict`` of IPCM2 and KIPCM2 returns the cluster of the largest
  typicality. It took the largest membership, whose cost levels off far
  from a cluster, so on two clear groups most samples of one group could
  go to the cluster of the other. ``predict_proba`` is unchanged.
* The ONNX graphs of ``IPCM`` and ``IPCM2`` assigned each sample to the
  nearest centroid; they now reproduce ``predict``.
* ``prototype_diversity_loss`` failed in the compiled training loop,
  because it read the number of classes from traced labels. It is now
  one block-diagonal log-determinant and works under ``jit``.
* The tangent models (GTLVQ, STNG, TCELVQ_NG, the one-class tangent
  models, SVQOCC_T, SiameseGTLVQ, ImageGTLVQ and the Riemannian STNG
  models) accepted a ``subspace_dim`` as large as the space of their
  basis. Such a subspace contains every difference, so every tangent
  distance was 0 and the predictions were rounding noise. ``fit`` now
  raises a ``ValueError``.
* ``beta`` set without a transfer function that uses it (the default
  identity) was ignored without notice in the 44 models where it is only
  the slope of the transfer function; ``fit`` now warns. In the one-class
  models ``beta`` also shapes the score and nothing changes.
* ``patience`` waited for one epoch, whatever its value: training ended
  at the first epoch that did not improve on the epoch before, so
  ``patience=5`` and ``patience=50`` stopped at the same epoch as the
  default. It now ends training when the monitored loss has not fallen
  more than ``epsilon`` below its best earlier value for that many epochs
  in a row.
* ``restore_best`` and ``patience`` of :class:`RSLVQ_NG`,
  :class:`MRSLVQ_NG` and :class:`LMRSLVQ_NG` compared losses that cannot
  be compared: the neighbourhood range shrinks in every step, and the loss
  of a misclassified sample grows with it. On overlapping classes they
  returned one of the first epochs. The epochs are now compared by the loss
  at ``gamma_final``; ``best_loss_`` and the validation loss are that loss,
  and ``loss_history_`` is unchanged.
* A setting changed with ``set_params`` on a model that had been fitted
  was ignored by the next ``fit`` in the compiled full-batch loop, which
  went on with the learning rate, ``epsilon``, ``max_iter`` and margin of
  the first fit. Cross-validation and grid search were not affected,
  because they train copies.
* The same held for NeuralGas, KohonenSOM, HeskesSOM and their kernel
  forms, which went on with every setting of the first fit.
* ``confusion_matrix_jax`` raises an error for labels that are not integers
  in ``[0, n_classes)``. It used to return a matrix of zeros for such
  labels, for example for the classes 5, 7 and 9, without any notice.
* The fuzzy and possibilistic clustering models (FCM, PCM, FPCM, PFCM,
  AFCM, HCM, IPCM, IPCM2 and their kernel forms) ignored settings changed
  with ``set_params`` after a first ``fit``, too, and trained with those of
  the first.
* A second ``fit`` of the same model on other data with the same shape
  kept values of the first data in the compiled loop: the target class
  the one-class models find when ``target_label`` is not given, the
  reference distribution of OCDKRSLVQ, OCWRSLVQ and OCRiemannianRSLVQ
  (the last for SPD matrices and points of the Poincaré ball), and the prior of RiemannianRSLVQ and
  RiemannianMRSLVQ with ``prototype_prior=True`` and ``use_scan=True``. A
  second ``fit`` now gives the result of a new model. Models fitted once
  were not affected.
* ``predict_proba`` of :class:`RSLVQ`, :class:`SLVQ`, :class:`MRSLVQ`,
  :class:`LMRSLVQ`, :class:`RSLVQ_NG`, :class:`MRSLVQ_NG` and
  :class:`LMRSLVQ_NG` returns the class posteriors of the trained mixture.
  It used to apply a softmax to the distance to the nearest prototype of
  each class, which ignored the width ``sigma`` and the other prototypes of
  a class, so it was not the posterior the models are trained on.
  ``predict`` is unchanged; ``predict_with_rejection`` thresholds the new
  posteriors.
* The documentation no longer describes the soft models with a metric or
  kernel bandwidth per prototype as Gaussian mixtures: their scores are not
  normalised densities, and they are discriminative classifiers.
* ``lambda_matrix`` (and ``relevance_matrix`` of :class:`RiemannianSMNG`)
  returns the matrix of the distance the model computes,
  :math:`\Lambda = \Omega \Omega^T` for :math:`\Omega` of shape
  (features, latent dimensions). It used to return
  :math:`\Omega^T \Omega`, which is a different matrix unless
  :math:`\Omega` is symmetric, and has the wrong shape when ``latent_dim``
  is smaller than the number of features. Relevance profiles and
  eigenvectors computed from it change; distances and predictions do not.
  Affected: :class:`GMLVQ`, :class:`SMNG`, :class:`MCELVQ_NG`,
  :class:`MRSLVQ`, :class:`MRSLVQ_NG`, :class:`SiameseGMLVQ`,
  :class:`ImageGMLVQ`, :class:`WGMLVQ`, :class:`RiemannianSMNG`,
  :class:`OCGMLVQ`, :class:`OCMRSLVQ`, :class:`SVQOCC_M` and the one-class
  models derived from them.
* ``plot_relevance_matrix`` plots the matrix of :class:`GMLVQ` and the other
  matrix models; it looked for an attribute that no model has and drew an
  empty figure.
* ``batch_size`` is used when ``callbacks`` are given. A supervised model
  with a callback used to train on the full batch whatever ``batch_size``
  said, without notice. Models trained with both options change; models
  with only one of them do not.
* :class:`CBC` and :class:`ImageCBC` train with callbacks; they used to
  stop with a ``KeyError`` at the first epoch.
* A copy of a model has the ``optimizer`` and the ``callbacks`` of the
  original. ``get_params`` reported the defaults for both, so
  ``cross_val_score``, ``cross_val_predict``, ``GridSearchCV``,
  ``RandomizedSearchCV``, ``nested_cross_val_score`` and the temperature
  calibration trained their copies with Adam and without callbacks,
  whatever the model was given, and ``run_record`` wrote ``'adam'``.
  Cross-validated scores of models with another optimizer change; models
  with the default optimizer are not affected. The same holds for
  ``n_classes`` and ``similarity_fn`` of :class:`CBC` and
  :class:`ImageCBC`.
* ``set_params`` changes the training. It used to set the attribute only,
  while the optimizer and the random key had been built in the
  constructor, so ``set_params(lr=...)``, ``set_params(optimizer=...)``
  and ``set_params(random_seed=...)`` had no effect, and with them a grid
  search over ``model__lr`` or ``model__random_seed`` of a
  :class:`~prosemble.core.pipeline.Pipeline`: all candidates were trained
  with the settings of the original. ``set_params`` now runs the
  constructor again, keeps what was fitted and leaves the model unchanged
  when a value is refused.
* ``get_params`` lists the settings the constructor of the model takes.
  For 65 classes it also listed settings of a parent class that the model
  fixes itself (``n_prototypes_per_class`` of the one-class models,
  ``distance_fn`` of the manifold models); ``clone`` stopped with a
  ``TypeError`` for 14 of them (the one-class neural-gas models,
  :class:`OCDKRSLVQ`, :class:`OCWRSLVQ`, :class:`OCRiemannianRSLVQ`), which
  could therefore not be cross-validated.
* ``clone`` refuses a name that is not a setting of the model. For models
  whose constructor has no ``**kwargs``, such as :class:`GMLVQ`, a
  misspelled name was dropped: a grid search over it trained equal models
  and reported a best value of a setting that was never applied.
* A name in ``freeze_params`` that the model does not train is an error
  that lists the names it trains; it used to freeze nothing, without
  notice.

* Data a model cannot use raises a ``ValueError`` that says what
  is wrong, in every model. It used to be accepted:

  - NaN or infinite values in ``X``, in ``fit``, ``predict``,
    ``predict_proba``, ``transform`` and every other method that takes
    ``X``, and in ``validation_data``. ``predict`` returned class 0 for
    such a row. ``fit`` of the supervised models warned that the training
    diverged and returned a model all the same; :class:`NeuralGas`,
    :class:`GrowingNeuralGas`, :class:`KohonenSOM`, :class:`HCM` and
    :class:`KFCM` returned centres that were NaN, without notice. The
    message gives the number of such values and the position of the first.
  - Labels with a fractional part, such as 0.5. They were cut off, so a
    ``y`` with six values was trained as three classes. Labels that are
    NaN, that are not numbers, or that are not one per sample are refused
    as well. Whole numbers stored as floats are accepted as before.
  - A ``y`` with one class for a classifier, which trained to a loss of
    -1 with nothing to separate. The one-class models take a single
    label value as before.
  - ``sample_weight`` with negative, NaN or infinite values, with a sum of
    zero, or of another length than ``X``.

* A loaded model computes the distance it was trained with. ``save`` did
  not store ``distance_fn``, so ``load`` built the model with the default
  distance: a :class:`GLVQ` trained with the Manhattan distance on the
  wine data predicted another class for 3 of 178 samples after loading,
  without notice. This held for every model with a ``distance_fn``, the
  clustering models included, and for ``similarity_fn`` of :class:`CBC`.
  The distance, kernel and similarity functions of prosemble are now
  stored by name, also inside a ``functools.partial``. A function of your
  own is not stored: ``save`` warns, and ``load`` stops until it is given,
  ``Model.load(path, distance_fn=...)``. Loading a file does not import
  code from outside prosemble.

  Files written by 2.5.0 and earlier do not name the distance. They load
  as before, with the default distance; for a model that was trained with
  another one, give it to ``load``.

* Every model can be saved and loaded, and the loaded model has all that
  the trained one had. This failed, each time with an error, for:

  - :class:`LVQMLN`, :class:`PLVQ`, :class:`SiameseGLVQ`,
    :class:`SiameseGMLVQ`, :class:`SiameseGTLVQ`, :class:`ImageGLVQ`,
    :class:`ImageGMLVQ`, :class:`ImageGTLVQ` and :class:`ImageCBC`: the
    weights of their network were not written to the file, so a loaded
    model raised ``NotFittedError`` at the first prediction. They are now
    in the file, and training continued after ``load`` gives the same
    parameters as training continued in memory. A file of these models
    written by 2.5.0 or earlier cannot be restored; ``load`` says so
    instead of returning a model that cannot predict.
  - :class:`KohonenSOM`, :class:`HeskesSOM`, :class:`DKKohonenSOM` and
    :class:`DKHeskesSOM`: ``load`` stopped with a ``TypeError``. Their
    files from earlier versions can be loaded now.
  - :class:`GrowingNeuralGas`: ``save`` stopped with a ``TypeError``. The
    same happened to any model that was given a NumPy number as a
    setting, such as ``lr=np.float32(0.01)``.

  Fitted attributes that were absent after ``load`` are restored:
  ``history_`` of eleven fuzzy clustering models, ``gamma_`` of the
  Riemannian neural-gas models, ``best_loss_``, and ``loss_history_`` and
  ``n_iter_`` of :class:`OCAlignmentDensity`. ``save`` now writes every
  fitted attribute of a model, whether or not its class lists it.
* Training can be continued after ``load`` for every model whose ``fit``
  takes ``resume``. For the 48 models with a neighbourhood range that
  shrinks during training (the supervised neural-gas variants such as
  :class:`SRNG` and :class:`SMNG`, their one-class and Riemannian
  relatives, and the five ``SVQOCC`` models), ``fit(resume=True)`` on a
  loaded model stopped with an ``AttributeError``, because the factor by
  which the range shrinks was not in the file. It is now, and training
  continued after ``load`` gives the same parameters as training continued
  in memory. A file of these models written by 2.5.0 or earlier can be
  loaded to predict, but not to train further.
* A loaded Wasserstein model (:class:`WGLVQ`, :class:`WGRLVQ`,
  :class:`WGMLVQ`, :class:`WRSLVQ`, :class:`WMRSLVQ`, :class:`WLMRSLVQ`,
  :class:`OCWRSLVQ`) computes with exactly the numbers of the saved one.
  These models work with the logarithm of the prototype variances, the
  file held the variances only, and the logarithm taken again after
  ``load`` could differ from the trained one in the last bit (about
  ``6e-8``). On some machines that reached the last digits of the scores.
  The file now holds the logarithm as well.
* Quantized models predict correctly. A model loaded from a file written
  with ``save(path, quantize='int8')``, or quantized in memory with
  ``quantize('int8')``, computed with the stored 8-bit codes without their
  scale: its predictions were wrong, with no error or warning (a
  :class:`GLVQ` on iris went from 94 % to 33 % accuracy, every sample
  assigned to one class). ``'float16'`` models computed in half precision,
  where squared distances overflow for data with values in the thousands
  (:class:`GLVQ` on the wine data: every distance infinite). ``'bfloat16'``
  files could not be loaded at all, and :class:`ImageGLVQ`,
  :class:`ImageGMLVQ` and :class:`ImageGTLVQ` raised a ``TypeError`` when
  asked to predict after quantizing.

  Quantizing is now a matter of storage only. The parameters of a
  quantized model are float32 arrays holding the rounded numbers, and all
  arithmetic is float32, so ``model.prototypes_.dtype`` is ``float32``
  after ``quantize()`` where it used to be the small type. A model
  quantized in memory predicts exactly like the model loaded from the
  quantized file, for all 128 model classes. ``'int8'`` stores every
  feature on its own scale between its smallest and its largest value,
  instead of one scale around zero for the whole array, which lost the
  small features next to large ones and everything when the data lay far
  from the origin. ``'float16'`` refuses parameters it cannot hold.
  ``dequantize()`` keeps the rounded numbers and only ends the quantized
  state. A quantized file no longer contains the state of the optimizer.
  Quantized files of earlier versions are read with their scale.
* Fuzzy and possibilistic clustering, found by an audit of every update
  rule against the objective it belongs to:

  * The compiled loop of FCM, PCM, FPCM, PFCM, AFCM, HCM and their
    kernel forms ran ``max_iter`` steps whatever ``epsilon`` said, and
    ``n_iter_`` was always ``max_iter``. It now ends where the Python
    loop (used with callbacks, ``patience`` or ``restore_best``) ends, so
    both give the same model.
  * ``random_seed`` had no effect on PCM and PFCM with the default start
    from FCM.
  * In HCM and ``KMeansPlusPlus`` a cluster that lost all its samples had
    its centroid moved to the origin. It keeps its centroid.
  * ``KMeansPlusPlus()`` without a seed and ``BGPC(init='kmeans++')``
    raised an error.
  * ``FCM(init_method=...)`` was ignored. ``'kmeans++'`` now does what the
    docstring says and an unknown name is refused. A second ``fit`` of the
    same FCM object starts like the first.
  * ``KPCM`` lost ``k`` when saved.

* The costs of SLVQ, RSLVQ, MRSLVQ, LMRSLVQ, PLVQ and the RSLVQ-NG family
  are computed in the log domain. Before, the logarithm was taken of a
  probability plus ``1e-10``: the cost of a sample could not exceed
  23.03 and a sample far on the wrong side had no gradient at all, so
  these models did not train on data with large distances (unscaled
  features, many dimensions) and stopped after two epochs. Measured on
  the unscaled breast cancer data, test accuracy of MRSLVQ rose from
  0.612 to 0.932 and of LMRSLVQ from 0.612 to 0.945; SLVQ on the
  standardised digits rose from 0.807 to 0.946. In the RSLVQ-NG family
  the same cap had removed the updates of the last part of training,
  when the range is small; on the standardised digits RSLVQ_NG rose
  from 0.876 to 0.903. The guide and the docstrings of the RSLVQ-NG
  family stated the limit of a small range as RSLVQ; RSLVQ is the limit
  of a large range.
* Where the tools meet the models, found by the same audit:

  * ``export_onnx`` wrote the internal class numbers into the graph: a
    model trained on the classes 3 and 7 answered 0 and 1 from ONNX. The
    exported model now returns the labels ``predict`` returns, also for
    CBC and PLVQ.
  * ``export_onnx`` exported WGMLVQ and WGRLVQ without the variance term
    of their distance (82 % agreement with ``predict`` in a test) and
    ignored ``reject_threshold`` for Riemannian models. Both are refused
    with a message.
  * A study and a run record described an optimizer built with optax, or
    a ``functools.partial``, by a name that was the same for every
    setting. A study with ``optax.adam(0.5)`` in place of
    ``optax.sgd(0.001)`` reused the finished runs of the other optimizer.
    Functions are now described by their name and the values they were
    built with, objects by their class and public attributes.
  * DKRSLVQ, DKMRSLVQ, DKLMRSLVQ, WRSLVQ, WMRSLVQ, WLMRSLVQ, SoftDTWRSLVQ
    and SoftDTWMRSLVQ could not be used in ``cross_val_score``, the
    searches, ``Pipeline`` or ``Study``: their ``fit`` did not name ``y``
    and they were taken for unsupervised models.
  * ``compare_to_reference(scores, reference=-1)`` compared the reference
    with itself and corrected for one comparison too many.
  * ``load`` raised ``AttributeError`` for a ``pathlib.Path``.

* Helper functions of ``prosemble.core`` shown in the training guide:
  ``prototype_diversity_loss`` returned ``inf`` with a NaN gradient as
  soon as a class had more than one prototype, the case it exists for
  (the kernel of a class was padded with copies of one row);
  ``curriculum_weights`` gave weights above 1 that grew with the loss
  when the threshold was negative, as with the GLVQ mu, and
  ``apply_curriculum_to_loss`` then returned NaN, and it ignored
  ``schedule``; both take a ``width`` now. ``knnc`` failed without
  ``n_classes``; ``padded_batches`` failed when ``batch_size`` was more
  than twice the number of samples; the gradient of
  ``cosine_similarity_matrix`` was NaN at a zero row;
  ``hypergradient_descent`` accepted any ``inner_optimizer`` and used
  none (it raises for anything but ``'sgd'`` now). The curriculum
  example of the guide called the function with arguments it does not
  have. Docstrings corrected: ``rank_scaled_gaussian`` (its value is
  largest for the farthest prototype, and no model uses it),
  ``sparse_relevance_proximal`` (it does not make softmax relevances
  sparse), the update rule of ``hypergradient_descent`` (sign), and four
  statements in ``prosemble.core.distance``.
* Riemannian neural gas and the manifolds, compared equation by
  equation with the papers they follow:

  * The distance in the Poincaré ball had a constant added to its
    denominator and its argument held above ``1 + 1e-6``. Near the
    boundary it came out too short (13.72 instead of 14.98 for two points
    at radius 0.999) and the distance of a point to itself was 0.0014. It
    is now the distance of the ball model as printed in the guide, with
    ``d(x, x) = 0``. The supervised models on the ball
    (:class:`RiemannianSRNG`, :class:`RiemannianRSLVQ`,
    :class:`RiemannianDKGLVQ`, :class:`OCRiemannianRSLVQ` and the models
    built on them) trained and predicted with a second copy of the old
    formula, which also held two points closer than 0.0014 at that
    distance with a zero gradient; they now take the distance from the
    manifold.
  * ``SO(n).distance`` returned 0 for two rotations that differ by exactly
    180 degrees in a plane. It is computed from the rotation angles and
    returns :math:`\pi` there; for all other rotations the value agrees
    with the former one to rounding.
  * :class:`RiemannianNeuralGas` returned prototypes of the wrong shape on
    the Poincaré ball, whose points are vectors.
  * The SPD manifold raised eigenvalues below fixed numbers (``1e-6`` in
    ``project``, ``1e-10`` in the matrix roots). The bounds are now those
    numbers times the largest eigenvalue, so matrices of any scale are
    treated alike, as the geometry requires. Data with eigenvalues below
    ``1e-6`` were distorted before; nothing changes for a matrix whose
    largest eigenvalue is 1.
  * :class:`RiemannianNeuralGas` follows its reference in four more
    points. The prototypes are updated once per sample
    (``update='online'``, the default; the former single step per epoch
    is ``update='batch'``). The step bound measures the step in the
    metric of the manifold. ``loss_history_`` holds the neural gas energy
    with its normalisation :math:`1/(2C(\lambda))` and the mean over the
    samples. ``adjacency_`` and ``topology(X)`` give the neighbourhood
    graph of the trained prototypes. Results of this model change with
    the new default.
  * ``SO(n).random_point`` was described as uniform but was not: the
    first entry of every rotation it returned was negative, and the mean
    rotation angle on SO(3) was 2.52 instead of 2.21. The columns of the
    QR factor are now signed, which gives the uniform distribution.
    :class:`OCRiemannianRSLVQ` draws its reference samples on SO(n) from
    it; its accuracy on a test with three target groups did not change
    (AUC 0.994 to 0.996 before and after).
  * Described more exactly, with no change of the models: what the
    kernel distance of :class:`RiemannianDKGLVQ` is on each manifold
    (a feature-space distance only on SO(n)), and which length the
    matrix models :class:`RiemannianSMNG`, :class:`RiemannianSLNG` and
    :class:`RiemannianSTNG` give the tangent vector.
  * The matrix models on manifolds take the new option ``tangent_norm``:
    the length of the tangent vector before the matrix acts on it.
    ``'manifold'`` is the Riemannian norm at the prototype, with which
    the identity matrix gives the geodesic distance; ``'ambient'`` is the
    former behaviour, the entries of the vector as stored. In the
    Poincaré ball the stored length is the geodesic length times
    :math:`(1 - \|w\|^2)/2`, so a prototype near the boundary saw every
    sample as close. The default is now ``'manifold'`` in the Poincaré
    ball for :class:`RiemannianSMNG`, :class:`RiemannianSLNG`,
    :class:`RiemannianSTNG`, :class:`RiemannianDKGMLVQ`,
    :class:`RiemannianDKGRLVQ` and the kernel models built on them, and
    on SPD(n) for :class:`RiemannianDKGMLVQ` and
    :class:`RiemannianDKGRLVQ`; elsewhere it stays ``'ambient'``, which
    classified at least as well there. Test accuracy on the tree data in
    the ball rose from 0.40 to 0.81 (SMNG), 0.16 to 0.87 (SLNG) and
    0.15 to 0.54 (STNG), and on covariance matrices from 0.59 to 0.95
    (DKGMLVQ) and 0.90 to 0.96 (DKGRLVQ). Results of these models on
    these manifolds change; ``tangent_norm='ambient'`` gives the former
    ones. Model files written before load with ``'ambient'`` and predict
    as they did. ONNX export on SO(n) is for ``'ambient'``, its default.
  * :class:`RiemannianSTNG`, :class:`RiemannianDKSTNG`,
    :class:`RiemannianDKMSTNG` and :class:`RiemannianDKRSTNG` did not
    write ``tangent_norm`` into their files. In the Poincaré ball, where
    its default is ``'manifold'``, a loaded model therefore measured the
    tangent vector as stored and predicted differently from the model
    that was saved. The option is now saved by all fourteen matrix
    models.

* :class:`NeuralGas` and :class:`DKNeuralGas` follow the reference of
  the algorithm in the two points corrected in the Riemannian neural gas.
  The prototypes are updated once per sample, as the class description
  has always stated (``update='online'``, the default; the former single
  step per epoch along the mean is ``update='batch'``).
  ``loss_history_`` holds the neural gas energy with its normalisation
  :math:`1/(2C(\lambda))` and the mean over the samples; the stopping
  test still compares the sum without the normalisation. Results of
  both models change with the new default: on five data sets the
  quantization error after the same number of epochs was lower in all
  fifteen settings tried.
* :class:`DKNeuralGas` moves its prototypes along the gradient of the
  kernel distance, as its reference prescribes. Before, the kernel
  distance only ranked the prototypes and the step was the Euclidean one;
  the ranking is the same for both distances, so the model returned the
  prototypes of :class:`NeuralGas`. The step now carries the kernel value
  :math:`\kappa(x, w_k)`, and the constant :math:`2/\sigma^2` of the
  gradient is taken into the learning rate. On clean data the kernel
  distortion changed by less than 3 % in all nine settings tried; with
  points far outside the data added to the training set, a tenth of its
  size, it was lower in all nine.
* The default ``kernel_sigma`` of DKNeuralGas, DKHeskesSOM and
  DKKohonenSOM is ``'median'``, the median distance between the training
  samples; it was 1.0 whatever the data. For 20 standardised features a
  sample then weighs about :math:`e^{-20}` in the step of a prototype,
  and most prototypes of DKNeuralGas and DKHeskesSOM stayed on the samples
  they started from. ``kernel_sigma=1.0`` gives the former bandwidth;
  ``kernel_sigma_`` holds the value used.
* ``ema_decay``: the running average started at the initial parameters,
  so the fitted model kept the weight ``ema_decay ** t`` on the untrained
  start after ``t`` updates (0.905 at a decay of 0.999 and 100 epochs).
  It now starts at zero and is divided by ``1 - ema_decay ** t``, as in
  section 7.2 of Kingma and Ba (2015): a weighted mean of the parameters
  seen in training. In mini-batch training it counts updates, where it
  counted epochs.
* ``lookahead``: a training that ended between two outer steps returned
  the slow weights of the last one, and one shorter than ``sync_period``
  returned the initial model. One closing outer step now takes in the
  updates made since. In mini-batch training ``sync_period`` counts
  updates, as in Algorithm 1 of Zhang et al. (2019), where it counted
  epochs.
* ``ema_decay`` and ``lookahead`` averaged the neighbourhood range of the
  neural gas models with its earlier values, which undid part of its
  schedule (an SRNG ended at a range of 0.46 or 0.085 where the schedule
  says 0.01), and returned subspace bases that were no longer
  orthonormal. Quantities that are not trained keep the value of the
  schedule, and the constraints of the model are restored.
  Results of trainings with either option change; in our comparison on
  three data sets the test accuracy was higher or equal in 124 of 132
  combinations of model, data set and setting.
* ``restore_best=True`` restored the prototypes of the best epoch
  together with the metric, relevances, widths, thresholds or backbone
  of the last epoch. All learned quantities now come from the best
  epoch. Without validation data the restored parameters were also one
  step later than the recorded lowest training loss; they are now the
  parameters that loss was computed at.
* :class:`GRLVQ` and :class:`SRNG`: ``partial_fit`` and
  ``fit(resume=True)`` applied the softmax to the relevances a second
  time, which spread them towards equal values (relevances of 0.999 on
  one of four features became about 0.29 after five calls). Training
  now goes on from the relevances that were learned.
* Mini-batch training in the compiled loop filled the last batch with
  the first rows of the data when the number of samples was not a
  multiple of ``batch_size``, so these rows counted twice in every
  epoch, and a ``batch_size`` above the number of samples did not give
  full-batch training. Every row is now used once per epoch: full
  batches, then one smaller batch with the rest, as in the Python loop.
  Results of such trainings change.
* ``sample_weight`` and ``class_weight`` with mini-batches were applied
  inside each batch, so every batch counted the same whatever its
  weights, and at ``batch_size=1`` the weights had no effect. The rows
  of an epoch are now drawn with probability proportional to their
  weight over the whole data set, as in full-batch training.
* Outputs other than ``predict`` used the plain distance of the base
  class in the models that measure distances in their own way (a learned
  matrix or subspace, a backbone, a kernel, a manifold):
  ``predict_proba``, ``prototype_win_ratios``, ``confidence`` and
  ``predict_with_rejection`` of the reject option, and
  ``export_predict``. For 53 of the 72 classifiers at least one of them
  disagreed with ``predict``; a GMLVQ could predict one class and give
  probability 1 to another. Every model now has one function for the
  distance it was trained with, and all these outputs use it.
  ``export_predict`` exports the model's own ``predict`` and takes the
  input size from the data, where it took the width of the prototypes
  and failed for the models with a backbone.
* :class:`GRLVQ` and :class:`SRNG` predicted without their relevances
  (plain Euclidean distance). ``predict`` and ``predict_proba`` now weigh
  the features by the learned relevances, as the training does;
  predictions of fitted models of these two classes can change.
* :class:`SOM` predicted 0 for every sample: ``fit_label_map`` left all
  units with label 0. Each unit now takes the label most of its samples
  carry, as the calibration of SOM_PAK does, and ``predict`` gives a
  sample the label of the nearest labelled unit; units without samples
  stay unlabelled. ``fit_label_map(y)`` labels with the samples given to
  ``fit``, ``fit_label_map(y, X)`` with other labelled samples, and the
  labels are returned as given. A SOM fitted a second time went on
  using its first map in ``transform`` and ``predict``; it now uses the
  new one, and the label map of the old map is dropped.
* :class:`SOM` ignored ``sigma``: the neighbourhood radius always started
  at 4 grid steps. ``sigma`` is now the starting radius, and its default
  is 4.0 (it was 1.0), so maps trained with the default are unchanged;
  maps trained with an explicit ``sigma`` change. Without ``grid_size``
  the first ``fit`` wrote its grid size into ``grid_size``, so later fits
  on more data kept the first size; ``grid_size`` now stays as given and
  the size used is ``grid_size_``.
* :class:`NPC` fitted a second time went on using its first prototypes in
  ``predict_proba`` and ``get_distance_space``; ``predict`` was right.
  Both now use the new prototypes.
* :class:`KNN` fitted a second time went on predicting from its first
  training data, in ``predict``, ``get_proba``, ``predict_proba`` and
  ``distance_space``, and a changed ``n_neighbors`` had no effect once
  one of them had run. On iris, refitted on other data, it scored 0.33
  on that data, a new KNN 0.96. Both now take effect; a new KNN gives
  the same results as before.

**Documentation**

* Tutorial :doc:`/tutorials/irma_time_series`: IRMA on the Trace series.
  Every round and the combined classifier are drawn with the series over
  time, the prototypes, the class densities, the samples on the leading
  eigenvectors, the balanced accuracy, the relevance and the signed
  weights of the direction. The text covers how to read the weights of a
  round, how far to trust the later rounds, ``min_accuracy``, and what a
  comparison at fixed time steps cannot see.
* Three tutorials: :doc:`/tutorials/all_relevant_features` (IRMA on the
  wine data, with three classes), :doc:`/tutorials/evaluating_classifiers`
  (accuracy per epoch, confusion matrix and a study of two models on the
  handwritten digits) and :doc:`/tutorials/reproducible_model` (run
  record, save and load, further training, the three storage formats).
  Their figures and numbers come from ``make_figures.py``.
* Six example scripts for the same tools: ``irma_wine.py``,
  ``evaluation_digits.py``, ``model_selection_iris.py``, ``study_iris.py``,
  ``reproducibility_iris.py`` and ``save_load_quantize_iris.py``.
* :doc:`/getting_started/choosing_a_model` names :class:`IRMA` and says
  how to tune, evaluate and compare a model. The start page links to the
  guides on evaluation, studies and reproducibility.
* :doc:`/getting_started/choosing_a_model` now names every model, family
  by family, with what each is for and the settings that matter, and says
  how to run and read an IRMA analysis. A test fails when a model is
  missing from it. For data with normal samples only, it now points to
  :class:`OCDKRSLVQ` and :class:`OCWRSLVQ`, as :class:`OCGLVQ` needs
  labelled outliers. The neural gas guide says that RSLVQ_NG starts as
  RSLVQ only with a large ``gamma_init``; the clustering guide counts 14
  fuzzy models and describes ``tipifier`` as the exponent on the
  typicalities.
* The training guide described an iteration with ``batch_size`` as one
  batch. It is an epoch: one pass through all batches. The guide now also
  names every option that selects the Python loop.
* Every page of the documentation was read against the code, and its
  examples were run. Statements that did not hold were corrected, among
  them: mixed precision computes in float32 and gradient checkpointing
  saves no memory at present; learning-rate schedules count optimizer
  updates, not epochs; ``LVQ1``, ``LVQ21`` and ``MedianLVQ`` ignore most
  training options; ``lr_ratio`` is not a setting of the cross-entropy and
  RSLVQ neural gas models; the ONNX tables list 91 exportable classes, of which ``IPCM`` and
  ``IPCM2`` do not reproduce ``predict``; the reject confidence lies in
  [0, 1]; ``DKKohonenSOM`` gives the map of ``KohonenSOM``; the list of
  settings a saved file does not hold is complete. The API pages now list
  every public function of ``prosemble.core``.
* The documentation no longer shows benchmark results. A result holds
  only for the datasets, settings and version it was obtained with, so
  :doc:`/benchmarks/index` now describes the benchmarks in the repository,
  how they compare methods and how to run them. The guides on time series
  and metric learning no longer quote benchmark results; each result file
  in ``benchmarks/`` now states the date and the commit it was recorded
  with.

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
