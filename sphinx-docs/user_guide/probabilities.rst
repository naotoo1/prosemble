Probabilities, calibration and rejection
========================================

.. currentmodule:: prosemble.models

Every classifier returns class probabilities from ``predict_proba``. How
they are obtained differs between families, and so does how far they can
be trusted:

* The GLVQ-type models (GLVQ, metric learning, Neural Gas, ...) apply a
  softmax to the negative distance to the nearest prototype of each class.
  These scores rank samples sensibly but are not probabilities in a
  statistical sense; on the classification benchmark their log-loss is far
  above that of the probabilistic models.
* The probabilistic models (:doc:`classification/probabilistic`) return
  the class posterior whose log-likelihood they are trained to maximise;
  with one shared distance this is the posterior of a Gaussian mixture.
  The soft models with a kernel, Wasserstein, Riemannian or soft-DTW
  distance can in addition be calibrated (below); after calibration they
  are among the best-calibrated models on the benchmark
  (:doc:`/benchmarks/index`).

When probabilities matter, use a probabilistic model and calibrate it.

Calibration
-----------

The soft models learn their width
:math:`\sigma` on training data they fit closely, so their class
posteriors tend to be too confident.  ``calibrate`` fits a temperature
:math:`T`, dividing every component score by it, that minimises the
negative log-likelihood of data the model was not fitted to.  With
``cv=k`` it fits ``k`` copies of the model on folds of the training data
and uses their scores on the left-out folds; the fitted model is kept.
Calibration changes ``predict_proba`` and ``predict_with_rejection``,
never the labels returned by ``predict``.

.. code-block:: python

   from prosemble.models import WLMRSLVQ

   model = WLMRSLVQ(n_prototypes_per_class=2).fit(X_train, y_train)
   model.calibrate(X_train, y_train, cv=3)     # or calibrate(X_val, y_val)
   proba = model.predict_proba(X_test)
   print(model.temperature_)

On 13 tabular datasets cross-fitted calibration lowered the mean
log-loss of ``DKLMRSLVQ`` from 0.39 to 0.28 and of ``WLMRSLVQ`` from 0.72
to 0.37 (an RBF SVM with Platt scaling: 0.29).  It costs ``cv`` extra
fits.

``calibrate`` is available on :class:`DKRSLVQ`, :class:`DKMRSLVQ`,
:class:`DKLMRSLVQ`, :class:`WRSLVQ`, :class:`WMRSLVQ`, :class:`WLMRSLVQ`,
:class:`RiemannianRSLVQ`, :class:`RiemannianMRSLVQ`,
:class:`SoftDTWRSLVQ` and :class:`SoftDTWMRSLVQ`. The probabilistic
models SLVQ, RSLVQ, MRSLVQ, LMRSLVQ and their neural gas forms do not
have it. The one-class models :class:`OCDKRSLVQ`, :class:`OCWRSLVQ` and
:class:`OCRiemannianRSLVQ` have the method but raise an error: they
have no class posteriors, and their decision boundary is set with
``nu``.

Rejecting uncertain samples
---------------------------

The classifiers with several classes can abstain from a prediction when
the sample lies near the decision boundary. The confidence is the
relative margin between the nearest prototype, :math:`d^+(x)`, and the
nearest prototype of another class, :math:`d^-(x)`, both measured with
the distance the model was trained with:

.. math::

   \text{confidence}(x) = \frac{d^-(x) - d^+(x)}{d^-(x) + d^+(x)}

It lies between 0 (on the boundary) and 1 (at a prototype). It is not a
probability, and rejecting by it is not calibrated. A sample is rejected
when its confidence is below ``threshold``; the default threshold is 0,
which rejects nothing, so give one, or choose it with
``optimal_threshold``. For the one-class models and for CBC the
confidence is 1 for every sample and rejection has no effect.

Rejected samples get the label -1, so -1 must not be one of the class
labels.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)
   model.fit(X_train, y_train)

   # Predict with rejection (uncertain samples get label -1)
   labels = model.predict_with_rejection(X_test, threshold=0.1)
   rejected = labels == -1
   print(f"Rejected {rejected.sum()} of {len(labels)} samples")

   # Compute confidence scores
   conf = model.confidence(X_test)

   # Find the optimal threshold minimizing Chow's risk
   threshold = model.optimal_threshold(
       X_val, y_val,
       cost_reject=0.5,    # rejection costs half of a misclassification
       cost_error=1.0,
   )

   # Accuracy-coverage curve
   thresholds, accuracies, coverages = model.accuracy_coverage_curve(X_val, y_val)

The probabilistic models reject by the posterior instead: a sample is
rejected when the posterior of the label that ``predict`` gives it is
below ``confidence``, or below the ``rejection_confidence`` given to the
constructor. Every accepted label is therefore the label of ``predict``,
under either ``decision_rule`` (see :doc:`classification/probabilistic`).

.. code-block:: python

   from prosemble.models import DKLMRSLVQ

   model = DKLMRSLVQ(n_prototypes_per_class=2, max_iter=200, lr=0.01)
   model.fit(X_train, y_train)
   model.calibrate(X_train, y_train, cv=3)

   labels = model.predict_with_rejection(X_test, confidence=0.8)

Measuring probability quality
-----------------------------

:mod:`prosemble.core.evaluation` provides two measures of predicted
probabilities. The expected calibration error compares the confidence of
predictions with their accuracy; selective accuracy is the accuracy on the
fraction of samples the model is most confident about, which shows what
rejecting the rest would gain.

.. code-block:: python

   import numpy as np
   from prosemble.core.evaluation import (
       expected_calibration_error, selective_accuracy)

   proba = model.predict_proba(X_test)
   # y must give the column of proba: 0 .. n_classes - 1, in the order
   # of model.classes_. Other labels give wrong values without an error.
   y_idx = np.searchsorted(model.classes_, y_test)
   ece = expected_calibration_error(proba, y_idx)
   acc80 = selective_accuracy(proba, y_idx, coverage=0.8)

See :doc:`/tutorials/probabilities` for a complete example.
