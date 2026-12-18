Evaluating and comparing classifiers
====================================

.. currentmodule:: prosemble.models

A test accuracy is one number. This tutorial goes through what stands
behind it on the handwritten digits: how the accuracy developed during
training, which digits are confused with which, and whether the difference
between two models is more than chance.

The data
--------

1797 images of handwritten digits with 8 × 8 pixels each, so 64 features
and ten classes. 30 % of the images are the test part and are not touched
until the model is finished. A quarter of the rest is a validation part
for watching the training.

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np
   from sklearn.datasets import load_digits
   from prosemble.core.utils import train_test_split_jax

   digits = load_digits()
   X = jnp.asarray(digits.data / 16.0, dtype=jnp.float32)    # pixels from 0 to 1
   y = jnp.asarray(digits.target)

   X_train, X_test, y_train, y_test = train_test_split_jax(
       X, y, test_size=0.3, random_seed=0, stratify=y)
   X_fit, X_val, y_fit, y_val = train_test_split_jax(
       X_train, y_train, test_size=0.25, random_seed=0, stratify=y_train)
   # 944 images to fit, 314 to validate, 539 to test

Watching the training
---------------------

The loss is what the optimizer lowers, the accuracy is what is reported.
:class:`~prosemble.core.callbacks.AccuracyHistory` records the accuracy
after every epoch, on the data it is given:

.. code-block:: python

   from prosemble.core import AccuracyHistory, plot_training_curves
   from prosemble.models import GMLVQ

   history = AccuracyHistory(X_fit, y_fit, validation_data=(X_val, y_val))
   model = GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01,
                 random_seed=0, callbacks=[history])
   model.fit(X_fit, y_fit, validation_data=(X_val, y_val))

   plot_training_curves(model, history=history)

.. figure:: /_static/figures/tutorial-evaluation-curves-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-evaluation-curves-dark.png
   :class: only-dark pr-figure

   Loss (left) and accuracy (right) after every epoch, on the images the
   model is fitted to and on the validation images.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Epoch
     - 1
     - 10
     - 50
     - 150
   * - Accuracy on the fitted images
     - 0.797
     - 0.928
     - 0.969
     - 0.971
   * - Accuracy on the validation images
     - 0.793
     - 0.892
     - 0.946
     - 0.949

Three things can be read from the curves. Training has settled: from
epoch 50 on the accuracy stays between 0.968 and 0.974 on the fitted
images and between 0.946 and 0.952 on the validation images. The model
does not overfit: the validation loss flattens and stays flat. Its lowest
value is at epoch 136, and the last epoch is 0.0003 above it. And the
validation accuracy ends 0.02 below the accuracy on the fitted images,
which is the price of judging a model on images it has not seen.

The highest validation accuracy, 0.952, occurs at epoch 67. With 314
validation images one image is 0.003, so 0.952 against 0.949 is a single
image. Choosing the epoch by such a difference would fit the validation
part, not improve the model.

Which digits are confused
-------------------------

Now the test part, once:

.. code-block:: python

   from prosemble.core import plot_confusion_matrix
   from prosemble.core.evaluation import evaluate

   result = evaluate(model, X_test, y_test)
   result.summary()      # accuracy 0.941, balanced accuracy 0.940, n 539
   result.recall         # share of each digit that was recognised
   result.precision      # share of each prediction that is right

   plot_confusion_matrix(result, normalized=True)

.. figure:: /_static/figures/tutorial-evaluation-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-evaluation-dark.png
   :class: only-dark pr-figure

   Rows are the true digits, columns the predicted ones. Each row sums
   to 1.

32 of the 539 test images are wrong, and they are not spread evenly:

.. list-table::
   :header-rows: 1
   :widths: 16 8 8 8 8 8 8 8 8 8 8

   * - Digit
     - 0
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
     - 8
     - 9
   * - Recall
     - 0.962
     - 0.964
     - 0.981
     - 0.909
     - 0.926
     - 0.982
     - 1.000
     - 0.981
     - 0.865
     - 0.833
   * - Precision
     - 0.962
     - 0.869
     - 0.981
     - 0.943
     - 0.962
     - 0.915
     - 0.982
     - 1.000
     - 0.865
     - 0.938

Every 6 is recognised, but only 83 % of the nines and 87 % of the eights.
The counts in ``result.matrix`` say where they go: four of the 52 eights
are taken for a 1, and of the 54 nines three are taken for a 5 and three
for an 8. The digit 1 has a high recall and the second lowest precision:
it is rarely missed, but other digits are taken for it.

Each digit has only 52 to 55 test images, so one image changes a recall
by about 0.02. The table ranks the digits roughly, not to the last place.

Is the metric worth it?
-----------------------

GMLVQ learns a 64 × 64 matrix in addition to the prototypes. Whether that
pays off on these data is a comparison with GLVQ, and one split cannot
answer it: another split gives other numbers. A
:class:`~prosemble.core.study.Study` runs both models on the same folds,
here five folds repeated twice, and keeps every run on disk:

.. code-block:: python

   from prosemble.core import Study
   from prosemble.core.model_selection import RepeatedStratifiedKFold
   from prosemble.models import GLVQ

   study = Study(
       'digits', 'studies',
       datasets={'digits': (np.asarray(X), np.asarray(y))},
       models={'glvq': GLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01),
               'gmlvq': GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01)},
       cv=RepeatedStratifiedKFold(5, 2, random_seed=0),
       seeds=[0],
   )
   study.run(max_runs=6)    # trained 6, remaining 14
   study.run()              # trained 14, reused 6
   study.run()              # trained 0, reused 20

The first call stops after six of the twenty runs, as an interrupted job
would. The second call trains only the fourteen that are missing, and the
third finds nothing left to do. A long comparison can therefore be stopped
and started again without losing work.

.. code-block:: python

   table = study.score_table('accuracy')
   table.models       # ('glvq', 'gmlvq')
   table.table        # [[0.9098 0.9513]]

   study.compare('digits', 'gmlvq', 'glvq', 'balanced_accuracy')
   # mean_difference=0.0413, std_error=0.0096, statistic=4.28, df=9,
   # p_value=0.0020

GMLVQ is better by 0.041 on average over the ten folds. ``compare`` tests
that difference with the corrected resampled t-test, which accounts for
the training samples that the folds share; the ordinary paired t-test
would make the difference look more certain than it is. With p = 0.002 the
metric does help on the digits.

That is a statement about this dataset and these settings. Neither model
was tuned, and each has one prototype per digit.

Next steps
----------

* :doc:`/user_guide/model_selection` has the splitting schemes, grid and
  random search, nested cross-validation for a tuned model, and the tests
  for comparisons over many datasets.
* :doc:`/user_guide/studies` describes what a study keeps on disk, how
  several processes share one, and what happens when a run fails.
* ``examples/evaluation_digits.py`` and ``examples/study_iris.py`` in the
  repository are scripts for the two halves of this tutorial.
