Studies: many runs, kept and continued
======================================

.. currentmodule:: prosemble.core.study

A comparison in a paper is rarely one training run. It is several models on
several datasets, each over the folds of a cross-validation and a few
seeds: soon a few hundred runs that take hours, on a machine that may be
switched off in between. A :class:`Study` organises such a comparison. It
writes every run to disk when the run has finished, trains only what is
missing when it is called again, and refuses to continue when the design
is no longer the one the stored runs were made with.
:doc:`/tutorials/evaluating_classifiers` ends with a small study of two
models on one dataset.

A first study
-------------

.. code-block:: python

   import numpy as np
   from prosemble.core import Study
   from prosemble.core.model_selection import StratifiedKFold
   from prosemble.core.pipeline import Pipeline, StandardScaler
   from prosemble.datasets import load_breast_cancer_jax, load_iris_jax
   from prosemble.models import GLVQ, GMLVQ, GRLVQ

   def iris():
       data = load_iris_jax()
       return np.asarray(data.input_data), np.asarray(data.labels)

   def breast_cancer():
       data = load_breast_cancer_jax()
       return np.asarray(data.input_data), np.asarray(data.labels)

   def scaled(model):
       return Pipeline([('scale', StandardScaler()), ('model', model)])

   study = Study(
       'lvq-comparison', 'studies',
       datasets={'iris': iris, 'breast-cancer': breast_cancer},
       models={'glvq': scaled(GLVQ(max_iter=50, lr=0.01)),
               'grlvq': scaled(GRLVQ(max_iter=50, lr=0.01)),
               'gmlvq': scaled(GMLVQ(max_iter=50, lr=0.01))},
       cv=StratifiedKFold(5, random_seed=0),
       seeds=[0, 1, 2])

   study.run()
   # {'trained': 90, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 0}

Two datasets, three models, five folds and three seeds are 90 runs. A
dataset is a tuple ``(X, y)``, or ``(X, y, groups)``, or a function that
returns one; a function is called only when its dataset is needed, and one
dataset is in memory at a time. A model is any estimator with ``fit``,
``predict`` and ``get_params``; every run trains a fresh copy.

Two rules make the runs comparable:

* **The folds belong to the dataset.** They are computed once per dataset
  and are the same for every model and every seed, so two models can be
  compared fold by fold. ``cv`` takes what
  :func:`~prosemble.core.model_selection.cross_val_score` takes: a number
  of folds, a splitter, or a list of index pairs.
* **The seed belongs to the model.** Each seed in ``seeds`` is set as the
  ``random_seed`` of the model, for a pipeline of each of its steps. It
  changes the start of the prototypes and the order of the mini-batches,
  not the folds. A model without ``random_seed`` is trained once per seed
  with the same result each time.

Further options of ``Study``:

* ``scoring``: the scores computed for every run, as names
  (default ``('accuracy', 'balanced_accuracy')``) or as a dictionary
  ``{name: function(y_true, y_pred)}``.
* ``split_seed`` (default 0): the seed of the folds when ``cv`` is a
  number. :func:`~prosemble.core.model_selection.cross_val_score` seeds
  its folds with 42, so ``Study(cv=5)`` and ``cross_val_score(cv=5)`` do
  not use the same folds unless ``split_seed=42`` is given.
* A list of index pairs as ``cv`` fits one dataset only; a study with
  several datasets needs a number or a splitter.

Stopping and continuing
-----------------------

``run`` can be called as often as needed. Each call looks at every run of
the design, leaves the finished ones alone and trains the others:

.. code-block:: python

   study.run(time_limit=10)       # start no new run after 10 seconds
   # {'trained': 38, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 52}
   study.run()                    # the next day
   # {'trained': 52, 'reused': 38, 'failed': 0, 'busy': 0, 'remaining': 0}
   study.run()
   # {'trained': 0, 'reused': 90, 'failed': 0, 'busy': 0, 'remaining': 0}

The same happens after a crash or a power cut. A run counts as finished
only when its last file, ``result.json``, exists, and that file is
written in one step after everything else. A run that was interrupted has
no such file; it is trained again from the beginning and what it left
behind is removed. The study that was interrupted ends with exactly the
results of one that ran in one go.

``max_runs=n`` limits a call to ``n`` runs, ``verbose=True`` prints a line
for each run as it finishes, and :meth:`Study.plan` gives the state of
every run (``'finished'``, ``'pending'``, ``'interrupted'``, ``'training'`` or
``'changed'``) without training anything.

A changed design is refused
---------------------------

The danger of results that are collected over days is that something
changes in between: a learning rate is adjusted, a file is replaced, and
afterwards a table holds runs of two different experiments under one name.
A study prevents this. Each run carries a signature, the SHA-256 of

* the class and the settings of the model, nested estimators included,
* the fingerprint of the data, and of the groups if there are any,
* the row indices of its fold and the settings of the splitter,
* its seed, and the names of the scores.

Before a finished run is reused, its stored signature is compared with the
one the study would give it now. If they differ the study stops and says
where:

.. code-block:: python

   study = Study('lvq-comparison', 'studies', ...,
                 models={'glvq': scaled(GLVQ(max_iter=80, lr=0.01)), ...})
   study.run()
   # StudyChangedError: run ('iris', 'glvq', 0, 0) of study 'lvq-comparison'
   # was finished with other settings or data. Differences:
   # estimator.parameters.steps[1][1].parameters.max_iter (was 50, now 80).
   # A finished run is not replaced: give the changed model or dataset
   # another label, or the study another name.

Nothing is trained and nothing is overwritten. The data are covered in the
same way: one changed value in ``X``, two rows that have changed places, or
another seed of the splitter are named as ``data.fingerprint`` or
``split_fingerprint``.

What may change is the size of the study. A new model label, a new dataset
or further seeds add runs and leave the others untouched:

.. code-block:: python

   models['glvq-80'] = scaled(GLVQ(max_iter=80, lr=0.01))
   Study('lvq-comparison', 'studies', ..., models=models).run()
   # {'trained': 30, 'reused': 90, 'failed': 0, 'busy': 0, 'remaining': 0}

Two things are outside the signature, and you should know them:

* A function among the settings (a distance, an initializer) is identified
  by its name and by the values it was built with, not by its code: an
  optimizer made with ``optax.adam(0.001)`` and one made with
  ``optax.adam(0.5)`` are told apart, and so are two ``functools.partial``
  of one function with other arguments. If you edit the body of your own
  function, give the model a new label.
* The versions of the installed packages are stored with every run but are
  left out of the signature. ``versions`` says which runs of another
  prosemble version may be reused: ``'same'`` (the default) none,
  ``'same_minor'`` those of another patch release, ``'any'`` all.

Several processes
-----------------

One study can be run by several processes at once, on one machine or on
machines that share the folder. A process takes a run by
creating a lock file in its folder; the others count the run as ``busy``
and go on to the next. No run is trained twice, and no process waits.

A lock whose process no longer exists on this machine is taken over at
once. For a lock written on another machine this cannot be checked, so it
counts as abandoned only after ``stale_lock_after`` seconds (one day by
default): choose a value longer than your longest run.

Runs that fail
--------------

By default an error in a run ends ``run`` with that error; the run stays
unfinished and is tried again next time. With ``on_error='record'``
the error is written to the folder of the run, the study goes on, and
``run`` reports the number under ``failed``. :meth:`Study.errors` returns
the recorded errors with their tracebacks.

Warnings are kept as well. A warning printed on a cluster is easily lost;
:meth:`Study.warnings` returns every warning a finished run raised, for
example that a training diverged, together with the run it belongs to.

Reading the results
-------------------

:meth:`Study.results` returns one dict per finished run, with the scores,
the sizes of the training and the test part, the epochs trained, the time
the run took, the number of warnings and the fingerprint of the fitted
model. :meth:`Study.to_csv` writes the same as a table.

:meth:`Study.score_table` gives the mean over folds and seeds for every
dataset and model. The scores are computed from the counts of the
confusion matrix in double precision.

.. code-block:: python

   table = study.score_table('balanced_accuracy')
   table.models        # ('glvq', 'grlvq', 'gmlvq')
   table.table
   # iris            0.8711  0.9267  0.9533
   # breast-cancer   0.8430  0.8666  0.9555

``table.table`` has one row per dataset and one column per model, the
layout :func:`~prosemble.core.evaluation.friedman_test` and
:func:`~prosemble.core.evaluation.compare_to_reference` expect when a
study has enough datasets for them (see :doc:`model_selection`). A table
is only given when every run of the design is finished: a mean over some
of the folds would not be comparable between models.

Comparing two models on one dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The folds of a cross-validation share most of their training samples, so
the fold-wise differences between two models are not independent. The
ordinary paired t-test ignores this and finds differences far too often.
:meth:`Study.compare` uses the corrected resampled t-test of Nadeau and
Bengio [1]_, which enlarges the variance of the mean difference by the
factor that the overlap requires:

.. math::

   t = \frac{\bar d}{\sqrt{\left(\frac{1}{J} +
       \frac{n_{test}}{n_{train}}\right) \hat\sigma^2}}

Here :math:`\bar d` and :math:`\hat\sigma^2` are the mean and the sample
variance of the :math:`J` fold-wise differences. The scores of a fold are
first averaged over the seeds, because seeds do not add folds.

.. code-block:: python

   study.compare('breast-cancer', 'gmlvq', 'glvq', 'balanced_accuracy')
   # mean_difference=0.1125, std_error=0.0363, statistic=3.098, df=4,
   # p_value=0.036
   study.compare('iris', 'gmlvq', 'glvq', 'balanced_accuracy')
   # mean_difference=0.0822, std_error=0.0609, statistic=1.350, df=4,
   # p_value=0.248

In a simulation with two classifiers of equal quality (100 samples, ten
folds, 3000 repetitions) the paired t-test reported a difference at the
5 % level in 5.8 % of the cases with one cross-validation and in 55.6 %
with ten repeated cross-validations; the corrected test in 1.5 % and
4.2 %. Repeating a cross-validation makes the uncorrected test worse, not
better. The same test is available for scores from elsewhere as
:func:`~prosemble.core.evaluation.corrected_resampled_ttest`.

The test is for one dataset. If you compare many pairs, correct the
p-values for the number of comparisons
(:func:`~prosemble.core.evaluation.holm_correction`).

The predictions of every run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each run stores the rows of its test part with their true and predicted
labels, so any other measure can be computed later without training again:

.. code-block:: python

   from prosemble.core.evaluation import confusion_matrix

   stored = study.predictions('iris', 'gmlvq', split=0, seed=0)
   stored['test_index'][:5]            # rows of the dataset: [1, 3, 7, 9, 18]
   confusion_matrix(stored['y_true'], stored['y_pred']).recall

With ``save_models=True`` the fitted model of every run is saved too.
This needs models with a ``save`` method; a ``Pipeline``, as in the
example above, has none, and the study then stops with an error before
the first run.

What is on disk
---------------

.. code-block:: text

   studies/lvq-comparison/
       design.json                         what the study was last run with
       runs/iris/glvq/split-000_seed-0/
           start.json                   written before training
           predictions.npz                test rows, true and predicted labels
           model.npz                      with save_models=True
           result.json                 written last: scores, signature,
                                          what the signature was made of,
                                          versions, time, warnings
           error.json                     only if the run failed
           lock                           only during the training

The files are JSON and NumPy archives and can be read without prosemble.
Labels of datasets and models become folder names, so they are limited to
letters, digits, ``_``, ``.`` and ``-``.

For the meaning of the fingerprints, and for what repeats exactly on
another machine and what does not, see :doc:`reproducibility`.

References
----------

.. [1] Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
       error. Machine Learning, 52, 239-281.
