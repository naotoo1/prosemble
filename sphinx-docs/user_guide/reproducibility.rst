Reproducibility
===============

.. currentmodule:: prosemble.core

A result is reproducible if someone else, or you a year later, can obtain it
again and can tell why a repeat differs when it does. This page describes
what prosemble guarantees, what it cannot guarantee, and what to keep with
a result. :doc:`/tutorials/reproducible_model` applies it to one model.

What repeats exactly
--------------------

Every model takes a ``random_seed`` (default 42), and so does every function
that divides data. The exceptions: SOM, NPC and BGPC take
``random_state`` (default None) instead, KNN has no randomness, and
OCAlignmentDensity defaults to 0; a :class:`~prosemble.core.study.Study`
seeds its folds with ``split_seed`` (default 0). There is no hidden global
state: the same seed, the same data and the same versions on the same
machine give the same parameters to the last bit, with mini-batches as
well.

.. code-block:: python

   from prosemble.core import model_fingerprint
   from prosemble.core.pipeline import StandardScaler
   from prosemble.core.utils import train_test_split_jax
   from prosemble.datasets import load_breast_cancer_jax
   from prosemble.models import GMLVQ

   data = load_breast_cancer_jax()
   X_train, X_test, y_train, y_test = train_test_split_jax(
       data.input_data, data.labels, test_size=0.2, random_seed=0, stratify=True)
   scaler = StandardScaler().fit(X_train)
   X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

   model = GMLVQ(max_iter=100, lr=0.01, random_seed=0).fit(X_train, y_train)
   again = GMLVQ(max_iter=100, lr=0.01, random_seed=0).fit(X_train, y_train)

   model_fingerprint(model)                               # 'sha256:afeec7c6...' where this page was built
   model_fingerprint(model) == model_fingerprint(again)   # True

:func:`~reproducibility.model_fingerprint` is the SHA-256 of all fitted
arrays, with their names, shapes and data types. Two models have the same
fingerprint exactly if they are bit-identical. This was checked on CPUs,
also across separate processes. On a GPU, check it for your setup by
comparing the fingerprints of two runs.

``stratify=True`` keeps the class proportions in the test set: 42 and 71
samples of the two classes here, out of 212 and 357. Without it the
proportions of a small test set are left to chance.

What does not repeat exactly
----------------------------

**Another machine.** Processors differ in the last digits of floating-point
results, and so do versions of JAX. The fingerprints then differ, although
the models usually agree to several digits and in all their predictions.
Do not expect the last digit of a published number to be reproduced
elsewhere.

The differences are not always negligible. A method that takes decisions
during training can turn on the last digit: in the benchmark of
:class:`~prosemble.models.IRMA`, which decides how many rounds to keep and
which direction leads, the accuracy on single datasets changed by up to
0.03 between machines with identical code, where that of GLVQ and GMLVQ
changed by at most 0.001. If a conclusion depends on a difference of that
size, it is not established.

**Another seed.** A model that starts from random prototypes depends on the
seed. Report the mean and the spread over several seeds, not the best one.
In the example above, five seeds with ``prototypes_initializer=
'stratified_random'`` give test accuracies from 0.973 to 0.982.

Comparing two runs
------------------

For a run from another machine, a fingerprint only says "not identical".
:func:`~reproducibility.compare_models` says how far two fitted models are
apart:

.. code-block:: python

   from prosemble.core import compare_models

   model.save("run1")                       # on one machine
   there = GMLVQ.load("run1.npz")           # on the other

   result = compare_models(model, there, X_test)
   result.identical         # are all fitted arrays bit-identical?
   result.max_difference    # largest difference between two parameters
   result.differences       # the same for each array
   result.agreement         # share of X_test that both predict alike

A largest difference near the precision of ``float32`` (about ``1e-6``
relative to the size of the values) with an agreement of 1.0 is the same
model. Two trainings with different seeds can agree in every prediction and
still differ in their parameters by more than 1: the prototypes then lie
elsewhere, which matters for interpretation. A loaded model also carries
the versions it was saved with, in ``saved_with_``.

The record of a run
-------------------

:func:`~reproducibility.run_record` collects what is needed to repeat a run
or to explain a difference, and :func:`~reproducibility.save_run_record`
writes it as JSON:

.. code-block:: python

   from prosemble.core import run_record, save_run_record

   accuracy = float((model.predict(X_test) == y_test).mean())      # 0.982
   record = run_record(model, X_train, y_train, extra={"test_accuracy": accuracy})
   save_run_record(record, "run1.json")

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Entry
     - Content
   * - ``environment``
     - Python, platform, processor, versions of prosemble, JAX, NumPy and
       the other packages, JAX backend and precision
   * - ``model``
     - class, every setting of the constructor (the seed among them), the
       fingerprint of the fitted arrays together and of each one
   * - ``data``
     - shape, data type and fingerprint of ``X`` and ``y``, and the number
       of samples of each class
   * - ``splits``
     - with ``splits=...``: the number of train/test splits and their
       fingerprint
   * - ``files``
     - with ``files=...``: the SHA-256 of each data file
   * - ``extra``
     - whatever you add: scores, a description

The record holds no user name and no computer name, unless a path given
in ``files=`` contains one: the paths are stored as given, so pass paths
relative to the project. The fingerprint of the
data is that of the arrays as they are passed: the same numbers in another
data type or another order count as other data.

Pinning the data
----------------

A result belongs to one version of a data file.
:func:`~reproducibility.file_fingerprint` returns the SHA-256 of a file,
the value that ``sha256sum`` prints, and refuses a file that has changed:

.. code-block:: python

   from prosemble.core import file_fingerprint

   file_fingerprint("measurements.csv")      # 'sha256:...', 64 digits: state it with the result

   # later, or in the script that others run: raises if the file is another one
   file_fingerprint("measurements.csv", expected=stated_fingerprint)

Warnings
--------

Prosemble reports what it could not do as asked, or what makes a result
doubtful, as Python warnings: a training that diverged, a class too small
for a split, a round of IRMA that is not above chance. For results you
publish, turn them into errors, so that none is overlooked:

.. code-block:: python

   import warnings
   warnings.simplefilter("error")

Before a result goes into a paper
---------------------------------

1. Set ``random_seed`` explicitly in every model and every split, and
   repeat over several seeds where the start is random.
2. Split with ``stratify=True``, or by cross-validation
   (:doc:`model_selection`). Choose models and settings without the test
   data, and evaluate the test data once.
3. Fit the preprocessing on the training data only, as a
   :class:`~pipeline.Pipeline` does.
4. Pin the data files with :func:`~reproducibility.file_fingerprint`.
5. Run with warnings as errors.
6. Save the model and its run record with the results, and state the
   versions and the processor in the publication.
7. Give numbers to the digits that survive another seed and another
   machine.
