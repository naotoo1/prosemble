A model you can hand on
=======================

.. currentmodule:: prosemble.models

A trained model usually leaves the session it was trained in: a colleague
continues with it, a reviewer wants to check a number, a device with
little memory has to run it. This tutorial takes one classifier of the
handwritten digits through these steps and checks at each one that the
model is still the same.

The model
---------

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np
   from sklearn.datasets import load_digits
   from prosemble.core.utils import train_test_split_jax
   from prosemble.models import GMLVQ

   digits = load_digits()
   X = jnp.asarray(digits.data / 16.0, dtype=jnp.float32)
   y = jnp.asarray(digits.target)
   X_train, X_test, y_train, y_test = train_test_split_jax(
       X, y, test_size=0.3, random_seed=0, stratify=y)

   model = GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01, random_seed=0)
   model.fit(X_train, y_train)

   reference = np.asarray(model.predict(X_test))
   accuracy = float(np.mean(reference == np.asarray(y_test)))     # 0.931

The model classifies 502 of the 539 test images correctly. ``reference``
keeps its predictions: every later version of the model is compared with
them.

Write down how the number came about
------------------------------------

An accuracy of 0.931 can only be checked by someone who knows the data,
the settings, the seed and the versions of the software.
:func:`~prosemble.core.reproducibility.run_record` collects them:

.. code-block:: python

   from prosemble.core import model_fingerprint, run_record, save_run_record

   record = run_record(model, X_train, y_train, extra={'test_accuracy': accuracy})
   save_run_record(record, 'digits_run.json')

   sorted(record)
   # ['created', 'data', 'environment', 'extra', 'model', 'record_version']
   model_fingerprint(model)       # 'sha256:a6651…'

``model`` holds the class and every setting, ``data`` the shape and a
fingerprint of the training arrays, ``environment`` the versions and the
processor. The fingerprint of the model is a hash of its fitted arrays.
Whoever trains again with the same record on the same machine gets the
same fingerprint. On another machine the last digits can differ, and then
the question is by how much, which is the next step.

Save, load, and check
---------------------

.. code-block:: python

   from prosemble.core import compare_models

   model.save('digits.npz')
   loaded = GMLVQ.load('digits.npz')

   same = compare_models(model, loaded, X_test)
   same.identical          # True: every fitted array is bit-identical
   same.max_difference     # 0.0
   same.agreement          # 1.0: the same prediction for every test image
   loaded.saved_with_      # versions of prosemble, JAX, NumPy and optax

``compare_models`` is the check to run when a model arrives from somewhere
else. ``identical`` answers whether it is the same model to the last bit.
If it is not, ``max_difference`` and ``agreement`` say whether the
difference matters.

The file also holds the state of the optimizer, so training can go on
where it stopped:

.. code-block:: python

   loaded.fit(X_train, y_train, resume=True)
   # test accuracy 0.935

The further epochs bring two more test images to the right side
(504 of 539).

A smaller file
--------------

The file takes 53.0 kB. The parameters can be stored with fewer bits:

.. code-block:: python

   model.save('digits_int8.npz', quantize='int8')
   small = GMLVQ.load('digits_int8.npz')
   small.is_quantized             # True
   small.prototypes_.dtype        # float32: the model computes as before

.. figure:: /_static/figures/tutorial-storage-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-storage-dark.png
   :class: only-dark pr-figure

   Left: size of the file in each format. Right: the largest change of a
   parameter that the rounding causes.

.. list-table::
   :header-rows: 1
   :widths: 22 22 28 28

   * - Format
     - File size
     - Largest change of a parameter
     - Predictions changed (of 539)
   * - full
     - 53.0 kB
     - 0
     - 0
   * - ``float16``
     - 10.8 kB
     - 0.0005
     - 0
   * - ``bfloat16``
     - 9.7 kB
     - 0.0039
     - 0
   * - ``int8``
     - 8.8 kB
     - 0.0049
     - 0

The ``int8`` file is a sixth of the full one. Part of that comes from the
optimizer state, which a quantized file leaves out: such a file is for
predicting, not for training on.

Rounding changes the parameters, so the predictions can change. Here they
do not, for any of the three formats, but that is a property of this model
and these images and has to be checked for each model. The check needs no
file. A copy quantized in memory predicts exactly as the loaded file does:

.. code-block:: python

   import copy

   rounded = copy.deepcopy(model).quantize('int8')
   changed = int(np.sum(np.asarray(rounded.predict(X_test)) != reference))   # 0

If the count is not zero, look at which samples change before using the
smaller file. A small change of the parameters can only turn a prediction
whose two nearest classes were almost equally close.

Another distance than the default
---------------------------------

A model that was trained with another distance function of prosemble keeps
it in the file. The receiver does not have to know which one it was. A
distance function of your own is not in the file: send it along, and load
the model with ``Model.load(path, distance_fn=...)``.

.. code-block:: python

   from prosemble.core.distance import manhattan_distance_matrix
   from prosemble.models import GLVQ

   city = GLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01, random_seed=0,
               distance_fn=manhattan_distance_matrix).fit(X_train, y_train)
   city.save('digits_manhattan.npz')

   back = GLVQ.load('digits_manhattan.npz')
   back.distance_fn is manhattan_distance_matrix     # True

Its predictions on the test images equal those of the saved model.

What to send
------------

* the model file, written by ``save``;
* the run record, with the scores in ``extra``;
* the data, or their fingerprint from the record if the receiver has them;
* for a quantized file, the number of predictions it changes.

With these the receiver can load the model, compare it with one trained
anew, and see what any difference amounts to.

Next steps
----------

* :doc:`/user_guide/reproducibility` says what repeats exactly and what
  does not, and lists the checks before a result goes into a paper.
* :doc:`/user_guide/deployment` has the storage formats with their error
  bounds, and the export to ONNX.
* ``examples/reproducibility_iris.py`` and
  ``examples/save_load_quantize_iris.py`` in the repository are scripts
  for these steps.
