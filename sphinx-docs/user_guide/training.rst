Training
========

Every model is trained by ``fit``. This page covers the options that
control how: the training loop, mini-batches, sample and class weights,
validation and early stopping, optimizers and learning-rate schedules,
regularization, curriculum learning and custom gradients. Unless noted,
the options apply to the supervised models trained by gradient descent.
Of them, the fuzzy clustering and the topology models accept only
``callbacks``, ``patience`` and ``restore_best`` (see
:ref:`training-other-models`).

.. note::

   ``LVQ1``, ``LVQ21`` and ``MedianLVQ`` are trained by their own update
   rules. Of the options of this page only ``max_iter``, ``lr`` (not for
   ``MedianLVQ``) and ``convergence_epochs`` act on them; their ``fit``
   raises a ``ValueError`` for ``batch_size``, ``optimizer``,
   ``class_weight``, ``ema_decay``, ``lookahead``, ``lr_scheduler``,
   ``restore_best``, ``patience``, ``callbacks`` and the other settings
   they do not read, and ``use_scan`` makes no difference. They have no
   ``partial_fit``, and their ``fit`` takes no ``sample_weight`` or
   ``validation_data``.

.. tip::

   By default the whole training loop is compiled into one XLA program
   with ``jax.lax.scan``, which runs all ``max_iter`` iterations. Options
   that need Python control flow (validation data, patience, class or
   sample weights, callbacks, ``restore_best``, EMA, lookahead) switch to
   a Python loop automatically. A :ref:`progress bar <training-progress-bar>`
   is the one callback that does not.

.. _training-input:

Data a model refuses
--------------------

A model stops with a ``ValueError`` when it is given data it cannot use.
It does not repair the data and does not go on with part of it, because
the result would look like any other result.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What is refused
     - Where
   * - NaN or infinite values in ``X``
     - ``fit``, ``predict``, ``predict_proba``, ``transform`` and every
       other method that takes ``X``; also the ``X`` of
       ``validation_data``. All models.
   * - Labels with a fractional part (``0.5``), labels that are NaN or not
       numbers, labels that are not one per sample
     - ``fit`` and every method that takes ``y``. Whole numbers stored as
       floats (``1.0``) are accepted.
   * - Labels of one class only
     - ``fit`` of the classifiers. The one-class models are trained on one
       label value and accept it.
   * - Weights that are negative, NaN or infinite, that sum to zero, or
       that are not one per sample
     - ``sample_weight`` of ``fit``

The message for ``X`` says how many values are affected and where the
first one is:

.. code-block:: python

   import numpy as np
   from prosemble.models import GLVQ

   X = np.array([[0.1, 0.2], [np.nan, 0.4], [0.5, 0.6], [0.7, 0.8]])
   y = np.array([0, 0, 1, 1])
   GLVQ().fit(X, y)
   # ValueError: X contains NaN or Inf values: 1 in total, the first at
   # row 1, column 0. Remove or replace them before giving the data to
   # the model.

Missing values have to be handled before training, by dropping the rows
or columns or by filling them in with values computed from the training
data only. Labels that are strings or arbitrary numbers can be mapped to
integers with ``numpy.unique(y, return_inverse=True)``.

A function compiled with ``jax.jit`` or mapped with ``jax.vmap`` is not
checked: inside a compiled function the values are not known when the
check would run. Check the array before calling it, for example with
:func:`~prosemble.core.input_checks.check_finite`.

Training Loop Modes
-------------------

``lax.scan`` vs Python Loop
~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, supervised models use ``jax.lax.scan`` which compiles the
entire training loop into a single XLA program. This eliminates Python
loop overhead and is the fastest option. The supervised Riemannian models
are the exception: their default is ``use_scan=False``.

Set ``use_scan=False`` to switch to a Python loop. The Python loop is
also used automatically with callbacks (other than a progress bar), sample weights, ``class_weight``
(which ``fit`` turns into sample weights), validation data, ``patience``,
``restore_best``, ``ema_decay`` or ``lookahead``, which the compiled loop
does not implement.

.. code-block:: python

   from prosemble.models import GLVQ

   # Default: lax.scan (fastest, no callbacks)
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       use_scan=True,       # default
   )
   model.fit(X_train, y_train)

   # Python loop: needed for callbacks, patience, validation
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       use_scan=False,
   )
   model.fit(X_train, y_train)

The Python loop evaluates the loss and its gradient step by step and is
slower than the compiled loop for long trainings; for a few epochs it can
be faster, as it does not wait for the compilation. Both give the same
result up to rounding.

The compiled loop depends on the settings of the model and on the shape of
the training data. Models of the same class with equal settings share it, so
cross-validation, a parameter search and repeated fits compile once for each
setting and each size of the training set. A loop that depends on something
that cannot be compared, such as a function of your own given as
``distance_fn``, is compiled for its model alone. The 64 compiled functions
used last are kept; ``jax.clear_caches()`` releases their memory.

To follow a training in the debugger, switch the compilation of JAX off
for that call. This is much slower and meant only for finding errors:

.. code-block:: python

   import jax

   with jax.disable_jit():
       model.fit(X_train, y_train)

Models that always use Python loops regardless of ``use_scan``:

- Growing Neural Gas (dynamic topology)
- Riemannian Neural Gas (manifold operations)
- LVQ1, LVQ21 and Median LVQ (their own update rules)
- IPCM, IPCM2, KIPCM and KIPCM2 (two phases run one after the other)

The other fuzzy clustering models use ``lax.scan`` by default and fall
back to a Python loop when callbacks other than a progress bar, patience,
or ``restore_best`` are enabled.

Mini-Batch Training
~~~~~~~~~~~~~~~~~~~

For large datasets, supervised models support mini-batch training. With
``batch_size`` an iteration is an epoch: the training data are shuffled
and passed through once in batches of that size, with one update per
batch. ``max_iter`` counts epochs, so the model below passes over the data
200 times:

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       batch_size=64,
   )
   model.fit(X_large, y_large)

Every row is used once per epoch. When the number of rows is not a
multiple of ``batch_size``, the last batch of the epoch is smaller, and a
``batch_size`` at or above the number of rows is full-batch training.

Online / Incremental Learning
-----------------------------

Train on streaming data or update an existing model with new batches
using ``partial_fit()``. The model must be fitted first via ``fit()``,
then each ``partial_fit()`` call performs a single gradient update while
preserving optimizer state across calls.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)

   # Initial training
   model.fit(X_train, y_train)

   # Incremental updates with new data batches
   for X_batch, y_batch in data_stream:
       model.partial_fit(X_batch, y_batch)

   # Prototypes and optimizer state are preserved across calls
   preds = model.predict(X_test)

The supervised models trained by gradient descent have ``partial_fit()``;
``LVQ1``, ``LVQ21`` and ``MedianLVQ`` do not. Each call makes one update
on the rows it is given and adds one to ``n_iter_``. It uses no sample or
class weights, EMA or lookahead, and afterwards ``loss_history_`` holds
only the loss of that call.

Sample Weighting and Class Balancing
------------------------------------

Per-Sample Weights
~~~~~~~~~~~~~~~~~~

Pass ``sample_weight`` to ``fit()`` to assign different importance to
individual training samples. Samples with higher weights have more
influence on the loss:

.. code-block:: python

   import jax.numpy as jnp
   from prosemble.models import GLVQ

   model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01)

   # Per-sample weights, here three times the weight for the first 10 samples
   weights = jnp.ones(len(y_train)).at[:10].set(3.0)
   model.fit(X_train, y_train, sample_weight=weights)

Class Balancing
~~~~~~~~~~~~~~~

For imbalanced datasets, use ``class_weight`` to automatically compute
per-sample weights inversely proportional to class frequency. When
``fit`` is also given ``sample_weight``, the sample weights are used and
``class_weight`` is ignored:

.. code-block:: python

   from prosemble.models import GLVQ

   # Automatic balanced weighting
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       class_weight='balanced',
   )
   model.fit(X_train, y_train)

   # Or specify weights per class manually
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       class_weight={0: 1.0, 1: 5.0, 2: 1.0},
   )
   model.fit(X_train, y_train)

With ``class_weight='balanced'``, the weight for class *c* is computed as:

.. math::

   w_c = \frac{N}{K \cdot N_c}

where *N* is the total number of samples, *K* is the number of classes,
and *N_c* is the number of samples in class *c*.

How the Weights Act
~~~~~~~~~~~~~~~~~~~

Sample and class weights are applied by resampling. In every epoch the
rows that enter the update are drawn with replacement, each with a
probability proportional to its weight: a row with three times the weight
is drawn three times as often, and a row with weight zero is never used.
With ``batch_size`` the rows of the epoch are drawn in this way over the
whole data set and then split into batches, so the weights act across
batches and also at a batch size of 1. The draw is random, so two
trainings with different ``random_seed`` use different rows.

Validation and Early Stopping
-----------------------------

Validation Monitoring
~~~~~~~~~~~~~~~~~~~~~

Pass validation data to ``fit()`` to monitor performance on held-out
samples during training. Combined with ``restore_best=True``, the model
automatically restores the parameters that achieved the lowest
validation loss:

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       restore_best=True,
       use_scan=False,      # optional: validation data select the Python loop anyway
   )
   model.fit(
       X_train, y_train,
       validation_data=(X_val, y_val),
   )

   # model.prototypes_ now holds the best params from training
   print(f"Best validation loss: {model.best_loss_}")

The losses of every epoch are in ``model.loss_history_`` and
``model.val_loss_history_``.
:func:`~prosemble.core.vis.plot_training_curves` draws both and marks the
epoch with the lowest validation loss. A validation loss that rises while
the training loss still falls is the sign of overfitting:

.. code-block:: python

   from prosemble.core.vis import plot_training_curves

   fig = plot_training_curves(model)

When training ends
~~~~~~~~~~~~~~~~~~

A supervised model trains for at most ``max_iter`` epochs. Two settings
can end the training before that.

**Convergence.** Training counts as converged when the training loss has
changed by less than ``epsilon`` in each of the last
``convergence_epochs`` epochs. The default is 5.

One epoch is not enough to tell. With Adam the loss falls in steps of
uneven size, and a single step below ``epsilon`` occurs by chance while
the loss is still falling. In 36 trainings of GLVQ, GRLVQ and GMLVQ on
four datasets, a rule of one epoch ended 29 before epoch 1000, and at the
stop the test accuracy differed from that of the full training by up to
0.019. The rule of five epochs ended 20, each with the test accuracy of
the full training.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Training ends
   * - ``convergence_epochs=5`` (default)
     - after five epochs in a row with a loss change below ``epsilon``
   * - ``convergence_epochs=1``
     - at the first such epoch, the rule of versions up to 2.5.0
   * - ``convergence_epochs=None``
     - never for convergence: all ``max_iter`` epochs are run

With mini-batches the loss of an epoch is noisy and seldom stays within
``epsilon`` for five epochs. Such a training usually runs all its epochs.

``n_iter_`` is the epoch at which training stopped. In the Python loop
``loss_history_`` ends there. The compiled loop (``lax.scan``) always has
``max_iter`` steps: after convergence the remaining steps leave the
parameters unchanged, and ``loss_history_`` has ``max_iter`` entries, of
which those after ``n_iter_`` repeat the last loss. Use
``model.loss_history_[:model.n_iter_]`` for the epochs that were trained.

**Patience.** ``patience`` ends the training when the loss has stopped
improving, whether it stands still or rises: the monitored loss has then
not fallen more than ``epsilon`` below its best earlier value for
``patience`` epochs in a row. The monitored loss is the validation loss
if ``validation_data`` is given and the training loss otherwise.
``patience`` is off by default. Use it with validation data, and with
``restore_best=True`` to get the parameters of the best epoch and not
those of the last:

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=500,
       lr=0.01,
       patience=20,
       restore_best=True,
       use_scan=False,
   )
   model.fit(
       X_train, y_train,
       validation_data=(X_val, y_val),
   )

   print(f"Stopped at iteration {model.n_iter_}")

``restore_best`` gives back everything the model had learned at that
epoch: the prototypes and, where the model has them, the metric, the
relevances, the widths, the thresholds or the backbone. The best epoch is
the one with the lowest validation loss, or with the lowest training loss
when no validation data are given. With ``restore_best`` the model holds
these parameters, so the averages of ``ema_decay`` and ``lookahead`` are
not used.

The fuzzy clustering models other than KIPCM and KIPCM2 also stop on
``patience``:

.. code-block:: python

   from prosemble.models import FCM

   model = FCM(
       n_clusters=3,
       max_iter=500,
       patience=10,
       restore_best=True,
   )
   model.fit(X)

   print(f"Stopped at iteration {model.n_iter_}")

.. _training-other-models:

Clustering and topology models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Of the options on this page, the fuzzy clustering models and the
neural-gas, growing-neural-gas and SOM models (with their kernel forms
and RiemannianNeuralGas) accept only ``callbacks``, ``patience`` and
``restore_best``. For the topology models the loss of an epoch is that
of the prototypes the epoch started from, so ``restore_best`` returns
those. In the neural-gas models the range shrinks during training, so
``restore_best`` compares energies of different ranges. KIPCM and KIPCM2
train in two phases and apply ``patience`` and ``restore_best`` to each
phase.

.. _training-divergence:

Divergence
~~~~~~~~~~

If the loss or a parameter update of a supervised model becomes
non-finite (NaN or infinite), ``fit`` stops, issues a
``RuntimeWarning`` and keeps the parameters with the lowest training loss
seen so far. It does not keep the last finite ones, because the loss
usually rises in the iterations before a numerical blow-up. This
applies to every training loop: ``lax.scan`` and Python, full batch and
mini-batch, with or without callbacks. With mini-batches the check is
made once per epoch. ``n_iter_`` ends where training stopped; in the
compiled loop ``loss_history_`` keeps ``max_iter`` entries, as described
above.

The usual cause is a learning rate that is too large for the data. To
turn the warning into an error, for example in a hyperparameter search:

.. code-block:: python

   import warnings

   with warnings.catch_warnings():
       warnings.simplefilter('error', RuntimeWarning)
       model.fit(X_train, y_train)

Optimizer Configuration
-----------------------

Pass the name of an optax optimizer or a pre-built
``optax.GradientTransformation`` to the ``optimizer`` parameter:

.. code-block:: python

   from prosemble.models import GLVQ

   # Optimizer by name
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       optimizer='adamw',
   )
   model.fit(X_train, y_train)

Available optimizer strings: ``adam``, ``adamw``, ``adamax``, ``adamaxw``,
``adan``, ``adabelief``, ``amsgrad``, ``radam``, ``lamb``, ``lion``,
``novograd``, ``sgd``, ``sign_sgd``, ``signum``, ``noisy_sgd``, ``lars``,
``rmsprop``, ``adagrad``, ``adadelta``, ``adafactor``, ``sm3``, ``yogi``,
``rprop``, ``fromage``, ``lbfgs``. ``lbfgs`` (limited-memory BFGS)
searches along each step for a learning rate that lowers the loss, so
every update evaluates the loss more than once; with ``batch_size`` it
does so on the current batch.

You can also pass a custom optax optimizer directly. It carries its own
learning rate, so ``lr`` has no effect on it:

.. code-block:: python

   import optax

   custom_opt = optax.chain(
       optax.clip_by_global_norm(1.0),
       optax.adam(learning_rate=0.001),
   )

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       optimizer=custom_opt,   # lr is not used
   )
   model.fit(X_train, y_train)

Learning Rate Scheduling
~~~~~~~~~~~~~~~~~~~~~~~~

Decay or warm up the learning rate during training using the
``lr_scheduler`` parameter. Nine built-in schedules are available. They
need the optimizer by name: ``lr_scheduler`` raises a ``ValueError`` with
a pre-built optax optimizer (build that one with the schedule instead)
and with ``'sm3'`` and ``'rprop'``, which take only a constant rate.

A schedule counts optimizer updates, not epochs. Its default length is
the number of updates of the whole training: ``max_iter`` in full-batch
training, and ``max_iter * ceil(n / batch_size)`` with ``batch_size``,
divided by ``gradient_accumulation_steps`` when that is set. A decaying
schedule therefore reaches its end value with the last epoch. A length
given in ``decay_steps`` or ``transition_steps`` is used as it is.

.. code-block:: python

   from prosemble.models import GLVQ

   # Cosine decay: lr decays from 0.01 to 0 over max_iter updates
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       lr_scheduler='cosine_decay',
   )
   model.fit(X_train, y_train)

   # Exponential decay with custom decay rate
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       lr_scheduler='exponential_decay',
       lr_scheduler_kwargs={'decay_rate': 0.95, 'transition_steps': 1},
   )
   model.fit(X_train, y_train)

   # Warmup then cosine decay
   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       lr_scheduler='warmup_cosine_decay',
       lr_scheduler_kwargs={
           'warmup_steps': 20,
           'peak_value': 0.01,
           'end_value': 0.0,
       },
   )
   model.fit(X_train, y_train)

Available schedules:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Schedule
     - Description and keywords of ``lr_scheduler_kwargs`` (defaults)
   * - ``exponential_decay``
     - ``lr * decay_rate^(step / transition_steps)``; ``decay_rate``
       (0.99), ``transition_steps`` (1)
   * - ``cosine_decay``
     - Cosine annealing from ``lr`` to 0; ``decay_steps`` (the number of
       updates)
   * - ``warmup_cosine_decay``
     - Linear warmup from ``init_value`` (0) to ``peak_value`` (``lr``),
       then cosine decay to ``end_value`` (0); ``warmup_steps`` (10),
       ``decay_steps`` (the number of updates, counted from the start and larger
       than ``warmup_steps``, else a ``ValueError``)
   * - ``warmup_exponential_decay``
     - Linear warmup as above, then exponential decay; ``warmup_steps``
       (10), ``transition_steps`` (1), ``decay_rate`` (0.99)
   * - ``warmup_constant``
     - Linear warmup from ``init_value`` (0) to ``peak_value`` (``lr``),
       then constant; ``warmup_steps`` (10)
   * - ``polynomial``
     - Polynomial decay from ``lr`` to ``end_value`` (0); ``power`` (1.0,
       which makes it linear), ``transition_steps`` (the number of updates)
   * - ``linear``
     - Linear decay from ``lr`` to ``end_value`` (0);
       ``transition_steps`` (the number of updates)
   * - ``piecewise_constant``
     - ``lr`` multiplied by the scale of each boundary passed;
       ``boundaries_and_scales`` (none, which keeps ``lr`` constant)
   * - ``sgdr``
     - Cosine annealing with warm restarts; ``cosine_kwargs`` (a list with
       one cycle per entry). The default is a single cycle over
       ``max_iter`` updates, without a restart.

Lookahead Optimizer
~~~~~~~~~~~~~~~~~~~

Lookahead (Zhang, Lucas, Hinton and Ba, 2019) keeps two sets of weights.
The fast weights :math:`\theta` are the ones the optimizer updates. After
``sync_period`` updates the slow weights :math:`\phi` move a part
``slow_step_size`` (:math:`\alpha`) of the way to the fast ones,

.. math::

   \phi \leftarrow \phi + \alpha\,(\theta - \phi),

and the fast weights start again from :math:`\phi`. The fitted model
holds the slow weights.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       lookahead={
           'sync_period': 6,         # outer step every 6 updates
           'slow_step_size': 0.5,    # alpha
       },
       use_scan=False,               # optional: lookahead selects the Python loop anyway
   )
   model.fit(X_train, y_train)

What to know:

* An update is one step of the optimizer: one epoch in full-batch
  training, one mini-batch when ``batch_size`` is set.
* When training ends between two outer steps, one more outer step takes
  in the updates made since the last one. The paper only describes whole
  rounds; this closing step is our choice, so that no update is thrown
  away and a training shorter than ``sync_period`` does not give back the
  initial model.
* Quantities that follow a schedule and are not trained, such as the
  neighbourhood range of the neural gas models, are not interpolated: the
  slow weights take them from the fast ones. After each outer step the
  constraints of the model (orthonormal subspace bases, points on a
  manifold, bounds) are restored.
* Lookahead damps the noise of mini-batch updates. In full-batch training
  there is no such noise and the slow weights only lag behind: in our runs
  (GLVQ, GMLVQ, SRNG and GTLVQ on wine, breast cancer and digits) the
  test accuracy after 100 full-batch epochs was 0.906 with lookahead and
  0.923 without, while with batches of 16 rows it was 0.940 against
  0.933, and higher or equal in 11 of the 12 combinations.

Gradient Accumulation
~~~~~~~~~~~~~~~~~~~~~

Accumulate gradients over multiple steps before applying an update,
effectively increasing the batch size without increasing memory usage.
With ``batch_size`` it averages the gradients of
``gradient_accumulation_steps`` batches into one update. Without
``batch_size`` every step sees all the data, so accumulating would only
make one update every few epochs; ``fit`` raises a ``ValueError`` then.

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       batch_size=16,
       gradient_accumulation_steps=4,  # effective batch size = 16 * 4 = 64
   )
   model.fit(X_train, y_train)

Parameter Freezing
~~~~~~~~~~~~~~~~~~

Freeze specific parameters during training. Frozen parameters receive
zero gradients and remain at their initial values:

.. code-block:: python

   from prosemble.models import GMLVQ

   model = GMLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       freeze_params=['omega'],       # freeze the metric matrix
   )
   model.fit(X_train, y_train)

   # Only prototypes were updated; omega stayed at its initial value

Common use cases:

- Freeze ``'omega'`` in GMLVQ to train prototypes with a fixed metric
- Freeze ``'prototypes'`` to learn only the metric adaptation matrix

A name the model does not train raises a ``ValueError`` that lists the
names it does train.

For two-phase training (first the prototypes with a fixed metric, then
the metric with fixed prototypes) change ``freeze_params`` and continue:

.. code-block:: python

   model = GMLVQ(n_prototypes_per_class=1, max_iter=100,
                 freeze_params=['omega'])
   model.fit(X_train, y_train)

   model.set_params(freeze_params=['prototypes'])
   model.fit(X_train, y_train, resume=True)

The optimizer state of the first phase does not fit the second, so the
second phase starts the optimizer afresh. To start it as a new model
instead:

.. code-block:: python

   first = GMLVQ(n_prototypes_per_class=1, max_iter=100,
                 freeze_params=['omega'])
   first.fit(X_train, y_train)

   second = GMLVQ(n_prototypes_per_class=1, max_iter=100,
                  freeze_params=['prototypes'])
   second.fit(X_train, y_train,
              initial_prototypes=first.prototypes_,
              initial_labels=first.prototype_labels_)

Exponential Moving Average
~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``ema_decay`` the fitted model does not hold the last parameters of
the training but a weighted mean of the parameters after every update, in
which recent updates count more:

.. code-block:: python

   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       lr=0.01,
       ema_decay=0.999,
       use_scan=False,
   )
   model.fit(X_train, y_train)

After every update of the optimizer the running average is

.. math::

   \bar\theta_t = \beta\,\bar\theta_{t-1} + (1 - \beta)\,\theta_t,
   \qquad \bar\theta_0 = 0,

where :math:`\beta` is ``ema_decay``, and the model receives

.. math::

   \hat\theta_t = \frac{\bar\theta_t}{1 - \beta^t}
   = \frac{\sum_{i=1}^{t} \beta^{\,t-i}\,\theta_i}{\sum_{i=1}^{t} \beta^{\,t-i}}

(Kingma and Ba, 2015, section 7.2). The division removes the pull towards
zero that the start value causes, so the result is a mean of parameters
that training has produced; the initial parameters have no weight in it.

What to know:

* An update is one step of the optimizer: one epoch in full-batch
  training, one mini-batch when ``batch_size`` is set.
* The mean reaches back about :math:`1/(1-\beta)` updates: 10 for 0.9,
  1000 for 0.999. When the training has fewer updates than that, the
  result is close to the plain mean over the whole training.
* Quantities that follow a schedule and are not trained (the
  neighbourhood range of the neural gas models) keep their last value,
  and the constraints of the model (orthonormal subspace bases, points on
  a manifold, bounds) are restored on the mean. Both are our choices; the
  paper states the average for unconstrained parameters.
* Averaging removes noise between mini-batch updates. In full-batch
  training the parameters move steadily and a mean over them lags behind
  the last ones: in our runs (GLVQ, GMLVQ, SRNG and GTLVQ on wine, breast
  cancer and digits) 100 full-batch epochs gave a test accuracy of 0.923
  without averaging and 0.923, 0.907 and 0.901 with a decay of 0.9, 0.99
  and 0.999. With batches of 16 rows and 15 epochs the plain training gave
  0.933 and the three decays 0.936, 0.940 and 0.940, with a spread between
  seeds of 0.006 without and 0.004 to 0.007 with averaging.

Custom LVQ Optimizers
---------------------

Prosemble provides three custom optax-compatible optimizers designed
specifically for the geometry and parameter structure of LVQ models.
These can be composed with standard optax transformations via
``optax.chain()``.

Per-Group Gradient Clipping
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Different parameter types (prototypes, omega matrices, relevances) have
different natural scales. A single global clip either under-constrains
large parameters or over-constrains small ones. Per-group clipping clips
each parameter group independently:

.. code-block:: python

   import optax
   from prosemble.core.optimizers import per_group_clip

   optimizer = optax.chain(
       per_group_clip({'prototypes': 1.0, 'omega': 0.5, 'sigmas': 0.1}),
       optax.adam(0.01),
   )

   from prosemble.models import GMLVQ
   model = GMLVQ(
       n_prototypes_per_class=2,
       max_iter=100,
       lr=0.01,
       optimizer=optimizer,
   )
   model.fit(X_train, y_train)

Hypergradient Descent
~~~~~~~~~~~~~~~~~~~~~

One learning rate per parameter group, adapted from the correlation of
consecutive gradients (Baydin et al. 2017). A group is one entry of the
parameter dictionary of the model, for example the prototypes or
``omega``, and has a single learning rate. If consecutive gradients point
in the same direction, the learning rate increases; if they oscillate, it
decreases:

.. math::

   \eta_k^{t+1} = \text{clip}\left(
       \eta_k^t + \beta \cdot \langle g_k^t, g_k^{t-1} \rangle
   \right)

where :math:`k` is the group, :math:`g_k^t` its gradient at step
:math:`t`, :math:`\beta` is ``hyper_lr`` and the clip keeps the rate
between ``min_lr`` and ``max_lr``. The update is
:math:`-\eta_k^{t+1} g_k^t`. The optimizer brings its own learning rate,
so ``lr`` of the model is not used:

.. code-block:: python

   from prosemble.core.optimizers import hypergradient_descent
   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       optimizer=hypergradient_descent(
           init_lr=0.01,
           hyper_lr=1e-4,
           min_lr=1e-6,
           max_lr=0.1,
       ),
   )
   model.fit(X_train, y_train)

Riemannian Nesterov Momentum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Nesterov momentum with a constant coefficient :math:`\mu`
(``momentum``), in the form of Sutskever et al. (2013):
:math:`v_{t+1} = \mu v_t + g_t` and the update
:math:`-\eta\,(\mu v_{t+1} + g_t)`. The momentum is computed in the
coordinates in which the parameters are stored, as in Euclidean space;
for the Riemannian models the model then maps the result back onto the
manifold after each update (``_post_update()``). The faster rate known
for Nesterov's method is proved for convex objectives, which the LVQ
costs are not, so no rate is promised here. ``lr`` of the model is not
used:

.. code-block:: python

   from prosemble.core.optimizers import riemannian_nesterov
   from prosemble.models import GLVQ

   model = GLVQ(
       n_prototypes_per_class=2,
       max_iter=200,
       optimizer=riemannian_nesterov(
           learning_rate=0.01,
           momentum=0.9,
       ),
   )
   model.fit(X_train, y_train)

Prototype Regularization
------------------------

The functions of this section and of :ref:`training-curriculum` are
building blocks: no model calls them, and none of them is an option of
``fit``. To use one, subclass a model and add it to ``_compute_loss``.
For the diversity penalty:

.. code-block:: python

   from prosemble.core.regularization import prototype_diversity_loss
   from prosemble.models import GLVQ

   class DiverseGLVQ(GLVQ):
       def _compute_loss(self, params, X, y, proto_labels):
           loss = super()._compute_loss(params, X, y, proto_labels)
           penalty = prototype_diversity_loss(
               params['prototypes'], proto_labels, sigma_div=1.0)
           return loss + 0.01 * penalty

   model = DiverseGLVQ(n_prototypes_per_class=3, max_iter=100)
   model.fit(X_train, y_train)

Prototype Diversity (DPP)
~~~~~~~~~~~~~~~~~~~~~~~~~

Prevent same-class prototypes from collapsing onto each other using a
determinantal point process (DPP) inspired penalty. The log-determinant
of the distance kernel matrix encourages spread:

.. code-block:: python

   from prosemble.core.regularization import prototype_diversity_loss

   # Add as a regularization term to the loss
   div_loss = prototype_diversity_loss(
       prototypes, proto_labels,
       sigma_div=1.0,
   )
   total_loss = classification_loss + 0.01 * div_loss

Sparse Relevance Regularization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Proximal operators set small relevance weights to exactly zero after a
gradient step. They act on the array they are given, so they belong to
relevance weights that enter the distance directly. GRLVQ stores logits
and passes them through a softmax; a logit of zero is not a relevance of
zero, and the operators are not meant for those logits.

.. code-block:: python

   from prosemble.core.regularization import (
       sparse_relevance_proximal,
       elastic_net_proximal,
   )

   # L1 soft-thresholding (promotes exact zeros)
   sparse_rel = sparse_relevance_proximal(
       relevances, l1_weight=0.01, lr=0.01,
   )

   # Elastic net (L1 + L2 combination)
   sparse_rel = elastic_net_proximal(
       relevances, l1_weight=0.01, l2_weight=0.001, lr=0.01,
   )

.. _training-curriculum:

Curriculum Learning
-------------------

Self-paced curriculum learning adaptively weights training samples by
difficulty. Early in training, the model focuses on easy samples; as
training progresses, harder samples are gradually introduced.

The difficulty measure is the per-sample GLVQ loss (mu-ratio). Samples
with loss below the current threshold are weighted; those above are
down-weighted or excluded.

.. code-block:: python

   from prosemble.core.curriculum import (
       curriculum_weights, curriculum_threshold, apply_curriculum_to_loss,
   )

   # Compute per-sample difficulty weights
   threshold = curriculum_threshold(
       iteration=50,
       max_iter=200,
       init_threshold=0.3,   # initially only easy samples
       final_threshold=1.0,  # eventually all samples
       schedule='linear',
   )
   weights = curriculum_weights(per_sample_loss, threshold, mode='soft')

   # Or use the combined pipeline: the threshold is the quantile of the
   # current losses that admits the wanted fraction of the samples
   weighted_loss = apply_curriculum_to_loss(
       per_sample_losses,
       iteration=50,
       max_iter=200,
       init_percentile=0.3,  # start with the easiest 30 %
       schedule='linear',
       mode='soft',
   )

Three weighting modes are available:

- ``'hard'``: binary — include (weight=1) or exclude (weight=0)
- ``'soft'``: weight 1 up to the threshold, exponential decay above it
- ``'linear'``: weight 1 up to the threshold, then a linear fall to 0

The fall above the threshold extends over ``|threshold|`` unless ``width``
is given. A loss that can be negative, such as the GLVQ mu between -1 and
1, has a threshold that passes through zero; give ``width`` there, for
instance the spread of the current losses.

Three scheduling strategies:

- ``'linear'``: threshold increases linearly with iteration
- ``'exponential'``: slow start, fast growth
- ``'cosine'``: smooth cosine schedule from init to final threshold

``_compute_loss`` receives no iteration counter, so a subclass that uses
``curriculum_threshold`` or ``apply_curriculum_to_loss`` has to keep
count of the epochs itself, for instance in the Python loop through a
callback.

Training Callbacks
------------------

The loss of every epoch is recorded for all models:

.. code-block:: python

   model.fit(X_train, y_train)
   print(model.loss_history_)          # supervised models

   from prosemble.models import FCM

   fcm = FCM(n_clusters=3).fit(X_train)
   print(fcm.get_objective_history())  # clustering models

A callback is an object that is called after every epoch. Pass a list of
them as ``callbacks``; subclass :class:`~prosemble.core.callbacks.Callback`
to write your own. A callback only observes: the model ends with the same
parameters as without it in the same training loop.

``on_fit_start(model, X)`` is called once before training,
``on_iteration_end(model, info)`` after every epoch and
``on_fit_end(model, info)`` once at the end. For the supervised models
``info`` holds ``prototypes``, ``prototype_labels``, ``params``,
``iteration`` (counted from 0), ``loss`` and ``max_iter``, and
``val_loss`` when validation data are given. For the fuzzy clustering
models it holds ``centroids``, ``labels``, ``weights``, ``iteration``,
``objective`` and ``max_iter``. For the neural-gas, growing-neural-gas
and SOM models it holds ``prototypes``, ``iteration``, ``loss`` and
``max_iter``.

.. _training-progress-bar:

Progress bar
~~~~~~~~~~~~

In a terminal or a notebook, ``fit`` shows how far the training is, in one
line that is updated in place:

.. code-block:: python

   from prosemble.models import GMLVQ

   model = GMLVQ(n_prototypes_per_class=2, max_iter=40, lr=0.01)
   model.fit(X_train, y_train)

.. code-block:: text

   GMLVQ  Epoch 19/40   47%|██████████████                | [00:03<00:03, 5.3 epoch/s, loss=-0.5641, acc=0.9742]

From left to right: the epoch and ``max_iter``, the time used, the time
left, the speed, the training loss of the epoch (the value that
``loss_history_`` keeps), and the training accuracy. The clustering models
show their ``objective``.

``val_loss`` is added when ``fit`` is given ``validation_data``, and
``val_acc`` when an ``AccuracyHistory`` (next section) with
``validation_data`` is among the callbacks:

.. code-block:: python

   from prosemble.core import AccuracyHistory

   model = GMLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 callbacks=[AccuracyHistory(X_train, y_train,
                                            validation_data=(X_val, y_val))])
   model.fit(X_train, y_train)

.. code-block:: text

   GMLVQ  Epoch 100/100  100%|█████| [00:02, 113.3 epoch/s, loss=-0.8261, acc=0.9699, val_acc=0.9765]

The bar can be switched off or set up:

.. code-block:: python

   from prosemble.core import ProgressBar, set_progress_bar

   set_progress_bar(False)                          # no bar for any model
   GMLVQ(callbacks=[])                              # no bar for this model
   GMLVQ(callbacks=[ProgressBar(mode="lines")])     # plain lines, for a log file
   GMLVQ(callbacks=[ProgressBar(accuracy=False)])   # without the accuracy

* Without a terminal or a notebook, nothing is printed unless a
  ``ProgressBar`` is among the callbacks. It then prints one line for every
  tenth of the training.
* The bar works from inside the compiled loop, so training stays compiled
  and gives the same model. With fewer than 8192 values in ``X`` the bar
  only shows the end of the training, which is over at once.
* The accuracy is calculated about twenty times in a training and once at
  its end; in between, the last value stays. Each time the model predicts
  the whole training data, which ``ProgressBar(accuracy=False)`` saves.
* :class:`~prosemble.models.OCDKRSLVQ`, :class:`~prosemble.models.OCWRSLVQ`
  and :class:`~prosemble.models.OCRiemannianRSLVQ` set their threshold after
  the training and show no accuracy.
* A negative loss is normal for GLVQ. Its default loss is the mean of
  :math:`(d^+ - d^-) / (d^+ + d^-)`, where :math:`d^+` is the distance of a
  sample to the nearest prototype of its own class and :math:`d^-` to the
  nearest one of another class. It is negative for a correctly classified
  sample and never below -1.
* The compiled loop runs through all ``max_iter`` epochs. If the model
  converges earlier, the bar shows the epoch and "converged, finishing".
* The time left is known after the second report, because the first epoch
  can include compiling. It is an estimate for all ``max_iter`` epochs.
* The models that a search or a cross-validation compares, and models trained
  inside another model, show no bar. :class:`~prosemble.models.IRMA` shows the one of its final
  classifier.
* :class:`~prosemble.models.LVQ1`, :class:`~prosemble.models.LVQ21` and
  :class:`~prosemble.models.MedianLVQ` do not call callbacks and have no
  progress bar.

Accuracy per epoch
~~~~~~~~~~~~~~~~~~

The loss is what training minimises, the accuracy is usually what matters.
:class:`~prosemble.core.callbacks.AccuracyHistory` records the accuracy and
the balanced accuracy after every epoch, on the training data and on
held-out data:

.. code-block:: python

   from prosemble.core import AccuracyHistory
   from prosemble.core.utils import train_test_split_jax
   from prosemble.datasets import load_breast_cancer_jax
   from prosemble.models import GMLVQ

   data = load_breast_cancer_jax()
   X_train, X_val, y_train, y_val = train_test_split_jax(
       data.input_data, data.labels, test_size=0.3, random_seed=42)
   mean, std = X_train.mean(axis=0), X_train.std(axis=0)
   X_train, X_val = (X_train - mean) / std, (X_val - mean) / std

   history = AccuracyHistory(X_train, y_train, validation_data=(X_val, y_val))
   model = GMLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 callbacks=[history])
   model.fit(X_train, y_train)

   history.epochs_                 # [1, 2, ..., 100]
   history.accuracy_               # training accuracy after each epoch
   history.val_accuracy_           # 0.694 after epoch 1, 0.965 after 10, 0.976 after 100
   history.val_balanced_accuracy_  # 0.734, 0.957, 0.971

The data are standardised with the mean and standard deviation of the
training part, and 30 % are held out. The highest validation accuracy,
0.982, is reached in epoch 53:

.. code-block:: python

   import numpy as np

   best = int(np.argmax(history.val_accuracy_))
   history.epochs_[best], history.val_accuracy_[best]     # (53, 0.982)

Do not report that highest value as the accuracy of the model: an epoch
chosen on the validation data needs other data for its estimate.

:func:`~prosemble.core.vis.plot_training_curves` draws the history next to
the loss, and marks the epoch with the highest validation accuracy:

.. code-block:: python

   from prosemble.core.vis import plot_training_curves

   fig = plot_training_curves(model, history=history)
   fig = plot_training_curves(model, history=history, metric="balanced_accuracy")

What to know:

* The values belong to the parameters after the update of the epoch, like
  ``val_loss_history_``. With ``ema_decay`` or ``lookahead`` the fitted
  model holds averaged parameters and with ``restore_best`` the best ones,
  so its accuracy can differ from the last recorded value.
* Recording needs the Python loop. In the example above training took
  0.8 s in the Python loop against 0.15 s in the compiled loop; the
  predictions for the history added about a tenth to the Python loop.
  ``every=10`` records every tenth epoch only.
* With ``batch_size``, the Python loop and the compiled loop draw their
  mini-batches differently, so a model trained with a callback is not
  identical to one trained without. Both are valid mini-batch training.
  Without ``batch_size`` the two loops agree to rounding.
* It works with the supervised prototype models that train by gradient
  steps. :class:`~prosemble.models.LVQ1`, :class:`~prosemble.models.LVQ21`
  and :class:`~prosemble.models.MedianLVQ` do not call callbacks, and
  their ``fit`` refuses them.

Custom Gradient Rules
---------------------

Prosemble provides infrastructure for subclasses to define custom
backward passes using ``jax.custom_vjp``. This is useful for:

- Optimal transport distances with non-differentiable sorting operations
- Hard thresholding operations that need surrogate gradients
- Distances with numerically unstable standard autodiff

Subclasses opt in by setting ``self._use_custom_vjp = True`` in their
``__init__`` and overriding the ``_custom_vjp_loss`` method:

.. code-block:: python

   class MyModel(GLVQ):
       def __init__(self, **kwargs):
           super().__init__(**kwargs)
           self._use_custom_vjp = True

       def _custom_vjp_loss(self, params, X, y, proto_labels):
           # Implement custom forward + backward pass
           ...

When ``_use_custom_vjp`` is active, gradient checkpointing is
automatically disabled (custom VJP already controls what gets
saved/recomputed).
