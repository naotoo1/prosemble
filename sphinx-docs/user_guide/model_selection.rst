Model selection and evaluation
==============================

.. currentmodule:: prosemble.core

Prosemble includes the tools to preprocess data, estimate a model's
accuracy, tune its hyperparameters, validate it on mutated labels and
compare models over many datasets.
They work on JAX arrays and follow the conventions of scikit-learn.

Pipelines
---------

A :class:`~pipeline.Pipeline` chains preprocessing steps with a final model,
so that the preprocessing is fitted on training data only. Prosemble
provides :class:`~pipeline.StandardScaler`, :class:`~pipeline.MinMaxScaler`
and :class:`~pipeline.PCA`.

.. code-block:: python

   from prosemble.core.pipeline import Pipeline, StandardScaler
   from prosemble.models import GMLVQ

   pipe = Pipeline([
       ("scale", StandardScaler()),
       ("model", GMLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01)),
   ])
   pipe.fit(X_train, y_train)
   pipe.predict(X_test)

Cross-validation
----------------

:func:`~model_selection.cross_val_score` fits a fresh copy of the model on
each of ``cv`` folds and returns the score on each held-out fold:

.. code-block:: python

   from prosemble.core.model_selection import cross_val_score
   from prosemble.datasets import load_breast_cancer_jax

   data = load_breast_cancer_jax()
   scores = cross_val_score(pipe, data.input_data, data.labels, cv=5)
   print(scores.mean())    # 0.970

``scoring`` accepts ``'accuracy'``, ``'balanced_accuracy'``,
``'neg_log_loss'`` or any callable ``scorer(y_true, y_pred)``.

``'neg_log_loss'`` scores the probabilities of ``predict_proba`` instead of
the predicted labels. It is the negative of the log-loss over the :math:`n`
test samples,

.. math::

   \frac{1}{n} \sum_{i=1}^{n} \ln p(y_i \mid x_i),

so it is at most 0 and larger is better, as with the other scores. Use it to
compare models, or to choose settings, when the probabilities themselves
matter and not only the class with the largest one:

.. code-block:: python

   from prosemble.core import Pipeline, StandardScaler, StratifiedKFold
   from prosemble.models import MRSLVQ, RSLVQ

   for model in (RSLVQ(max_iter=100), MRSLVQ(max_iter=100)):
       pipe = Pipeline([('scale', StandardScaler()), ('model', model)])
       scores = cross_val_score(pipe, data.input_data, data.labels,
                                cv=StratifiedKFold(5), scoring='neg_log_loss')
       print(type(model).__name__, scores.mean())

A probability of 0 for the true class counts as the machine epsilon of its
data type, which bounds the loss of one sample at about 16 in single
precision. The model needs a ``predict_proba`` with one column for each
class and rows that sum to 1, which the one-class models, ``CBC`` and
``ImageCBC`` do not have.
See :doc:`probabilities` for what the probabilities of the models mean.

Choosing the splits
-------------------

``cv`` decides which samples are held out. An integer gives a shuffled
K-fold that does not look at the labels. For anything else pass a splitter:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Splitter
     - Use it when
   * - :class:`~model_selection.StratifiedKFold`
     - classification: every fold keeps the class proportions. With few
       samples or classes of unequal size a plain K-fold can leave a fold
       with almost no sample of a class.
   * - :class:`~model_selection.RepeatedStratifiedKFold`,
       :class:`~model_selection.RepeatedKFold`
     - the data set is small and the result should not depend on one
       division into folds.
   * - :class:`~model_selection.GroupKFold`
     - several samples come from the same patient, device or site. A group
       is never divided between training and test set.
   * - :class:`~model_selection.TimeSeriesSplit`
     - the samples are ordered in time: train on the past, test on what
       follows.
   * - :class:`~model_selection.LeaveOneOut`
     - very few samples: every sample is the test set once.
   * - :class:`~model_selection.KFold`
     - regression or clustering, where there are no classes to balance.

.. code-block:: python

   from prosemble.core.model_selection import (
       GroupKFold, RepeatedStratifiedKFold, StratifiedKFold)

   X, y = data.input_data, data.labels

   scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5))
   print(scores.mean())    # 0.974

   # 3 x 5 folds, each repeat with another shuffle
   scores = cross_val_score(pipe, X, y, cv=RepeatedStratifiedKFold(5, 3))
   print(scores.shape, scores.mean())    # (15,) 0.971

   # patient[i] is the patient that sample i comes from
   scores = cross_val_score(pipe, X, y, cv=GroupKFold(5), groups=patient)

If the samples of a group are similar and the groups are divided, the model
is tested on patients it has seen, and the score is too good for new
patients. Groups that are passed to a prosemble splitter that would
ignore them give an error, not a silently wrong score. A splitter from
another library is not checked: it receives the groups and may ignore
them.

The scores of a repeated cross-validation are not independent of each
other, because every repeat uses the same samples. Their mean is a better
estimate than that of one repeat; their standard deviation is not the
standard error of that mean.

``cv`` also accepts any object with a ``split(X, y, groups)`` method, such
as the splitters of scikit-learn, and a list of ``(train, test)`` index
pairs for splits that are fixed in advance. Pairs in which training and
test set share a sample are rejected.

:func:`~model_selection.cross_val_predict` returns, for every sample, the
prediction of the model that was not trained on it. Use it for scores that
need many samples at once, as with :class:`~model_selection.LeaveOneOut`:

.. code-block:: python

   from prosemble.core import balanced_accuracy_score_jax
   from prosemble.core.model_selection import LeaveOneOut, cross_val_predict

   predicted = cross_val_predict(pipe, X, y, cv=LeaveOneOut())
   balanced_accuracy_score_jax(y, predicted)

Hyperparameter search
---------------------

:class:`~model_selection.GridSearchCV` tries every combination in a grid
by cross-validation and refits the best one on all the data. Parameters of
a pipeline step are addressed as ``step__parameter``:

.. code-block:: python

   from prosemble.core.model_selection import GridSearchCV

   search = GridSearchCV(
       pipe,
       {"model__n_prototypes_per_class": [1, 2],
        "model__lr": [0.01, 0.05]},
       cv=3,
   )
   search.fit(data.input_data, data.labels)

   search.best_params_      # {'model__lr': 0.05, 'model__n_prototypes_per_class': 2}
   search.best_score_       # mean cross-validated accuracy of the best setting
   search.predict(X_new)    # uses the refitted best model

``cv`` takes the same splitters, and ``fit`` takes ``groups``.

A grid grows quickly: three values for each of four parameters are 81
settings. :class:`~model_selection.RandomizedSearchCV` tries a chosen number
of settings drawn at random instead. Each parameter is given as a list of
values or as a distribution to draw from, which allows continuous ranges:

.. code-block:: python

   from scipy.stats import loguniform
   from prosemble.core.model_selection import RandomizedSearchCV

   search = RandomizedSearchCV(
       pipe,
       {"model__n_prototypes_per_class": [1, 2, 3],
        "model__lr": loguniform(1e-3, 1e-1)},     # any value from 0.001 to 0.1
       n_iter=10,                                 # settings to try
       cv=StratifiedKFold(3),
       random_seed=0,
   )
   search.fit(data.input_data, data.labels)
   search.best_params_      # {'model__lr': 0.0519, 'model__n_prototypes_per_class': 2}
   search.best_score_       # 0.970

When only some of the parameters matter, which is the usual case, ten random
settings try ten different values of each parameter, where a grid of nine
settings tries three (Bergstra & Bengio, 2012). Use ``loguniform`` for
parameters that act through their order of magnitude, such as a learning
rate. If all parameters are lists, no setting is drawn twice. The result
depends on ``random_seed``: the search finds a good setting, not necessarily
the best one.

:func:`~model_selection.clone` makes an unfitted copy of a model, optionally
with new parameters: ``clone(model, lr=0.05)``.

Nested cross-validation
-----------------------

``search.best_score_`` is not the accuracy to report. The setting was chosen
because it scored highest on those folds, so the number is too good. On
data whose labels have nothing to do with the features (40 samples, 30
features, a search over 30 settings) the search reports an accuracy of 0.70
on average where the truth is 0.50.

:func:`~model_selection.nested_cross_val_score` keeps every test set away
from the search. For each outer split the search runs on the training part
only; its best model is then scored on the outer test set. On the same
data it gives 0.50.

.. code-block:: python

   from prosemble.core.model_selection import nested_cross_val_score

   result = nested_cross_val_score(
       pipe,
       {"model__n_prototypes_per_class": [1, 2],
        "model__lr": [0.01, 0.05]},
       X, y,
       outer_cv=StratifiedKFold(5),    # measures the accuracy
       inner_cv=StratifiedKFold(3),    # chooses the setting
   )
   result.scores.mean()     # 0.979: accuracy of the tuned model on new data
   result.best_params       # the setting chosen in each outer split
   result.inner_scores      # what each search reported

The settings may differ between the outer splits. That is expected: the
result is the accuracy of the whole procedure, search included. For the
model to use afterwards, run :class:`~model_selection.GridSearchCV` once on
all the data. With ``n_iter=10`` the inner search is a
:class:`~model_selection.RandomizedSearchCV` over ten settings, and the
dictionary may hold distributions.

Mutation validation
-------------------

Mutation validation is based on a single interpretable score which measures
the ability of a learner to withstand perturbation in the target space
while the input space remains unadulterated (Otoo, 2023; Zhang et al.,
2021). It uses the whole data set in training and evaluation, and is
therefore suited to problems where training data is diminutive and
inadequate for the cross-validation and holdout evaluation schemes.

The model is trained twice with the same settings: once on the labels, and
once on labels of which a share :math:`\varphi` has been changed. The score
is

.. math::

   mv = (1 - 2\varphi)\, RMTA + TA - MTA + \varphi ,

with three accuracies on the training samples:

* :math:`TA`, the training accuracy: the model trained on the original
  labels, evaluated against the original labels. It shows how well the
  model fits the data.
* :math:`RMTA`, the robust mutation training accuracy: the model trained on
  the mutated labels, evaluated against the original labels. A high value
  means that the model recovers the original classes although a share of its
  training labels was wrong.
* :math:`MTA`, the mutation training accuracy: the model trained on the
  mutated labels, evaluated against the mutated labels. A value close to 1
  means that the model has also reproduced the mutated labels, that is,
  memorised them. A model that recovers the original classes stays near
  :math:`1 - \varphi`.

In the best case the second model is hardly affected by the mutated labels:
:math:`RMTA` is close to 1, :math:`TA - MTA` is close to :math:`\varphi`,
and the score is close to 1.

The score should be interpreted jointly with its three components. It can
also be high, and for more than two classes exceed 1, when the model fitted
on the mutated labels degenerates to chance level; this case is identified
by a low :math:`RMTA`.

.. code-block:: python

   from prosemble.core.model_selection import mutation_validation_score
   from prosemble.models import GLVQ

   result = mutation_validation_score(
       GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01),
       X, y,
       ratio=0.2,                 # the share of labels to change
       distribution="balanced",   # from every class in proportion to its size
   )
   result.score                   # the mutation validation score
   result.training_score          # TA
   result.robust_mutation_score   # RMTA
   result.mutation_score          # MTA
   result.estimator               # the model trained on the original labels

The model is fitted twice, whatever the number of samples.
``result.estimator`` is the model trained on all the samples and the
original labels: the one to use if the score is accepted.

:func:`~model_selection.mutate_labels` does the mutation and can be called
on its own. ``distribution`` decides which samples are chosen:

* ``"global"``: among all samples;
* ``"uniform"``: the same number from every class;
* ``"balanced"`` (the default): from every class in proportion to its
  size.

For classes of equal size the paper recommends ``"global"`` or
``"uniform"``, for classes of unequal size ``"balanced"``. ``method``
decides how a chosen label is changed: ``"unique"`` (the default) replaces
it by another class drawn at random, ``"next"`` by the label of the next
sample. With ``"next"`` a label only changes if the next sample is of
another class, so fewer labels than asked may change; ``result.n_mutated``
is the number that did. The ratio lies between 0 and 0.5 and is fixed
before the run.

``scoring`` takes ``"accuracy"``, ``"balanced_accuracy"`` or a function
``scorer(y_true, y_pred)``, as in cross-validation. The evaluation metric
must be cautiously chosen based on model cost function type, target space
distribution and learning goals. The score depends on which labels were
drawn, so fix ``random_seed`` when comparing models.

**Interpreting the score.** The paper reads the score in relation to the best
case, to cross-validation and to the complexity of the model:

* *The score itself.* In the best case the learner has two properties, good
  generalisation and numerical stability. It is then almost not susceptible
  to the perturbation of the target space, and the score is close to 1. The
  further the score falls below 1, the less this holds.
* *Against cross-validation.* The signed delta significance compares the
  score with the cross-validated accuracy :math:`CV` of the same model:

  .. math::

     \delta_d = \begin{cases} +v & \text{if } MV \geq CV \\
                              -v & \text{otherwise} \end{cases}
     \qquad v = |MV - CV| .

  With :math:`\delta_d > 0` the decision boundary is insensitive to mutant
  labels in the target space, with :math:`\delta_d < 0` it is sensitive to
  them, and :math:`v` accounts for the extent of the observed sensitivity.
* *Against the model complexity.* The score is computed for an increasing
  number of prototypes per class. A rising score indicates that the goodness
  of fit rises with the number of prototypes, a stable score that it hardly
  depends on it, and a falling score that it decreases. If a learner with
  fewer prototypes has a similar score, the less complex learner is
  preferred.
* *With a holdout score.* In the cases analysed in the paper, a holdout score
  that decreases, stabilises and is less than the :math:`CV` score went with
  a less complex learner of better MV score, and a holdout score that rises
  and stabilises with a more complex learner of better MV score.

.. code-block:: python

   from prosemble.core.model_selection import cross_val_score

   for k in (1, 3, 5):
       model = GLVQ(n_prototypes_per_class=k, max_iter=100, lr=0.01)
       mv = mutation_validation_score(model, X, y, ratio=0.2).score
       cv = float(cross_val_score(model, X, y, cv=5).mean())
       print(k, mv, cv, mv - cv)      # the last value is delta_d

Cross-validation estimates the generalisation accuracy; the MV score offers an
interpretable reflection of the goodness of fit during the model selection
process. The model to deploy is the one trained on the entire data set with
the original labels, ``result.estimator``.

Evaluating one classifier
-------------------------

An accuracy hides which classes are confused.
:func:`~evaluation.evaluate` predicts a dataset with a fitted model and
returns the confusion matrix with the scores that follow from it:

.. code-block:: python

   from prosemble.core.evaluation import evaluate
   from prosemble.core.utils import train_test_split_jax

   X_train, X_test, y_train, y_test = train_test_split_jax(
       data.input_data, data.labels, test_size=0.3, random_seed=0)
   pipe.fit(X_train, y_train)

   result = evaluate(pipe, X_test, y_test, class_names=["malignant", "benign"])
   result.summary()     # accuracy 0.976, balanced accuracy 0.969, n 170
   result.matrix        # [[ 61   4]     rows: true class
                        #  [  0 105]]    columns: predicted class
   result.recall        # [0.938 1.   ]  share of each true class found
   result.precision     # [1.    0.963] share of each prediction that is right
   result.f1            # [0.968 0.981]
   result.normalized    # the matrix with every row divided by its sum

Here all four errors are malignant samples predicted as benign: the
accuracy of 0.976 does not show that, the recall of 0.938 for the first
class does.

:func:`~evaluation.confusion_matrix` takes true and predicted labels
directly. The labels can be of any kind (strings, or integers that do not
start at 0), and ``labels=`` fixes the order of the classes or adds one
that is absent from the data. Two rules keep the numbers honest:

* A score that would divide by zero is NaN, not 0. A class without samples
  has no recall and a class that was never predicted has no precision.
  ``balanced_accuracy`` is the mean recall over the classes that have
  samples.
* A label in the data that is not among ``labels`` is an error. It would
  otherwise be left out of the counts without notice.

:func:`~vis.plot_confusion_matrix` draws the result, with the counts or,
with ``normalized=True``, the share of each true class in every cell:

.. code-block:: python

   from prosemble.core.vis import plot_confusion_matrix

   fig = plot_confusion_matrix(result, normalized=True)
   fig.savefig("confusion.pdf")

Evaluate on data that played no part in training or in choosing the
settings. If the same test set was used to choose them, the scores are too
high; use nested cross-validation (above) for the estimate.

:doc:`/tutorials/evaluating_classifiers` goes through an evaluation with
ten classes, from the accuracy per epoch to the confusion matrix.

Comparing models over many datasets
-----------------------------------

A difference in mean accuracy over a few datasets says little on its own.
:mod:`prosemble.core.evaluation` implements the procedure of Demšar (2006)
for comparing classifiers over many datasets. It starts from a table of
scores, one row per dataset and one column per method:

.. code-block:: python

   from prosemble.core.evaluation import (
       compare_to_reference, friedman_test, nemenyi_critical_difference)

   # table[i, j]: accuracy of method j on dataset i
   result = friedman_test(table)
   result.mean_ranks        # rank 1 is best
   result.p_value           # are the methods' ranks different at all?

   # Each method against a reference, Wilcoxon signed-rank tests with
   # Holm's correction for the number of comparisons
   # wins, ties and losses count the datasets on which the reference
   # scores higher, equal or lower than method r.method
   for r in compare_to_reference(table, reference=0):
       print(r.method, r.wins, r.ties, r.losses, r.holm_p_value)

   # The smallest difference in mean ranks that the Nemenyi test calls
   # significant
   cd = nemenyi_critical_difference(n_methods=table.shape[1],
                                    n_datasets=table.shape[0])

The :doc:`benchmarks </benchmarks/index>` in the repository use exactly
this protocol, and :doc:`probabilities` describes the module's measures of predicted
probabilities.

.. rubric:: References

Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter
Optimization. *Journal of Machine Learning Research*, 13, 281–305.

Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple
Data Sets. *Journal of Machine Learning Research*, 7, 1–30.

Otoo, N. A. (2023). Mutation Validation for Learning Vector Quantization.
viXra:2308.0112.

Zhang, J. M., Harman, M., Guedj, B., Barr, E. T., & Shawe-Taylor, J.
(2021). Model validation using mutated training labels: An exploratory
study.
