Features a single model leaves out
==================================

.. currentmodule:: prosemble.models

:doc:`interpretable_classification` reads the relevances of one
:class:`GMLVQ` on the wine data. They show what that model uses. They do
not show what the data hold: a measurement with a relevance near zero may
tell nothing about the cultivar, or it may tell the same as a measurement
the model already has. This tutorial separates the two cases with
:class:`IRMA`.

The data
--------

The 178 wines with their 13 measurements, standardised. No test part is
set aside here: IRMA measures every round by cross-validation.

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np
   from sklearn.datasets import load_wine
   from prosemble.core.pipeline import StandardScaler

   wine = load_wine()
   X = StandardScaler().fit_transform(jnp.asarray(wine.data, dtype=jnp.float32))
   y = jnp.asarray(wine.target)

One round after another
-----------------------

IRMA trains a GMLVQ, takes the main direction of its relevance matrix, and
trains the next GMLVQ with that direction closed to it. The second model
has to separate the cultivars by other means, the third by yet other
means, and so on:

.. code-block:: python

   from prosemble.models import IRMA

   model = IRMA(max_rounds=6, random_seed=0).fit(X, y)
   model.round_accuracies_     # [0.991 0.970 0.908 0.848 0.725 0.607]
   model.round_p_values_       # all below 1e-6

``round_accuracies_`` holds the cross-validated balanced accuracy of each
round. With three cultivars, guessing gives 0.333. The first model is
nearly perfect. The second, which may not use the best direction of the
first, still reaches 0.970, and the sixth, with five directions closed,
0.607. The p-values test each round against guessing.

What each round uses
--------------------

.. code-block:: python

   from prosemble.core import plot_irma_directions

   plot_irma_directions(model, X, y, feature_names=wine.feature_names,
                        class_names=['cultivar 1', 'cultivar 2', 'cultivar 3'])

.. figure:: /_static/figures/tutorial-directions-rounds-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-directions-rounds-dark.png
   :class: only-dark pr-figure

   One row per round and a last row for all rounds together. Left: the
   wines along the direction of the round. Middle: the relevance of each
   measurement in that round in percent, with its standard deviation over
   the five cross-validation folds. Right: the balanced accuracy.

Every row is led by other measurements:

.. list-table::
   :header-rows: 1
   :widths: 12 18 70

   * - Round
     - Balanced accuracy
     - Leading measurements (relevance in percent ± standard deviation)
   * - 1
     - 0.991
     - flavanoids 35.1 ± 7.3, proline 18.9 ± 2.4, alcohol 9.8 ± 2.7
   * - 2
     - 0.970
     - proline 23.6 ± 7.7, alcohol 11.8 ± 4.2, OD280/OD315 11.7 ± 3.2
   * - 3
     - 0.908
     - colour intensity 36.4 ± 18.8, OD280/OD315 10.8 ± 8.5
   * - 4
     - 0.848
     - hue 20.6 ± 5.9, total phenols 19.1 ± 10.4, magnesium 17.1 ± 4.5
   * - 5
     - 0.725
     - total phenols 33.5 ± 18.9, hue 19.7 ± 8.2
   * - 6
     - 0.607
     - magnesium 28.2 ± 6.7, OD280/OD315 17.7 ± 10.2, malic acid 17.0 ± 9.4

Round 1 is an ordinary GMLVQ: nothing is closed to it. Its relevance matrix
has rank two (the two largest eigenvalues hold 55 % and 45 % of the trace),
and, as in the first tutorial, flavanoids and proline are in front.

One model against all rounds
----------------------------

``relevances_`` combines the rounds. Next to the profile of round 1 it
shows what a single model leaves out:

.. code-block:: python

   first = np.asarray(model.round_relevances_)[0]     # one GMLVQ
   every = np.asarray(model.relevances_)              # all six rounds

.. figure:: /_static/figures/tutorial-directions-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-directions-dark.png
   :class: only-dark pr-figure

   Relevance of each measurement in round 1 and in all six rounds together.

Four measurements have less than 2 % in round 1: magnesium (0.0 %),
proanthocyanins (0.4 %), malic acid (1.0 %) and nonflavanoid phenols
(1.1 %). From the single model alone, all four look dispensable. In the
combined profile magnesium has 8.7 % and malic acid 3.2 %, and both are
among the three leading measurements of round 6. Nonflavanoid phenols
(2.7 %) and proanthocyanins (0.8 %) stay below 7 % in every round.

Malic acid is the clearest case. It has 17.0 % in round 6, and a GLVQ
that sees nothing but malic acid reaches a cross-validated balanced
accuracy of 0.670 ± 0.082, twice the value of guessing (``GLVQ(max_iter=100,
lr=0.01, random_seed=0)`` on that one column, five stratified folds with
``random_seed=0``, mean ± standard deviation over the folds). The first model
did not need it because flavanoids and proline already separate the
cultivars. Its low relevance says that it is redundant there, not that it
is uninformative.

Magnesium shows why a relevance should be read with care. It leads
round 6, but on its own it reaches only 0.402 ± 0.060, hardly above 0.333.
Its weight in rounds 4 and 6 comes from its use together with other
measurements, and round 6 as a whole reaches only 0.607.

Three rules follow for a report:

* A low relevance in one GMLVQ does not show that a feature is
  uninformative. Look down its column over all rounds.
* The standard deviations tend to grow with the rounds. A relevance of
  9.7 ± 12.6 (flavanoids in round 3) is not a finding.
* What a late round finds is weak evidence, because its accuracy is low.

How far the information reaches
-------------------------------

``max_rounds=6`` ended the analysis above, not the data: round 6 is still
far above guessing. Without the limit,

.. code-block:: python

   free = IRMA(max_rounds=X.shape[1], random_seed=0).fit(X, y)
   free.round_accuracies_
   # [0.991 0.970 0.908 0.848 0.725 0.607 0.594 0.581 0.601 0.508 0.510
   #  0.468 0.471]

all 13 rounds stay above guessing at the 5 % level, the last two with
p = 0.0061 and p = 0.0045. On these data no direction of the measurement
space is free of class information. The weak late rounds are the ones
that can change with the seed, the folds or the machine
(:doc:`/user_guide/reproducibility`).

Classifying with the result
---------------------------

``model.predict`` uses all directions, each weighted by how far its round
is above guessing. Its cross-validated balanced accuracy is in ``combined_accuracy_``:
0.970 here, against 0.991 of round 1 alone. IRMA is a tool for analysis.
For the best classifier of these data, a single GMLVQ is enough.

The classifier of one round is available too, for example when the
measurements of a later round are cheaper to obtain:

.. code-block:: python

   second = model.round_model(2)      # a GMLVQ; rounds count from 1
   second.predict(X)
   model.transform(X).shape           # (178, 6): the wines along the directions

Next steps
----------

* :ref:`irma` in the user guide has the method, a two-class example, and
  ``initial_directions`` for effects that should not count as class
  information.
* :doc:`/user_guide/interpretation` collects the ways to inspect a fitted
  model.
* ``examples/irma_wine.py`` in the repository runs this analysis as a
  script.
