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
   model.round_accuracies_     # [0.991 0.976 0.908 0.853 0.717 0.654]
   model.round_p_values_       # all below 1e-9

``round_accuracies_`` holds the cross-validated balanced accuracy of each
round. With three cultivars, guessing gives 0.333. The first model is
nearly perfect. The second, which may not use the best direction of the
first, still reaches 0.976, and the sixth, with five directions closed,
0.654. The p-values test each round against guessing.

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
     - flavanoids 36.3 ± 7.0, proline 18.4 ± 2.5, alcohol 9.7 ± 2.7
   * - 2
     - 0.976
     - proline 22.8 ± 8.9, OD280/OD315 13.1 ± 3.0, alcohol 11.0 ± 1.4
   * - 3
     - 0.908
     - colour intensity 35.6 ± 11.3, flavanoids 11.8 ± 5.6
   * - 4
     - 0.853
     - hue 24.4 ± 4.1, magnesium 19.2 ± 8.3, OD280/OD315 17.3 ± 10.5
   * - 5
     - 0.717
     - total phenols 31.6 ± 11.5, nonflavanoid phenols 21.2 ± 5.6
   * - 6
     - 0.654
     - malic acid 31.9 ± 11.8, magnesium 21.9 ± 10.7

Round 1 is an ordinary GMLVQ: nothing is closed to it. Its relevance matrix
has rank two (the two largest eigenvalues hold 56 % and 44 % of the trace),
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
proanthocyanins (0.5 %), malic acid (1.0 %) and nonflavanoid phenols
(1.1 %). From the single model alone, all four look dispensable. In the
combined profile they have 4.8 %, 2.8 %, 6.0 % and 3.8 %, and each of
them is among the three leading measurements of a later round.

Malic acid is the clearest case. It leads round 6, and a GLVQ that sees
nothing but malic acid reaches a cross-validated balanced accuracy of
0.670 ± 0.082, twice the value of guessing. The first model did not need
it because flavanoids and proline already separate the cultivars. Its low
relevance says that it is redundant there, not that it is uninformative.

Magnesium shows why a relevance should be read with care. On its own it
reaches only 0.402 ± 0.060, hardly above 0.333. Its weight in rounds 4 and
6 comes from its use together with other measurements, and the standard
deviations in those rounds (± 8.3 and ± 10.7) say that the folds do not
agree well on it.

Three rules follow for a report:

* A low relevance in one GMLVQ does not show that a feature is
  uninformative. Look down its column over all rounds.
* The standard deviations grow from round to round. A relevance of
  15.6 ± 13.4 (proanthocyanins in round 6) is not a finding.
* What a late round finds is weak evidence, because its accuracy is low.

How far the information reaches
-------------------------------

``max_rounds=6`` ended the analysis above, not the data: round 6 is still
far above guessing. Without the limit,

.. code-block:: python

   free = IRMA(max_rounds=X.shape[1], random_seed=0).fit(X, y)
   free.round_accuracies_
   # [0.991 0.976 0.908 0.853 0.717 0.654 0.574 0.515 0.582 0.507 0.493
   #  0.436 0.454]

all 13 rounds stay above guessing at the 5 % level, the last two with
p = 0.026 and p = 0.012. On these data no direction of the measurement
space is free of class information. Thirteen tests at the 5 % level are
not one test at that level, and the weak late rounds are the ones that can
change with the seed, the folds or the machine
(:doc:`/user_guide/reproducibility`).

Classifying with the result
---------------------------

``model.predict`` uses all directions, each weighted by how far its round
is above guessing. Its cross-validated balanced accuracy is in ``combined_accuracy_``:
0.974 here, against 0.991 of round 1 alone. IRMA is a tool for analysis.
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
