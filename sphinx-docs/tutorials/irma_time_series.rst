Which parts of a time series tell the classes apart
===================================================

.. currentmodule:: prosemble.models

:doc:`time_series` classifies the Trace data with :class:`SoftDTWRSLVQ`.
This tutorial asks a different question of the same data: which parts of
the series carry the class, and how many independent ways are there to
tell the classes apart? :class:`IRMA` answers it in rounds. Each round
trains a :class:`GMLVQ`, takes the main direction of its metric, and blocks
that direction for every later round, so each round has to find the class
by other means.

IRMA compares the series time step against time step; it does not align
them as soft-DTW does. It suits series whose events happen at about the
same time in every series. Trace has shifting events, and the last section
shows what this means for the result.

The data
--------

The 100 training and 100 test series of Trace, together: IRMA measures each
round by cross-validation and needs no separate test set. Neighbouring time
steps of a series are nearly equal, and 275 steps are more features than
there are series in a training fold. The mean over each of 25 segments of
11 steps keeps the shape of the series, gives fewer features, and makes
the comparison less sensitive to small shifts in time:

.. code-block:: python

   import sys
   import numpy as np
   import jax.numpy as jnp
   from prosemble.core.pipeline import StandardScaler

   sys.path.insert(0, "benchmarks/time_series")
   from run import load

   X_train, y_train, X_test, y_test = load("Trace")
   X = np.vstack([X_train, X_test])
   y = np.concatenate([y_train, y_test])

   edges = np.linspace(0, X.shape[1], 26).astype(int)       # 25 segments
   segments = np.stack([X[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
   Z = StandardScaler().fit_transform(jnp.asarray(segments))

The rounds
----------

Each class has events that start at different times, so each class gets
three prototypes. ``max_rounds=25`` lets the rounds run until the test of
a round against chance ends them:

.. code-block:: python

   from prosemble.models import IRMA

   model = IRMA(max_rounds=25, n_prototypes_per_class=3, random_seed=0)
   model.fit(Z, jnp.asarray(y))
   model.round_accuracies_[:4]      # [0.94  0.905 0.905 0.86 ]

The figure shows the first four rounds. Each round has one row of panels:

* **The four classes, as the round sees them.** Every series is projected
  onto the direction of the round and drawn back over time: grey for 25
  series of the class, dashed for its three prototypes. The panels of one
  round share a shape, the direction itself; the classes differ in the sign
  and size of it, and that difference is what the round classifies on.
* **The classes along the direction**: the density of each class, and the
  prototypes as ticks below it.
* **Balanced accuracy** of the round, cross-validated, with its p-value
  against chance (0.25 with four classes).
* **Relevance of each segment in this round**, in percent, with its
  standard deviation over the five folds: where the round looks.
* **The direction of this round**, signed: what the round compares. It is
  blocked in every later round.
* **What this round found**: the class pairs the round tells apart, the
  segments it relies on most, and its accuracy in words. Two classes count
  as told apart clearly when the distance between their means along the
  direction is at least twice their pooled standard deviation, and partly
  from once.

.. figure:: /_static/figures/tutorial-irma-timeseries-light.png
   :class: only-light pr-figure

.. figure:: /_static/figures/tutorial-irma-timeseries-dark.png
   :class: only-dark pr-figure

   The first four IRMA rounds on Trace, and below them the relevance of
   all rounds together and the balanced accuracy of every round.

The quantities of the figure come straight from the fitted model:

.. code-block:: python

   V = np.asarray(model.directions_)          # one direction per significant round, orthonormal
   along = np.asarray(Z) @ V[0]               # every series along the direction of round 1
   [along[y == c].mean() for c in range(4)]   # [-1.89, -1.54, 1.69, 1.74]

   relevance = np.asarray(model.round_relevances_)[0]
   100 * relevance / relevance.sum()          # percent per segment, round 1

Reading a round
---------------

A relevance belongs to a segment, not to a class: it says how much the
segment counts when the round compares two series. What the round says
about a class follows from what the class does in the relevant segments.
In round 1, the three segments with the largest relevance hold 52 % of it.
The mean of each class in them:

.. list-table::
   :header-rows: 1
   :widths: 22 18 15 15 15 15

   * - Time steps
     - Relevance
     - Class 1
     - Class 2
     - Class 3
     - Class 4
   * - 0–10
     - 11 %
     - 0.61
     - 0.74
     - −1.66
     - −1.66
   * - 154–164
     - 22 %
     - −0.48
     - −0.52
     - 0.69
     - 0.68
   * - 176–186
     - 19 %
     - 0.00
     - 0.06
     - 0.67
     - 0.68

Classes 1 and 2 begin high and are still low around step 160; classes 3
and 4 begin low and are high by then. Every relevant segment puts the
two pairs on opposite sides, which is why round 1 separates them
completely. Classes 1 and 2 differ only a little, chiefly in how high they
begin, and lie close together along the direction (−1.89 and −1.54), but
both are so narrow that the round still tells them apart.

The four rounds in short:

.. list-table::
   :header-rows: 1
   :widths: 10 16 34 40

   * - Round
     - Balanced accuracy
     - Most relevant time steps
     - Class pairs told apart clearly
   * - 1
     - 0.940
     - 0–10, 154–164, 176–186
     - all except 3–4
   * - 2
     - 0.905
     - 110–120, 154–164, 176–186
     - all except 3–4
   * - 3
     - 0.905
     - 110–120, 121–131, 176–186
     - 1–3, 1–4, 2–3, 2–4
   * - 4
     - 0.860
     - 143–153, 165–175, 187–197
     - 1–2, 1–4, 2–3, 2–4 (1–3 partly)

Rounds 2 and 3 use the same stretch of time as round 1 in other
combinations: the direction is blocked, not the segments. Round 3 finds the
two pairs again in the steps 110 to 131, where classes 1 and 2 have fallen
and classes 3 and 4 have risen.

The prototypes hardly move from round to round. Between round 1 and the
next three rounds a prototype moves by 0.29 to 0.34 on average, while
prototypes of different classes are 6.71 apart (standardised segment
values). A prototype stays where its class lies; what a round adds is a
new direction to look at the classes along. That is why the class panels
show the series as the round sees them and not as they are.

How far to trust the later rounds
---------------------------------

All 25 rounds ran; only the last one, at 0.325, was no longer above chance
at the 5 % level (p = 0.051). That many rounds have two causes:

* Neighbouring segments carry nearly the same information. When one
  combination of them is blocked, another combination of the same stretch
  of time still tells the classes apart.
* Each direction is estimated from 200 series. The part of the class
  information that an estimated direction misses stays in the data, and a
  later round finds it with a weak but significant accuracy.

Read the first rounds as findings. For the later ones, look at the
standard deviations of their relevances, and end the rounds at an accuracy
that matters for the question, for example with ``min_accuracy=0.85``.

The classifier that combines all rounds, ``model.predict``, reaches a
balanced accuracy of 0.765 (``combined_accuracy_``), less than round 1
alone, because it gives the many weak rounds a share of the weight. IRMA is
a tool for analysis. For classifying these data, :class:`SoftDTWRSLVQ` in
:doc:`time_series` is the better choice.

What a fixed time step cannot see
---------------------------------

No round tells class 3 from class 4 apart. Both rise somewhere between
steps 47 and 118; class 3 then carries a short ripple that class 4 lacks, and
where the ripple falls varies from series to series (in half of them
between steps 170 and 202). Averaged at fixed times, such a ripple cancels
out: the mean curves of the two classes differ by at most 0.08. A model
that aligns the series, such as :class:`SoftDTWRSLVQ`, sees it. When IRMA finds no direction for a
pair of classes, check whether their difference shifts in time before
concluding that the series carry no information about it.

Next steps
----------

* :doc:`all_relevant_features` runs IRMA on the wine measurements, where
  every feature has a fixed meaning.
* :ref:`irma` in the user guide has the method, ``min_accuracy``,
  ``directions_per_round`` and ``initial_directions``.
* :doc:`/user_guide/time_series` describes the soft-DTW models.
* ``irma_timeseries`` in ``sphinx-docs/_scripts/make_figures.py`` draws
  the figure above.
