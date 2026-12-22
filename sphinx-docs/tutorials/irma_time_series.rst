Which parts of a time series tell the classes apart
===================================================

.. currentmodule:: prosemble.models

:doc:`time_series` classifies the Trace data with :class:`SoftDTWRSLVQ`.
This tutorial asks a different question of the same data: which parts of
the series carry the class, and how many independent ways are there to
tell the classes apart? :class:`IRMA` answers it in rounds. Each round
trains a new :class:`GMLVQ`, takes the main direction of its metric, and
blocks that direction for every later round, so each round has to find the
class by other means.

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

Every round starts from one prototype per class, placed at the class mean
(the default), and trains it anew; the only thing a round passes on is its
direction. On these data the default of 100 epochs ends before the
directions settle, so the rounds train for 1000: between 1000 and 3000
epochs the directions of the first two rounds agree to a cosine of 0.99.
``max_rounds=25`` lets the rounds run until the test of a round against
chance ends them:

.. code-block:: python

   from prosemble.models import IRMA

   model = IRMA(max_rounds=25, max_iter=1000)
   model.fit(Z, jnp.asarray(y))
   model.round_accuracies_[:4]      # [0.89 0.87 0.85 0.78]

The figure shows the first four rounds, then the classifier that combines
all rounds, then the accuracy of every round. Each round has these panels:

* **Series as this round sees them.** Every series is projected onto the
  direction of the round and drawn back over time, 25 series per class.
  The panels of one round share a shape, the direction itself; the classes
  differ in its sign and size, and that difference is what the round
  classifies on.
* **Its prototype.** The class mean the round starts from (dotted) and the
  prototype after the training of the round (dashed), over the series of
  the class in grey.
* **Classes along the direction.** The density of each class along the
  direction, with the prototypes as ticks below it.
* **Samples and prototypes.** Every series on the two leading eigenvectors
  of the relevance matrix of the round, the prototypes as diamonds. The
  first eigenvector is the direction of the round. The labels give the
  share of each eigenvector in the matrix.
* **Balanced accuracy** of the round, cross-validated, with its p-value
  against chance (0.25 with four classes).
* **Relevance of each segment in this round**, in percent, with its
  standard deviation over the five folds: where the round looks.
* **Direction of this round**: the weight of each segment, black for
  positive and grey for negative. It is blocked in every later round.
* **What this round found**: the class pairs the round tells apart, the
  two segments it compares, the segments it relies on most, and its
  accuracy in words. Two classes count as told apart clearly when the
  distance between their means along the direction is at least twice
  their pooled standard deviation, and partly from once.

.. figure:: /_static/figures/tutorial-irma-timeseries-light.png
   :class: only-light pr-figure pr-zoom

.. figure:: /_static/figures/tutorial-irma-timeseries-dark.png
   :class: only-dark pr-figure pr-zoom

   The first four IRMA rounds on Trace, the classifier that combines all
   rounds, and the balanced accuracy of every round.

The quantities of the figure come straight from the fitted model:

.. code-block:: python

   V = np.asarray(model.directions_)          # one direction per kept round, orthonormal
   v = V[0] * np.sign(V[0][np.argmax(np.abs(V[0]))])   # sign: largest weight positive
   along = np.asarray(Z) @ v                  # every series along the direction of round 1
   [along[y == c].mean() for c in range(4)]   # [-1.05, -0.84, 0.93, 0.96]

   relevance = np.asarray(model.round_relevances_)[0]
   100 * relevance / relevance.sum()          # percent per segment, round 1

Reading a round
---------------

The direction is a list of 25 weights, one per segment, whose squares sum
to one. The position of a series along it is the sum over the segments of
weight times the standardised value of the series there. A positive
weight (black) moves a series that is high in the segment to the positive
end; a negative weight (grey) moves it to the negative end. Only the
pattern of the signs matters: turning every sign round gives the same
direction, mirrored, so the figure makes the largest weight positive.

The weights come from the relevance matrix :math:`\Lambda` of the round:
the direction is its leading eigenvector. The relevance of a segment is
the diagonal entry of :math:`\Lambda`. When one eigenvector dominates the
matrix, the relevance is close to the squared weight, so the relevance
says how much a segment counts and the weight also says in which sense.

Round 1 in numbers, with the mean of each class in the segments of the
largest weights:

.. list-table::
   :header-rows: 1
   :widths: 20 14 14 14 14 14

   * - Time steps
     - Weight
     - Class 1
     - Class 2
     - Class 3
     - Class 4
   * - 154–164
     - +0.62
     - −0.80
     - −0.86
     - 0.83
     - 0.83
   * - 11–21
     - −0.46
     - 0.93
     - 1.04
     - −0.99
     - −0.99
   * - 187–197
     - −0.32
     - −0.79
     - −0.52
     - 0.62
     - 0.68

The two largest weights have opposite signs: the round compares steps
154–164 with steps 11–21. Classes 1 and 2 are high at the start and low
around step 160, classes 3 and 4 the other way round, so both weights move
the classes the same way, and the sum puts them at −1.05, −0.84, 0.93 and
0.96. The smaller negative weights around 154–164 make the round compare
that stretch with its neighbours: it reacts to the shape of the stretch,
not only to its level. The three segments with the largest relevance hold
56 % of it.

The four rounds in short:

.. list-table::
   :header-rows: 1
   :widths: 8 12 28 26 26

   * - Round
     - Balanced accuracy
     - Compares steps
     - Most relevant time steps
     - Class pairs told apart clearly
   * - 1
     - 0.89
     - 154–164 (+) with 11–21 (−)
     - 11–21, 154–164, 187–197
     - all except 3–4
   * - 2
     - 0.87
     - 0–10 (+) with 187–197 (−)
     - 0–10, 11–21, 22–32
     - all except 3–4
   * - 3
     - 0.85
     - 110–120 (+) with 121–131 (−)
     - 22–32, 110–120, 165–175
     - 1–3, 1–4, 2–3, 2–4
   * - 4
     - 0.78
     - 33–43 (+) with 165–175 (−)
     - 33–43, 154–164, 165–175
     - all except 3–4

Each round separates classes 1 and 2 from classes 3 and 4 with another
combination of time steps: the series carry that split in several
independent ways. The samples panels add how many directions a round
uses. The first eigenvector holds 69 % of the matrix of round 1, 100 % in
round 2, 84 % in round 3 and 98 % in round 4. Round 1 thus also uses a
second direction (31 %), which IRMA, removing one direction per round,
reaches only in a later round; ``directions_per_round=2`` removes both at
once.

No round takes over the prototypes of an earlier one: each starts again
at the class means and trains its own. In rounds 1 to 4 a prototype ends
0.25 to 1.35 away from the mean it started at (standardised units). What a
round adds is a new direction to look at the classes along.

How far to trust the later rounds
---------------------------------

All 25 rounds stay above chance; the last one still has p = 0.0003. The
rounds end only because 25 directions fill all 25 segments. That many
rounds have two causes:

* Neighbouring segments carry nearly the same information. When one
  combination of them is blocked, another combination of the same stretch
  of time still tells the classes apart.
* Each direction is estimated from 200 series. The part of the class
  information that an estimated direction misses stays in the data, and a
  later round finds it with a weak but significant accuracy.

Read the first rounds as findings. For the later ones, look at the
standard deviations of their relevances, and end the rounds at an accuracy
that matters for the question. With ``min_accuracy=0.85`` the rounds stop
at the first round at or below 0.85, round 3, and IRMA keeps rounds 1
and 2.

The classifier that combines the rounds
---------------------------------------

``model.predict`` uses one metric made of all kept directions, each
weighted by how far its round is above chance, with prototypes trained for
that metric. The block of the figure below the rounds shows it in the
same panels as a round. Its balanced accuracy is 0.70
(``combined_accuracy_``), less than round 1 alone (0.89): with all 25
rounds above chance, every direction gets a weight between 1 % and 6 %,
and the many weak directions dilute the strong ones. Its relevance is
nearly the same for every segment. With ``min_accuracy=0.85`` it combines
rounds 1 and 2 only and reaches 0.84.

IRMA is a tool for analysis. For classifying these data,
:class:`SoftDTWRSLVQ` in :doc:`time_series` is the better choice.

What a fixed time step cannot see
---------------------------------

No round tells class 3 from class 4 apart. Both rise somewhere between
steps 47 and 118; class 3 then carries a short ripple that class 4 lacks,
and where the ripple falls varies from series to series (in half of them
between steps 170 and 202). Averaged at fixed times, such a ripple cancels
out: the mean curves of the two classes differ by at most 0.08. A model
that aligns the series, such as :class:`SoftDTWRSLVQ`, sees it. When IRMA
finds no direction for a pair of classes, check whether their difference
shifts in time before concluding that the series carry no information
about it.

The class mean is affected in the same way: it smooths the ripple of
class 3 away. With ``n_prototypes_per_class=3`` the prototypes start from
single series of the class, and the accuracy of round 1, averaged over
four random seeds, rises from 0.88 to 0.95. The prototypes then follow
single series and are harder to read.

Next steps
----------

* :doc:`all_relevant_features` runs IRMA on the wine measurements, where
  every feature has a fixed meaning.
* :ref:`irma` in the user guide has the method, ``min_accuracy``,
  ``directions_per_round`` and ``initial_directions``.
* :doc:`/user_guide/time_series` describes the soft-DTW models.
* ``irma_timeseries`` in ``sphinx-docs/_scripts/make_figures.py`` draws
  the figure above.
