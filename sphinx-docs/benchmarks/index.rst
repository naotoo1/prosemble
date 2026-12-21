Benchmarks
==========

.. currentmodule:: prosemble.models

The repository holds the code of three benchmarks that compare prototype
models with standard methods, each under a fixed protocol:

* ``benchmarks/classification``: tabular classification on OpenML
  datasets, with logistic regression, k-nearest neighbours, an RBF SVM,
  a random forest and gradient boosting as baselines;
* ``benchmarks/time_series``: univariate and multivariate time-series
  classification on the UCR and UEA archives, and one-class detection of
  series;
* ``benchmarks/irma``: :class:`IRMA` against the published results of
  the method, and against :class:`GMLVQ`, also on test data with noisy,
  missing or corrupted features.

This page shows no results. A result holds for the datasets, the settings
and the version of the code it was obtained with, and changes when any of
them changes, so a table here would only stand for one run. Run the
benchmarks with the version you use, or compare the models on your own
data, as described below.

How results are compared
------------------------

Every method is run on every dataset, and a dataset's score is one
observation. Methods are ranked on each dataset (rank 1 is best) and the
Friedman test checks whether the mean ranks differ at all. A reference
method is then compared with each other method by a two-sided Wilcoxon
signed-rank test over the datasets, with Holm's correction for the number
of comparisons. Wins, ties and losses count the datasets on which the
reference is better, equal or worse. Demšar (2006) explains why these
tests suit a comparison over several datasets. The statistics are in
:mod:`prosemble.core.evaluation`, and :doc:`/user_guide/model_selection`
shows how to run the same comparison on your own datasets.

Running the benchmarks
----------------------

In a clone of the repository:

.. code-block:: bash

   python benchmarks/classification/run.py --out results.jsonl
   python benchmarks/classification/report.py results.jsonl \
       --reference DKLMRSLVQ > RESULTS.md

   python benchmarks/time_series/run.py --out ts_results.jsonl
   python benchmarks/time_series/run.py --summary ts_results.jsonl

Runs are resumable and can be split into shards that run in parallel. The
README of each benchmark gives its datasets, baselines and settings, and
its other scripts.

.. rubric:: References

* Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple
  Data Sets. *Journal of Machine Learning Research*, 7, 1–30.
* Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure.
  *Scandinavian Journal of Statistics*, 6(2), 65–70.
