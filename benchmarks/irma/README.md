# IRMA benchmark

> The results below were recorded on 2026-12-17 and 2026-12-18 with the code
> after version 2.5.0 (commits 79caba2 to 0367d47). A result holds for the
> datasets, settings and code it was obtained with; changes made since (see
> the changelog) can alter it. Run the benchmark again for the version you
> use.

Three questions: does the implementation reproduce the published method, is
the classifier built from the directions better than a `GMLVQ`, and does it
lose less when features are damaged at test time?

## 1. Reproduction of the paper

`subspace.py` follows Table 1 of Lövdal & Biehl (2024), *Iterated Relevance
Matrix Analysis (IRMA) for the identification of class-discriminative
subspaces*, Neurocomputing 577, 127367: GLVQ in the original space, in the
subspace of one GMLVQ (99 % of the trace) and in the IRMA subspace; balanced
accuracy, mean over 30 stratified 50/50 splits; 50 iterations per round. Each
cell is *this implementation / paper*.

| Data | Prototypes per class | Original | GMLVQ | IRMA | IRMA dimensions |
|---|---|---|---|---|---|
| Breast cancer (WDBC) | 1 | 0.902 / 0.900 | 0.958 / 0.956 | 0.960 / 0.958 | 2 / 1 |
| | 2 | 0.910 / 0.913 | 0.961 / 0.963 | 0.966 / 0.964 | 2 / 2 |
| | 3 | 0.916 / 0.921 | 0.961 / 0.962 | 0.967 / 0.965 | 2 / 2 |
| Segmentation | 1 | 0.856 / 0.856 | 0.891 / 0.877 | 0.885 / 0.870 | 8 / 7 |
| | 2 | 0.862 / 0.871 | 0.903 / 0.879 | 0.897 / 0.889 | 8 / 7 |
| | 3 | 0.866 / 0.878 | 0.915 / 0.894 | 0.908 / 0.898 | 8 / 6 |

As in the paper, the number of IRMA dimensions is the best one on the test
data, so the IRMA column is slightly optimistic.

The accuracy of the rounds depends on how long each one is trained. A
direction starts near the difference of the class means and turns towards
the discriminant that accounts for correlated features. Removing the former
removes most class information at once; removing the latter leaves the
redundant features informative. On WDBC the accuracies fall faster with 25
iterations per round than with 500.

## 2. The classifier

`compare.py`: repeated stratified 5-fold cross-validation (2 repeats) on 16
OpenML datasets, balanced accuracy, 1 prototype per class, features
standardised on the training folds, settings fixed and not tuned. `IRMA` is
`IRMA.predict` (directions weighted by accuracy above chance); `IRMA subspace
+ GLVQ` trains a GLVQ on `IRMA.transform` (all directions equal).

| Dataset | Classes | GLVQ | GMLVQ | IRMA | IRMA subspace + GLVQ |
|---|---|---|---|---|---|
| climate-model-crashes | 2 | 0.500 | 0.532 | 0.582 | 0.646 |
| diabetes | 2 | 0.627 | 0.721 | 0.722 | 0.670 |
| heart-statlog | 2 | 0.822 | 0.838 | 0.827 | 0.819 |
| ionosphere | 2 | 0.726 | 0.825 | 0.806 | 0.806 |
| parkinsons | 2 | 0.690 | 0.769 | 0.763 | 0.754 |
| qsar-biodeg | 2 | 0.698 | 0.845 | 0.815 | 0.812 |
| sonar | 2 | 0.721 | 0.726 | 0.757 | 0.749 |
| steel-plates-fault | 2 | 0.518 | 1.000 | 0.949 | 0.911 |
| wdbc | 2 | 0.901 | 0.956 | 0.941 | 0.940 |
| iris | 3 | 0.883 | 0.963 | 0.953 | 0.883 |
| seeds | 3 | 0.921 | 0.962 | 0.914 | 0.924 |
| wine | 3 | 0.974 | 0.990 | 0.979 | 0.969 |
| vehicle | 4 | 0.664 | 0.763 | 0.732 | 0.708 |
| breast-tissue | 6 | 0.375 | 0.359 | 0.314 | 0.324 |
| segment | 7 | 0.860 | 0.915 | 0.885 | 0.883 |
| mfeat-zernike | 10 | 0.745 | 0.804 | 0.731 | 0.736 |
| **Mean, two classes** | | 0.689 | 0.801 | 0.796 | 0.790 |
| **Mean, more than two** | | 0.775 | 0.822 | 0.787 | 0.775 |
| **Mean, all** | | 0.727 | 0.811 | 0.792 | 0.783 |

Against GMLVQ (two-sided Wilcoxon signed-rank test over datasets):

| | Better / worse | Mean difference | p |
|---|---|---|---|
| IRMA, two classes | 3 / 6 | -0.006 | 0.496 |
| IRMA, more than two | 0 / 7 | -0.035 | 0.016 |
| IRMA, all | 3 / 13 | -0.019 | 0.025 |

**Use GMLVQ to classify and IRMA to understand the data.** The directions
after the first are mostly redundant: they show which other features carry
class information, but add little that the classifier does not have.

Two variants for more than two classes did not help when they were tried
(with an earlier, less strict stopping test, under which IRMA had 0.791 on
the 7 datasets): keeping all directions that hold 95 % of a round's trace
instead of one (0.785), and learning the weights of the directions with a
`GRLVQ` on the projected data (0.757).

## 3. The stopping test and the relevances

**False alarms.** Data without any relation to the labels, whole procedure,
`alpha = 0.05`, share of data sets in which round 1 was called significant:

| Samples | Features | Classes | Data sets | Share |
|---|---|---|---|---|
| 60 | 5 | 2 | 1000 | 0.030 |
| 60 | 30 | 2 | 1000 | 0.028 |
| 200 (25 % / 75 %) | 5 | 2 | 1000 | 0.027 |
| 600 | 10 | 2 | 600 | 0.020 |
| 150 | 5 | 3 | 1000 | 0.013 |

The same with random directions blocked from the first round
(`initial_directions`), 1000 data sets each: 0.039 (60 samples, 5 features, 1
direction blocked), 0.035 (the same, 3 blocked), 0.034 (200 samples, 30
features, 5 blocked) and 0.011 (150 samples, 3 classes, 5 features, 2
blocked).

With one true direction and isotropic noise (300 samples, 400 data sets) a
second round was kept in 0.018 of the cases. Without the correction for
overlapping training sets the test rejected about twice as often as `alpha`.

**Stability.** Rank correlation between the relevances on all data and on 30
random 80 % subsets, mean per round:

| Data | Iterations per round | Round 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Breast cancer | 50 | 0.92 | 0.76 | 0.72 | 0.61 | 0.61 |
| | 100 | 0.81 | 0.81 | 0.64 | 0.51 | 0.41 |
| | 1000 | 0.77 | 0.78 | 0.73 | 0.70 | 0.56 |
| Wine | 50 | 0.97 | 0.66 | 0.65 | 0.60 | 0.35 |
| | 100 | 0.97 | 0.75 | 0.64 | 0.57 | 0.22 |
| | 1000 | 0.97 | 0.74 | 0.60 | 0.47 | 0.31 |

**Accuracy of the combined classifier.** `combined_accuracy_` against the
balanced accuracy of `predict` on data that was not used at all (3 x 5-fold):
breast cancer 0.956 / 0.957, wine 0.978 / 0.973, and with strong noise added
to the features 0.678 / 0.671 and 0.490 / 0.492.

The first rounds are reproducible, later ones less so. `IRMA` therefore
reports the standard deviation of every relevance over the folds.

## 4. Damaged features at test time

`robustness.py`: the datasets, folds and settings of section 2 (`IRMA` is
`IRMA.predict`). The models are trained on clean data and the test folds are
then damaged:

- *noise s*: Gaussian noise of standard deviation s on every standardised
  feature;
- *missing*: k features replaced by their training mean;
- *corrupted*: k features replaced by Gaussian noise of standard deviation 2.

The k features are *random* (the same for all models, 5 draws per fold) or
the model's *own top*: the k features it relies on most, by the diagonal of
its relevance matrix. For GLVQ, which weighs all features alike, own top is
random. Mean balanced accuracy over the 16 datasets; IRMA against GMLVQ by a
two-sided Wilcoxon signed-rank test over datasets, with the p-value as it is
and Holm-adjusted for the 12 rows.

| Test data | GLVQ | GMLVQ | IRMA | IRMA better / worse than GMLVQ | p | p, Holm |
|---|---|---|---|---|---|---|
| clean | 0.727 | 0.811 | 0.792 | 3 / 13 | 0.025 | 0.225 |
| noise 0.5 | 0.706 | 0.742 | 0.743 | 6 / 10 | 0.821 | 1.000 |
| noise 1.0 | 0.662 | 0.652 | 0.670 | 13 / 3 | 0.058 | 0.461 |
| noise 2.0 | 0.590 | 0.548 | 0.577 | 14 / 2 | 0.008 | 0.084 |
| 1 random missing | 0.720 | 0.783 | 0.777 | 5 / 11 | 0.298 | 1.000 |
| 3 random missing | 0.667 | 0.727 | 0.717 | 7 / 9 | 0.495 | 1.000 |
| 1 own top missing | 0.720 | 0.718 | 0.748 | 7 / 9 | 0.706 | 1.000 |
| 3 own top missing | 0.667 | 0.647 | 0.673 | 12 / 4 | 0.065 | 0.461 |
| 1 random corrupted | 0.690 | 0.748 | 0.743 | 5 / 11 | 0.348 | 1.000 |
| 3 random corrupted | 0.619 | 0.649 | 0.654 | 9 / 7 | 0.464 | 1.000 |
| 1 own top corrupted | 0.690 | 0.629 | 0.690 | 14 / 2 | 0.013 | 0.131 |
| 3 own top corrupted | 0.619 | 0.524 | 0.593 | 13 / 3 | 0.006 | 0.075 |

What the table supports:

- On clean data and under light damage GMLVQ is the most accurate.
- When the features a model relies on most are corrupted, or all features
  carry strong noise, IRMA loses less than GMLVQ: better on 13 or 14 of the
  16 datasets in each of these rows. GMLVQ puts most of its weight on few
  features; the combined metric of IRMA spreads it over those of all rounds.
- None of the differences is significant at 0.05 after the adjustment for
  12 rows (smallest adjusted p: 0.075). The rows are an indication, not a
  result.
- GLVQ is as robust as IRMA under strong noise (0.590 against 0.577). The
  robustness comes from spreading the weight, which GLVQ does completely, at
  the price of its lower accuracy on clean data. IRMA lies between the two.

## 5. The same code on another machine

Sections 2 and 4 are one run. Repeated on other machines with the same
code, GLVQ and GMLVQ changed on one dataset, by 0.001. IRMA was identical on
about half of the datasets and changed on the others, by up to 0.03 on a
single dataset (vehicle 0.704 and 0.732, breast-tissue 0.287, 0.298 and
0.314) and by less than 0.01 in the means of section 2. Processors differ in
the last digit of floating-point results, and IRMA takes decisions that can
turn on it: which eigenvector leads when two eigenvalues are close, and
whether a round is kept when its p-value is close to `alpha`. The conclusions
above did not change between the runs; single cells of the IRMA column should
not be read to more than two digits.

## Running it

```bash
python benchmarks/irma/subspace.py wdbc
python benchmarks/irma/subspace.py segment
python benchmarks/irma/compare.py --out results.jsonl
python benchmarks/irma/compare.py --summary results.jsonl
python benchmarks/irma/robustness.py --out damaged.jsonl
python benchmarks/irma/robustness.py --summary damaged.jsonl
```
