# IRMA benchmark

Two questions: does the implementation reproduce the published method, and
is the classifier built from the directions better than a `GMLVQ`?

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
| heart-statlog | 2 | 0.822 | 0.838 | 0.828 | 0.822 |
| ionosphere | 2 | 0.726 | 0.825 | 0.816 | 0.804 |
| parkinsons | 2 | 0.690 | 0.769 | 0.763 | 0.754 |
| qsar-biodeg | 2 | 0.698 | 0.845 | 0.815 | 0.812 |
| sonar | 2 | 0.721 | 0.726 | 0.757 | 0.749 |
| steel-plates-fault | 2 | 0.518 | 1.000 | 0.949 | 0.911 |
| wdbc | 2 | 0.901 | 0.956 | 0.941 | 0.940 |
| iris | 3 | 0.883 | 0.963 | 0.953 | 0.883 |
| seeds | 3 | 0.921 | 0.962 | 0.914 | 0.924 |
| wine | 3 | 0.974 | 0.990 | 0.979 | 0.974 |
| vehicle | 4 | 0.664 | 0.763 | 0.704 | 0.693 |
| breast-tissue | 6 | 0.375 | 0.359 | 0.287 | 0.257 |
| segment | 7 | 0.860 | 0.915 | 0.879 | 0.877 |
| mfeat-zernike | 10 | 0.745 | 0.803 | 0.736 | 0.729 |
| **Mean, two classes** | | 0.689 | 0.801 | 0.797 | 0.790 |
| **Mean, more than two** | | 0.775 | 0.822 | 0.779 | 0.763 |
| **Mean, all** | | 0.727 | 0.810 | 0.789 | 0.778 |

Against GMLVQ (two-sided Wilcoxon signed-rank test over datasets):

| | Better / worse | Mean difference | p |
|---|---|---|---|
| IRMA, two classes | 3 / 6 | -0.004 | 0.496 |
| IRMA, more than two | 0 / 7 | -0.044 | 0.016 |
| IRMA, all | 3 / 13 | -0.021 | 0.016 |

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

## Running it

```bash
python benchmarks/irma/subspace.py wdbc
python benchmarks/irma/subspace.py segment
python benchmarks/irma/compare.py --out results.jsonl
python benchmarks/irma/compare.py --summary results.jsonl
```
