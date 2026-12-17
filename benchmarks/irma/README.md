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
| climate-model-crashes | 2 | 0.500 | 0.532 | 0.582 | 0.642 |
| diabetes | 2 | 0.627 | 0.721 | 0.718 | 0.649 |
| heart-statlog | 2 | 0.822 | 0.838 | 0.831 | 0.827 |
| ionosphere | 2 | 0.726 | 0.825 | 0.809 | 0.811 |
| parkinsons | 2 | 0.690 | 0.769 | 0.758 | 0.756 |
| qsar-biodeg | 2 | 0.698 | 0.845 | 0.812 | 0.808 |
| sonar | 2 | 0.721 | 0.726 | 0.757 | 0.752 |
| steel-plates-fault | 2 | 0.518 | 1.000 | 0.948 | 0.903 |
| wdbc | 2 | 0.901 | 0.956 | 0.941 | 0.940 |
| iris | 3 | 0.883 | 0.963 | 0.953 | 0.883 |
| seeds | 3 | 0.921 | 0.962 | 0.912 | 0.924 |
| wine | 3 | 0.974 | 0.990 | 0.979 | 0.974 |
| vehicle | 4 | 0.664 | 0.763 | 0.732 | 0.708 |
| breast-tissue | 6 | 0.375 | 0.359 | 0.336 | 0.354 |
| segment | 7 | 0.860 | 0.915 | 0.886 | 0.884 |
| mfeat-zernike | 10 | 0.745 | 0.803 | 0.736 | 0.729 |
| **Mean, two classes** | | 0.689 | 0.801 | 0.795 | 0.787 |
| **Mean, more than two** | | 0.775 | 0.822 | 0.791 | 0.780 |
| **Mean, all** | | 0.727 | 0.810 | 0.793 | 0.784 |

Against GMLVQ (two-sided Wilcoxon signed-rank test over datasets):

| | Better / worse | Mean difference | p |
|---|---|---|---|
| IRMA, two classes | 2 / 7 | -0.006 | 0.359 |
| IRMA, more than two | 0 / 7 | -0.032 | 0.016 |
| IRMA, all | 2 / 14 | -0.017 | 0.021 |

**Use GMLVQ to classify and IRMA to understand the data.** The directions
after the first are mostly redundant: they show which other features carry
class information, but add little that the classifier does not have.

Two variants for more than two classes did not help: keeping all directions
that hold 95 % of a round's trace instead of one (mean 0.785 against 0.791
over the 7 datasets), and learning the weights of the directions with a
`GRLVQ` on the projected data (0.757).

## Running it

```bash
python benchmarks/irma/subspace.py wdbc
python benchmarks/irma/subspace.py segment
python benchmarks/irma/compare.py --out results.jsonl
python benchmarks/irma/compare.py --summary results.jsonl
```
