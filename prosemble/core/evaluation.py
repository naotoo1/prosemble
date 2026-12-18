"""
Statistics for comparing classifiers over several datasets.

A score table holds one row per dataset and one column per method (for
example the mean accuracy over cross-validation folds). The functions
here follow the protocol of Demšar (2006): rank the methods on each
dataset, test with the Friedman test whether the mean ranks differ,
compare all methods with the Nemenyi critical difference, and compare
one method with each of the others by Wilcoxon signed-rank tests with
Holm's correction for multiple testing.

They also provide two measures of the probabilities a classifier
returns: the expected calibration error and the accuracy when the
classifier may abstain on its least confident samples.

For a single classifier, :func:`confusion_matrix` counts the predictions
per class for labels of any kind and derives recall, precision, F1,
accuracy and balanced accuracy from the counts; :func:`evaluate` does the
same for a fitted model and a dataset.

For two classifiers on one dataset, :func:`corrected_resampled_ttest`
compares their scores over the splits of a cross-validation and accounts
for the overlap of the training sets.

References
----------
.. [1] Demšar, J. (2006). Statistical Comparisons of Classifiers over
       Multiple Data Sets. Journal of Machine Learning Research, 7, 1-30.
.. [2] Holm, S. (1979). A Simple Sequentially Rejective Multiple Test
       Procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
.. [3] Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
       error. Machine Learning, 52, 239-281.
"""

from typing import NamedTuple

import numpy as np
from scipy import stats


class FriedmanResult(NamedTuple):
    """Friedman test of equal mean ranks.

    Attributes
    ----------
    statistic : float
        Friedman's chi-squared statistic.
    p_value : float
        p-value of the chi-squared approximation.
    iman_davenport : float
        Iman and Davenport's F statistic, a less conservative version.
    iman_davenport_p_value : float
        p-value of the F statistic.
    mean_ranks : ndarray of shape (n_methods,)
        Mean rank of each method; rank 1 is the best.
    """

    statistic: float
    p_value: float
    iman_davenport: float
    iman_davenport_p_value: float
    mean_ranks: np.ndarray


class PairwiseResult(NamedTuple):
    """Wilcoxon signed-rank test of one method against another.

    Attributes
    ----------
    method : int
        Column of the method compared with the reference.
    mean_difference : float
        Mean of reference score minus method score over the datasets.
    wins, ties, losses : int
        Datasets on which the reference scores higher, equal, lower.
    p_value : float
        Two-sided p-value of the Wilcoxon signed-rank test.
    holm_p_value : float
        p-value adjusted by Holm's procedure over all comparisons.
    """

    method: int
    mean_difference: float
    wins: int
    ties: int
    losses: int
    p_value: float
    holm_p_value: float


def _table(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 2 or scores.shape[1] < 2:
        raise ValueError("scores must have shape (n_datasets >= 2, n_methods >= 2)")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    return scores


def rank_methods(scores, higher_is_better=True):
    """Rank the methods on each dataset; tied methods share the mean rank.

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_methods)
    higher_is_better : bool
        True for accuracy-like scores, False for losses.

    Returns
    -------
    ranks : ndarray of shape (n_datasets, n_methods)
        Rank 1 is the best method on that dataset.
    """
    scores = _table(scores)
    oriented = -scores if higher_is_better else scores
    return np.apply_along_axis(stats.rankdata, 1, oriented)


def friedman_test(scores, higher_is_better=True):
    """Friedman test that all methods have the same mean rank.

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_methods)
    higher_is_better : bool

    Returns
    -------
    FriedmanResult
    """
    ranks = rank_methods(scores, higher_is_better)
    n, k = ranks.shape
    mean_ranks = ranks.mean(axis=0)
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(mean_ranks ** 2) - k * (k + 1) ** 2 / 4.0)
    p_chi2 = float(stats.chi2.sf(chi2, k - 1))
    if chi2 >= n * (k - 1):
        f_stat, p_f = np.inf, 0.0
    else:
        f_stat = (n - 1) * chi2 / (n * (k - 1) - chi2)
        p_f = float(stats.f.sf(f_stat, k - 1, (k - 1) * (n - 1)))
    return FriedmanResult(float(chi2), p_chi2, float(f_stat), p_f, mean_ranks)


def nemenyi_critical_difference(n_methods, n_datasets, alpha=0.05):
    """Smallest difference of mean ranks that the Nemenyi test calls significant.

    .. math::

        CD = q_\\alpha \\sqrt{\\frac{k (k + 1)}{6 N}},

    with :math:`q_\\alpha` the studentized range quantile divided by
    :math:`\\sqrt 2`.

    Parameters
    ----------
    n_methods : int
    n_datasets : int
    alpha : float

    Returns
    -------
    cd : float
    """
    if n_methods < 2 or n_datasets < 1:
        raise ValueError("need at least two methods and one dataset")
    q = stats.studentized_range.ppf(1.0 - alpha, n_methods, np.inf) / np.sqrt(2.0)
    return float(q * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets)))


def holm_correction(p_values):
    """Holm's step-down adjustment of a family of p-values.

    Parameters
    ----------
    p_values : array-like of shape (m,)

    Returns
    -------
    adjusted : ndarray of shape (m,)
        Reject hypothesis ``i`` at level alpha when ``adjusted[i] <= alpha``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (m - position) * p[index]))
        adjusted[index] = running
    return adjusted


def compare_to_reference(scores, reference, higher_is_better=True):
    """Wilcoxon signed-rank tests of one method against each of the others.

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_methods)
    reference : int
        Column of the method compared with all others.
    higher_is_better : bool

    Returns
    -------
    results : list of PairwiseResult
        One per other method, in column order. ``mean_difference`` and
        wins are oriented so that positive means the reference is better.
    """
    scores = _table(scores)
    sign = 1.0 if higher_is_better else -1.0
    reference = range(scores.shape[1])[reference]      # -1 is the last column
    others = [j for j in range(scores.shape[1]) if j != reference]
    rows = []
    for j in others:
        diff = sign * (scores[:, reference] - scores[:, j])
        if np.all(diff == 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(diff, zero_method='pratt', alternative='two-sided').pvalue)
        rows.append((j, float(diff.mean()), int(np.sum(diff > 0)), int(np.sum(diff == 0)),
                     int(np.sum(diff < 0)), p))
    adjusted = holm_correction([r[5] for r in rows])
    return [PairwiseResult(*r, float(a)) for r, a in zip(rows, adjusted)]


def expected_calibration_error(proba, y, n_bins=10):
    """Expected calibration error of the top-class probability.

    Samples are binned by the probability of the predicted class; the
    error is the bin-size-weighted mean absolute difference between the
    accuracy and the mean probability of each bin.

    Parameters
    ----------
    proba : array-like of shape (n_samples, n_classes)
    y : array-like of shape (n_samples,)
        Column indices of the true classes.
    n_bins : int

    Returns
    -------
    ece : float
    """
    proba = np.asarray(proba, dtype=np.float64)
    y = np.asarray(y)
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(np.float64)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        inside = bins == b
        if np.any(inside):
            ece += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(ece)


def selective_accuracy(proba, y, coverage):
    """Accuracy on the ``coverage`` fraction of samples with the highest confidence.

    Parameters
    ----------
    proba : array-like of shape (n_samples, n_classes)
    y : array-like of shape (n_samples,)
        Column indices of the true classes.
    coverage : float
        Fraction in (0, 1] of samples kept; the others are abstained on.

    Returns
    -------
    accuracy : float
    """
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage!r}")
    proba = np.asarray(proba, dtype=np.float64)
    y = np.asarray(y)
    kept = max(1, int(round(coverage * len(y))))
    order = np.argsort(-proba.max(axis=1), kind='stable')[:kept]
    return float(np.mean(proba[order].argmax(axis=1) == y[order]))


def _rate(numerator, denominator):
    """numerator / denominator, NaN where the denominator is zero."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


class ConfusionMatrix(NamedTuple):
    """Counts of predicted against true classes, and the scores they give.

    Attributes
    ----------
    matrix : ndarray of shape (n_classes, n_classes), int64
        ``matrix[i, j]`` is the number of samples of true class
        ``labels[i]`` that were predicted as ``labels[j]``.
    labels : ndarray of shape (n_classes,)
        The class labels, in the order of the rows and columns.
    class_names : tuple of str
        A name for each class, used by the plot.

    Notes
    -----
    A score that would divide by zero is NaN, not 0: the recall of a class
    without samples and the precision of a class that was never predicted
    are undefined. ``balanced_accuracy`` is the mean recall over the classes
    that have samples.
    """
    matrix: np.ndarray
    labels: np.ndarray
    class_names: tuple

    @property
    def n(self):
        """Number of samples."""
        return int(self.matrix.sum())

    @property
    def support(self):
        """Number of samples of each true class."""
        return self.matrix.sum(axis=1)

    @property
    def predicted(self):
        """Number of samples predicted as each class."""
        return self.matrix.sum(axis=0)

    @property
    def normalized(self):
        """The matrix with every row divided by its sum.

        Row ``i`` holds the shares of true class ``i`` over the predicted
        classes; its diagonal entry is the recall. A class without samples
        gives a row of NaN.
        """
        return _rate(self.matrix, self.support[:, None] * np.ones_like(self.matrix))

    @property
    def recall(self):
        """Share of each true class that was predicted correctly."""
        return _rate(np.diag(self.matrix), self.support)

    @property
    def precision(self):
        """Share of the predictions of each class that were correct."""
        return _rate(np.diag(self.matrix), self.predicted)

    @property
    def f1(self):
        """Harmonic mean of precision and recall of each class.

        Computed as ``2 TP / (2 TP + FP + FN)``; NaN for a class that has
        no samples and was never predicted.
        """
        return _rate(2 * np.diag(self.matrix), self.support + self.predicted)

    @property
    def accuracy(self):
        """Share of all samples that were predicted correctly."""
        return float(np.trace(self.matrix) / self.matrix.sum())

    @property
    def balanced_accuracy(self):
        """Mean recall over the classes that have samples."""
        return float(np.nanmean(self.recall))

    def summary(self):
        """Accuracy, balanced accuracy and number of samples as a dict."""
        return {'accuracy': self.accuracy,
                'balanced_accuracy': self.balanced_accuracy,
                'n': self.n}


def _label_array(values, name):
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {values.shape}")
    if values.dtype.kind == 'f' and not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return values


def _is_text(values):
    return values.dtype.kind in 'USO'


def _same_kind(y_true, y_pred):
    if _is_text(y_true) != _is_text(y_pred):
        raise ValueError(
            "the true and the predicted labels must be of the same kind, got "
            f"{y_true.dtype} and {y_pred.dtype}")


def confusion_matrix(y_true, y_pred, *, labels=None, class_names=None):
    """Count the predictions per true class.

    The labels may be of any kind (integers that do not start at 0,
    strings, -1 and 1): the classes are found from the data.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels.
    y_pred : array-like of shape (n_samples,)
        Predicted labels.
    labels : array-like, optional
        The classes, in the order wanted for the rows and columns. By
        default the sorted labels that occur in ``y_true`` or ``y_pred``.
        Pass it to include a class without samples, or to fix the
        order. A label in the data that is not in ``labels`` is an error.
    class_names : sequence of str, optional
        A name for each class in the order of ``labels``. By default the
        labels as strings.

    Returns
    -------
    ConfusionMatrix
        With ``matrix``, ``normalized``, ``recall``, ``precision``, ``f1``,
        ``support``, ``accuracy`` and ``balanced_accuracy``.

    Examples
    --------
    >>> cm = confusion_matrix(['cat', 'cat', 'dog', 'dog'], ['cat', 'dog', 'dog', 'dog'])
    >>> cm.matrix
    array([[1, 1],
           [0, 2]])
    >>> cm.recall
    array([0.5, 1. ])
    >>> cm.accuracy, cm.balanced_accuracy
    (0.75, 0.75)
    """
    y_true = _label_array(y_true, 'y_true')
    y_pred = _label_array(y_pred, 'y_pred')
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {len(y_true)} and {len(y_pred)}")
    if y_true.size == 0:
        raise ValueError("y_true is empty")
    _same_kind(y_true, y_pred)

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    else:
        labels = _label_array(labels, 'labels')
        if len(np.unique(labels)) != len(labels):
            raise ValueError("labels must not contain a class twice")
        if len(labels) == 0:
            raise ValueError("labels is empty")
    k = len(labels)

    order = np.argsort(labels, kind='stable')
    ordered = labels[order]

    def positions(values, name):
        at = np.minimum(np.searchsorted(ordered, values), k - 1)
        unknown = ordered[at] != values
        if np.any(unknown):
            raise ValueError(
                f"{name} contains labels that are not in labels: "
                f"{np.unique(values[unknown]).tolist()[:10]}")
        return order[at]

    cell = positions(y_true, 'y_true') * k + positions(y_pred, 'y_pred')
    matrix = np.bincount(cell, minlength=k * k).reshape(k, k).astype(np.int64)

    if class_names is None:
        class_names = tuple(str(label) for label in labels.tolist())
    else:
        class_names = tuple(str(name) for name in class_names)
        if len(class_names) != k:
            raise ValueError(f"class_names must have {k} entries, got {len(class_names)}")
    return ConfusionMatrix(matrix, labels, class_names)


def evaluate(model, X, y, *, class_names=None):
    """Confusion matrix and scores of a fitted classifier on a dataset.

    Predicts ``X`` with the model and compares with ``y``. The classes are
    those the model was fitted on (``model.classes_``, when it has them)
    together with any other label in ``y`` or the predictions, so a class
    that is absent from this dataset still gets its row and column.

    Parameters
    ----------
    model : fitted classifier
        Anything with ``predict``, also a :class:`Pipeline`.
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
        True labels.
    class_names : sequence of str, optional
        A name for each class, in sorted order of the labels.

    Returns
    -------
    ConfusionMatrix

    Examples
    --------
    >>> result = evaluate(model, X_test, y_test)
    >>> result.summary()        # the overall scores and the sample count
    >>> result.recall           # one value per class
    >>> result.matrix           # counts, rows: true class
    """
    y = _label_array(y, 'y')
    predicted = _label_array(model.predict(X), 'the predictions')
    _same_kind(y, predicted)
    seen = [y, predicted]
    known = getattr(model, 'classes_', None)
    if known is not None:
        known = np.asarray(known).ravel()
        if _is_text(known) == _is_text(y):
            seen.append(known)
    labels = np.unique(np.concatenate(seen))
    return confusion_matrix(y, predicted, labels=labels, class_names=class_names)


class ResampledTTestResult(NamedTuple):
    """Corrected resampled t-test of two classifiers on one dataset.

    Attributes
    ----------
    mean_difference : float
        Mean of the score of the first minus the second over the splits.
    std_error : float
        Standard error of that mean, with the correction for overlapping
        training sets.
    statistic : float
        ``mean_difference / std_error``.
    df : int
        Degrees of freedom, the number of splits minus one.
    p_value : float
        Two-sided p-value from the t distribution.
    """
    mean_difference: float
    std_error: float
    statistic: float
    df: int
    p_value: float


def corrected_resampled_ttest(scores_a, scores_b, n_train, n_test):
    """Compare two classifiers by their scores on the same train/test splits.

    The splits of a cross-validation share most of their training samples,
    so the differences between two classifiers are not independent from
    split to split. The ordinary paired t-test treats them as independent
    and reports a difference far too often when there is none. Nadeau and
    Bengio [1]_ replace the factor ``1 / J`` in the variance of the mean by
    ``1 / J + n_test / n_train``:

    .. math::

        t = \\frac{\\bar d}{\\sqrt{\\left(\\frac{1}{J} +
            \\frac{n_{test}}{n_{train}}\\right) \\hat\\sigma^2}}

    with :math:`\\bar d` and :math:`\\hat\\sigma^2` the mean and the
    sample variance of the ``J`` differences, and ``J - 1`` degrees of
    freedom.

    Parameters
    ----------
    scores_a, scores_b : array-like of shape (n_splits,)
        Scores of the two classifiers; entry ``j`` of both must come from
        the same split.
    n_train, n_test : float
        Number of training and of test samples of a split (the mean, if the
        splits differ by a sample).

    Returns
    -------
    ResampledTTestResult

    Notes
    -----
    The test is for one dataset. With several seeds per split, average the
    scores over the seeds first: seeds do not add splits. To compare
    classifiers over several datasets use :func:`friedman_test` and
    :func:`compare_to_reference`.

    When all differences are equal the variance is zero: the result is then
    a statistic of 0 and a p-value of 1 for a difference of zero, and an
    infinite statistic with a p-value of 0 otherwise.

    References
    ----------
    .. [1] Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
           error. Machine Learning, 52, 239-281.

    Examples
    --------
    >>> a = [0.95, 0.93, 0.96, 0.94, 0.95]      # five folds, 80 / 20 samples
    >>> b = [0.93, 0.92, 0.95, 0.94, 0.92]
    >>> result = corrected_resampled_ttest(a, b, n_train=80, n_test=20)
    >>> round(result.statistic, 3), round(result.p_value, 3)
    (1.83, 0.141)
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            f"the two score arrays must be one-dimensional and of equal length, "
            f"got shapes {a.shape} and {b.shape}")
    if a.size < 2:
        raise ValueError("at least two splits are needed")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("the scores contain NaN or infinite values")
    if not (n_train > 0 and n_test > 0):
        raise ValueError(f"n_train and n_test must be positive, got {n_train!r} and {n_test!r}")

    difference = a - b
    splits = difference.size
    mean = float(difference.mean())
    variance = float(difference.var(ddof=1))
    std_error = float(np.sqrt((1.0 / splits + n_test / n_train) * variance))
    if std_error == 0.0:
        statistic = 0.0 if mean == 0.0 else float(np.copysign(np.inf, mean))
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        statistic = mean / std_error
        p_value = float(2.0 * stats.t.sf(abs(statistic), splits - 1))
    return ResampledTTestResult(mean, std_error, statistic, splits - 1, p_value)
