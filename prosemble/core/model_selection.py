"""Model selection: splitters, cross-validation, grid search, nested cross-validation, mutation validation.

The splitters decide which samples are held out: :class:`KFold`,
:class:`StratifiedKFold`, :class:`RepeatedKFold`,
:class:`RepeatedStratifiedKFold`, :class:`LeaveOneOut`, :class:`GroupKFold`
and :class:`TimeSeriesSplit`. :func:`cross_val_score`,
:func:`cross_val_predict`, :class:`GridSearchCV`,
:class:`RandomizedSearchCV` and :func:`nested_cross_val_score` take any of
them as ``cv``. :func:`mutation_validation_score` validates a classifier
without held-out samples, by training it a second time on labels of which
a share has been changed (:func:`mutate_labels`).

Models are fitted on JAX arrays; the indices of the folds are computed with
NumPy.
"""

import inspect
import itertools
import math
import random
import warnings
from typing import Callable, NamedTuple, Self

import jax.numpy as jnp
import numpy as np
import chex

from prosemble.core.utils import k_fold_split_jax, accuracy_score_jax, balanced_accuracy_score_jax
from prosemble.core.pipeline import NotFittedError
from prosemble.core.progress import inner_fits


def clone(estimator, **override_params):
    """Create a fresh (unfitted) copy of an estimator.

    Parameters
    ----------
    estimator : object
        Estimator with ``get_params()`` protocol.
    **override_params
        Parameters to override in the clone. A name that is not a
        parameter of the estimator is an error.

    Returns
    -------
    new_estimator : same type as estimator
        Fresh, unfitted instance.

    Examples
    --------
    >>> model = GLVQ(n_prototypes_per_class=2, lr=0.01)
    >>> model2 = clone(model, lr=0.05)
    """
    from prosemble.core.pipeline import Pipeline

    if isinstance(estimator, Pipeline):
        return _clone_pipeline(estimator, **override_params)

    if not hasattr(estimator, 'get_params'):
        raise TypeError(
            f"Cannot clone {type(estimator).__name__}: no get_params() method."
        )

    params = estimator.get_params(deep=False)
    unknown = sorted(set(override_params) - set(params))
    if unknown:
        raise ValueError(
            f"{unknown} are not parameters of {type(estimator).__name__}. "
            f"Valid parameters: {sorted(params)}")
    params.update(override_params)

    # Filter to params accepted by __init__ (including **kwargs)
    init_sig = inspect.signature(type(estimator).__init__)
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in init_sig.parameters.values()
    )

    if has_var_keyword:
        # Constructor accepts **kwargs, pass all params
        valid_params = {k: v for k, v in params.items() if k != 'self'}
    else:
        valid_params = {
            k: v for k, v in params.items()
            if k in init_sig.parameters and k != 'self'
        }

    return type(estimator)(**valid_params)


def _clone_pipeline(pipeline, **override_params):
    """Deep-clone a Pipeline, cloning each step's estimator."""
    from prosemble.core.pipeline import Pipeline

    new_steps = []
    for name, est in pipeline.steps:
        new_steps.append((name, clone(est)))
    new_pipe = Pipeline(new_steps)
    if override_params:
        new_pipe.set_params(**override_params)
    return new_pipe


def _is_supervised(estimator):
    """Check if estimator's fit() accepts y parameter."""
    sig = inspect.signature(estimator.fit)
    return 'y' in sig.parameters


def _neg_log_loss(estimator, X, y):
    """Mean of ln p, where p is the probability of the true class of a sample.

    The columns of ``predict_proba`` follow ``classes_``. A probability of 0
    counts as the machine epsilon of its data type.
    """
    name = type(estimator).__name__
    if not hasattr(estimator, 'predict_proba'):
        raise ValueError(f"scoring='neg_log_loss' needs predict_proba, which {name} has not")
    proba = np.asarray(estimator.predict_proba(X))
    final = estimator
    while hasattr(final, '_final_estimator'):       # a Pipeline
        final = final._final_estimator
    classes = getattr(final, 'classes_', None)
    if proba.ndim != 2 or classes is None or proba.shape[1] != len(classes):
        raise ValueError(
            "scoring='neg_log_loss' needs a classifier whose predict_proba returns one "
            f"column for each class of classes_; {type(final).__name__} does not")
    if not np.isfinite(proba).all():
        return float('nan')
    if proba.min() < 0 or not np.allclose(proba.sum(axis=1), 1, rtol=0, atol=1e-3):
        raise ValueError(
            f"scoring='neg_log_loss' needs probabilities that sum to 1 over the classes; those "
            f"of {type(final).__name__} do not")
    y, classes = np.asarray(y), np.asarray(classes)
    unknown = np.setdiff1d(y, classes)
    if unknown.size:
        raise ValueError(
            f"the training samples of a split hold no sample of class {unknown.tolist()}, so it "
            "has no probability: use cv=StratifiedKFold(...)")
    p = proba[np.arange(len(y)), np.argmax(y[:, None] == classes[None, :], axis=1)]
    return float(np.mean(np.log(np.clip(p, np.finfo(p.dtype).eps, 1).astype(np.float64))))


def _get_scorer(scoring):
    """Resolve scoring to a callable."""
    if isinstance(scoring, str):
        if scoring == 'accuracy':
            return accuracy_score_jax
        if scoring == 'balanced_accuracy':
            return balanced_accuracy_score_jax
        if scoring == 'neg_log_loss':
            return _neg_log_loss
    elif callable(scoring):
        return scoring
    raise ValueError(
        f"Unknown scoring '{scoring}'. Use 'accuracy', 'balanced_accuracy', "
        "'neg_log_loss' or a callable.")


# ---------------------------------------------------------------------------
# Splitters
# ---------------------------------------------------------------------------

def _n_samples(X):
    shape = getattr(X, 'shape', None)
    return int(shape[0]) if shape else len(X)


def _labels(y, n, name='y', needed_by=None):
    """Labels as a 1-D array of codes 0..K-1, with the number of classes."""
    if y is None:
        raise ValueError(f"{needed_by} needs {name}")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n:
        raise ValueError(f"{name} must have shape ({n},), got {y.shape}")
    values, codes = np.unique(y, return_inverse=True)
    return codes, len(values)


def _check_n_splits(n_splits, name='n_splits'):
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError(f"{name} must be an integer of at least 2, got {n_splits!r}")
    return int(n_splits)


def _fold_sizes(n, n_splits):
    """Sizes that differ by at most one."""
    sizes = np.full(n_splits, n // n_splits)
    sizes[:n % n_splits] += 1
    return sizes


class _Splitter:
    """A splitter yields pairs ``(train, test)`` of sorted index arrays."""

    uses_groups = False

    def split(self, X, y=None, groups=None):
        """Yield the indices of the training and of the test samples of each split.

        Parameters
        ----------
        X : array of shape (n_samples, ...)
            Only its number of samples is used.
        y : array of shape (n_samples,), optional
            Class labels, for the stratified splitters.
        groups : array of shape (n_samples,), optional
            Group of each sample, for :class:`GroupKFold`.

        Yields
        ------
        train, test : arrays of int
            Sorted indices.
        """
        n = _n_samples(X)
        for test in self._test_sets(n, y, groups):
            held_out = np.zeros(n, dtype=bool)
            held_out[test] = True
            yield np.flatnonzero(~held_out), np.flatnonzero(held_out)

    def __repr__(self):
        arguments = ', '.join(f'{k}={v!r}' for k, v in vars(self).items())
        return f'{type(self).__name__}({arguments})'


class KFold(_Splitter):
    """K-fold cross-validation.

    The samples are divided into ``n_splits`` folds whose sizes differ by at
    most one. Every fold is the test set once; the others are the training
    set. For classification prefer :class:`StratifiedKFold`.

    Parameters
    ----------
    n_splits : int, default=5
    shuffle : bool, default=True
        Shuffle the samples before dividing them. Without it the folds are
        consecutive blocks, which is wrong for data sorted by class.
    random_seed : int, default=42

    Examples
    --------
    >>> for train, test in KFold(5).split(X):
    ...     model.fit(X[train], y[train])
    """

    def __init__(self, n_splits=5, shuffle=True, random_seed=42):
        self.n_splits = _check_n_splits(n_splits)
        self.shuffle = shuffle
        self.random_seed = random_seed

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of splits."""
        return self.n_splits

    def _test_sets(self, n, y, groups):
        if self.n_splits > n:
            raise ValueError(f"n_splits = {self.n_splits} is more than the {n} samples")
        order = (np.random.default_rng(self.random_seed).permutation(n) if self.shuffle
                 else np.arange(n))
        start = 0
        for size in _fold_sizes(n, self.n_splits):
            yield order[start:start + size]
            start += size


class StratifiedKFold(_Splitter):
    """K-fold cross-validation that keeps the class proportions in every fold.

    In every fold the number of samples of a class differs by at most one
    from that in any other fold, and so do the sizes of the folds. Use it
    for classification, above all with few samples or classes of unequal
    size, where a plain K-fold can leave a fold with almost no sample of a
    class.

    Parameters
    ----------
    n_splits : int, default=5
        At most the size of the largest class. A class with fewer samples
        than ``n_splits`` is missing from some test sets, which gives a
        warning.
    shuffle : bool, default=True
        Shuffle the samples of each class before dividing them.
    random_seed : int, default=42

    Examples
    --------
    >>> scores = cross_val_score(GLVQ(), X, y, cv=StratifiedKFold(5))
    """

    def __init__(self, n_splits=5, shuffle=True, random_seed=42):
        self.n_splits = _check_n_splits(n_splits)
        self.shuffle = shuffle
        self.random_seed = random_seed

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of splits."""
        return self.n_splits

    def _test_sets(self, n, y, groups):
        codes, n_classes = _labels(y, n, needed_by='StratifiedKFold')
        counts = np.bincount(codes, minlength=n_classes)
        if self.n_splits > counts.max():
            raise ValueError(f"n_splits = {self.n_splits} is more than the samples of "
                             f"the largest class ({counts.max()})")
        if self.n_splits > counts.min():
            warnings.warn(
                f"The smallest class has {counts.min()} samples, fewer than n_splits = "
                f"{self.n_splits}: some test sets will not contain it.",
                UserWarning, stacklevel=3)
        rng = np.random.default_rng(self.random_seed)
        members = [np.flatnonzero(codes == c) for c in range(n_classes)]
        if self.shuffle:
            members = [rng.permutation(m) for m in members]
        # Class after class, the samples are dealt to the folds in turn. A
        # class then has floor or ceil of (its size / n_splits) samples in
        # every fold, and so has the whole set.
        by_class = np.concatenate(members)
        fold = np.arange(n) % self.n_splits
        for f in range(self.n_splits):
            yield by_class[fold == f]


class _Repeated(_Splitter):
    _single = None

    def __init__(self, n_splits=5, n_repeats=10, random_seed=42):
        self.n_splits = _check_n_splits(n_splits)
        if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
            raise ValueError(f"n_repeats must be a positive integer, got {n_repeats!r}")
        self.n_repeats = int(n_repeats)
        self.random_seed = random_seed

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of splits: ``n_splits * n_repeats``."""
        return self.n_splits * self.n_repeats

    def split(self, X, y=None, groups=None):
        for repeat in range(self.n_repeats):
            yield from self._single(self.n_splits, shuffle=True,
                                    random_seed=self.random_seed + repeat).split(X, y, groups)

    split.__doc__ = _Splitter.split.__doc__


class RepeatedKFold(_Repeated):
    """K-fold cross-validation, repeated with different shuffles.

    Repeat ``r`` (from 0) is :class:`KFold` with seed ``random_seed + r``.
    The mean over the repeats depends less on one particular division of
    the samples. The scores are not independent of each other, since every
    repeat uses the same samples: their standard deviation is not the
    standard error of the mean.

    Parameters
    ----------
    n_splits : int, default=5
    n_repeats : int, default=10
    random_seed : int, default=42
    """

    _single = KFold


class RepeatedStratifiedKFold(_Repeated):
    """Stratified K-fold cross-validation, repeated with different shuffles.

    Repeat ``r`` (from 0) is :class:`StratifiedKFold` with seed
    ``random_seed + r``. See :class:`RepeatedKFold`.

    Parameters
    ----------
    n_splits : int, default=5
    n_repeats : int, default=10
    random_seed : int, default=42
    """

    _single = StratifiedKFold


class LeaveOneOut(_Splitter):
    """Every sample is the test set once.

    As many fits as samples: for small data sets. A score that needs
    several test samples, such as the balanced accuracy, cannot be computed
    per split; score the predictions of :func:`cross_val_predict` instead.
    """

    def get_n_splits(self, X, y=None, groups=None):
        """Number of splits: the number of samples."""
        return _n_samples(X)

    def _test_sets(self, n, y, groups):
        if n < 2:
            raise ValueError("LeaveOneOut needs at least two samples")
        for i in range(n):
            yield np.array([i])


class GroupKFold(_Splitter):
    """K-fold cross-validation that never divides a group.

    All samples of a group (a patient, a device, a site) are together in
    the training set or in the test set. Without this a model can recognise
    the group instead of the class, and the score is too good for new
    groups. The groups are distributed so that the folds are as equal in
    size as possible: largest group first, each to the fold that is
    smallest so far. With ``n_splits`` equal to the number of groups every
    group is left out once.

    Parameters
    ----------
    n_splits : int, default=5
        At most the number of groups.
    shuffle : bool, default=False
        Shuffle the groups first, which changes the order among groups of
        equal size and so the folds.
    random_seed : int, default=42

    Examples
    --------
    >>> scores = cross_val_score(model, X, y, cv=GroupKFold(5), groups=patient)
    """

    uses_groups = True

    def __init__(self, n_splits=5, shuffle=False, random_seed=42):
        self.n_splits = _check_n_splits(n_splits)
        self.shuffle = shuffle
        self.random_seed = random_seed

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of splits."""
        return self.n_splits

    def _test_sets(self, n, y, groups):
        codes, n_groups = _labels(groups, n, name='groups', needed_by='GroupKFold')
        if self.n_splits > n_groups:
            raise ValueError(f"n_splits = {self.n_splits} is more than the {n_groups} groups")
        sizes = np.bincount(codes, minlength=n_groups)
        order = (np.random.default_rng(self.random_seed).permutation(n_groups) if self.shuffle
                 else np.arange(n_groups))
        order = order[np.argsort(-sizes[order], kind='stable')]
        fold_of, load = np.empty(n_groups, dtype=int), np.zeros(self.n_splits, dtype=int)
        for g in order:
            fold_of[g] = np.argmin(load)
            load[fold_of[g]] += sizes[g]
        for f in range(self.n_splits):
            yield np.flatnonzero(fold_of[codes] == f)


class TimeSeriesSplit(_Splitter):
    """Splits for samples in time order: train on the past, test on what follows.

    The samples must be ordered in time. The last ``n_splits * test_size``
    samples are divided into consecutive test sets; the training set of
    each is everything before it, so it grows from split to split. The
    samples are never shuffled, and no training sample is later than a
    test sample.

    Parameters
    ----------
    n_splits : int, default=5
    test_size : int, optional
        Samples per test set. Default: ``n_samples // (n_splits + 1)``.
    gap : int, default=0
        Samples left out between the training and the test set, for
        instance the length of a window from which features were computed.
    max_train_size : int, optional
        Use only this many of the latest training samples (a sliding
        window instead of a growing one).

    Examples
    --------
    >>> for train, test in TimeSeriesSplit(4).split(X):
    ...     assert train.max() < test.min()
    """

    def __init__(self, n_splits=5, test_size=None, gap=0, max_train_size=None):
        self.n_splits = _check_n_splits(n_splits)
        for name, value, least in (('test_size', test_size, 1), ('max_train_size', max_train_size, 1)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                                      or value < least):
                raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
        if isinstance(gap, bool) or not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError(f"gap must be a non-negative integer, got {gap!r}")
        self.test_size = test_size
        self.gap = int(gap)
        self.max_train_size = max_train_size

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of splits."""
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n = _n_samples(X)
        test_size = self.test_size if self.test_size is not None else n // (self.n_splits + 1)
        first = n - self.n_splits * test_size
        if test_size < 1 or first - self.gap < 1:
            raise ValueError(
                f"{n} samples are too few for n_splits = {self.n_splits}, "
                f"test_size = {test_size} and gap = {self.gap}")
        for start in range(first, n, test_size):
            end = start - self.gap
            begin = 0 if self.max_train_size is None else max(0, end - self.max_train_size)
            yield np.arange(begin, end), np.arange(start, start + test_size)

    split.__doc__ = _Splitter.split.__doc__


def _resolve_cv(cv, X, y, groups, random_seed):
    """The splits of ``cv`` as a list of ``(train, test)`` pairs, checked."""
    n = _n_samples(X)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != n:
            raise ValueError(f"groups must have shape ({n},), got {groups.shape}")
    if isinstance(cv, (int, np.integer)) and not isinstance(cv, bool):
        if groups is not None:
            raise ValueError("groups were given, but cv is an integer, which ignores them: "
                             "use cv=GroupKFold(...)")
        if cv < 2:
            raise ValueError(f"cv must be at least 2, got {cv}")
        if cv > n:
            raise ValueError(f"cv = {cv} is more than the {n} samples")
        return list(k_fold_split_jax(n, int(cv), random_seed))
    if isinstance(cv, (str, bytes)) or not (hasattr(cv, 'split') or hasattr(cv, '__iter__')):
        raise ValueError("cv must be an integer, a splitter with a split(X, y, groups) "
                         f"method, or an iterable of (train, test) index pairs; got {cv!r}")
    if hasattr(cv, 'split'):
        if groups is not None and getattr(cv, 'uses_groups', True) is False:
            raise ValueError(f"groups were given, but {type(cv).__name__} ignores them: "
                             "use GroupKFold")
        pairs = cv.split(np.asarray(X), None if y is None else np.asarray(y), groups)
    else:
        pairs = cv
    splits = []
    for number, pair in enumerate(pairs):
        try:
            train, test = pair
            train, test = np.asarray(train), np.asarray(test)
        except (TypeError, ValueError):
            raise ValueError(f"split {number} of cv is not a (train, test) pair of index arrays") from None
        for name, index in (('train', train), ('test', test)):
            if index.ndim != 1 or index.size == 0 or not np.issubdtype(index.dtype, np.integer):
                raise ValueError(f"split {number}: {name} must be a non-empty 1-D array of integer indices")
            if index.min() < 0 or index.max() >= n:
                raise ValueError(f"split {number}: {name} has indices outside 0..{n - 1}")
        if np.intersect1d(train, test).size:
            raise ValueError(f"split {number}: training and test set share samples")
        splits.append((train, test))
    if not splits:
        raise ValueError("cv gave no splits")
    return splits


def _fit_and_score(estimator, X, y, train, test, scorer):
    """Fit on the training samples, score on the test samples."""
    if _is_supervised(estimator):
        if y is None:
            raise ValueError("y must be provided for supervised estimators.")
        with inner_fits():
            estimator.fit(X[train], y[train])
        if scorer is _neg_log_loss:
            return scorer(estimator, X[test], y[test])
        return float(scorer(y[test], estimator.predict(X[test])))
    if scorer is _neg_log_loss:
        raise ValueError("scoring='neg_log_loss' needs a classifier; "
                         f"{type(estimator).__name__} is trained without labels")
    with inner_fits():
        estimator.fit(X[train])
    if y is not None:
        return float(scorer(y[test], estimator.predict(X[test])))
    # Unsupervised custom scorer: scorer(estimator, X_test)
    return float(scorer(estimator, X[test]))


def cross_val_score(
    estimator,
    X: chex.Array,
    y: chex.Array | None = None,
    cv=5,
    scoring: str | Callable = 'accuracy',
    random_seed: int = 42,
    groups=None,
) -> chex.Array:
    """Evaluate estimator with cross-validation.

    Parameters
    ----------
    estimator : object
        Estimator with fit/predict and get_params.
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,), optional
        Required for supervised estimators.
    cv : int, splitter or iterable, default=5
        - an integer: that many folds of a shuffled K-fold, as in earlier
          versions (not stratified; the last fold takes the remainder);
        - a splitter: :class:`KFold`, :class:`StratifiedKFold`,
          :class:`RepeatedKFold`, :class:`RepeatedStratifiedKFold`,
          :class:`LeaveOneOut`, :class:`GroupKFold`,
          :class:`TimeSeriesSplit`, or any object with a
          ``split(X, y, groups)`` method that yields index pairs;
        - an iterable of ``(train, test)`` index pairs.

        For classification use :class:`StratifiedKFold`.
    scoring : str or callable, default='accuracy'
        'accuracy', 'balanced_accuracy', 'neg_log_loss' or callable
        ``scorer(y_true, y_pred) -> float``. 'neg_log_loss' scores
        ``predict_proba``: the mean of the natural logarithm of the
        probability that a test sample has for its true class. It is at
        most 0, and larger is better.
        For unsupervised without y: ``scorer(estimator, X_test) -> float``.
    random_seed : int, default=42
        Seed of the folds when ``cv`` is an integer. A splitter has its own.
    groups : array of shape (n_samples,), optional
        Group of each sample, for :class:`GroupKFold`.

    Returns
    -------
    scores : jnp.ndarray of shape (n_splits,)
        Score of each split.

    Examples
    --------
    >>> scores = cross_val_score(GLVQ(max_iter=30), X, y, cv=StratifiedKFold(5))
    >>> print(f"Mean: {scores.mean():.3f} +/- {scores.std():.3f}")
    """
    X = jnp.asarray(X)
    if y is not None:
        y = jnp.asarray(y)

    scorer = _get_scorer(scoring)
    fold_scores = [
        _fit_and_score(clone(estimator), X, y, train, test, scorer)
        for train, test in _resolve_cv(cv, X, y, groups, random_seed)
    ]
    return jnp.array(fold_scores)


def cross_val_predict(
    estimator,
    X: chex.Array,
    y: chex.Array | None = None,
    cv=5,
    random_seed: int = 42,
    groups=None,
    method: str = 'predict',
) -> chex.Array:
    """Prediction for every sample by a model that was not trained on it.

    Each sample is predicted by the model of the split in which it is a
    test sample. Scoring these predictions together is the way to use a
    score that needs several samples, such as the balanced accuracy, with
    :class:`LeaveOneOut` or with small folds.

    Parameters
    ----------
    estimator : object
        Estimator with fit, get_params and the method named by ``method``.
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,), optional
        Required for supervised estimators.
    cv : int, splitter or iterable, default=5
        As in :func:`cross_val_score`. Every sample must be a test sample
        exactly once, so repeated splitters and :class:`TimeSeriesSplit`
        are not accepted.
    random_seed : int, default=42
        Seed of the folds when ``cv`` is an integer.
    groups : array of shape (n_samples,), optional
        Group of each sample, for :class:`GroupKFold`.
    method : str, default='predict'
        Method of the estimator to call, for example ``'predict_proba'``.

    Returns
    -------
    predictions : jnp.ndarray of shape (n_samples, ...)
        In the order of the samples.

    Examples
    --------
    >>> predicted = cross_val_predict(GLVQ(), X, y, cv=LeaveOneOut())
    >>> balanced_accuracy_score_jax(y, predicted)
    """
    X = jnp.asarray(X)
    if y is not None:
        y = jnp.asarray(y)
    splits = _resolve_cv(cv, X, y, groups, random_seed)
    n = X.shape[0]
    times_tested = np.zeros(n, dtype=int)
    for _, test in splits:
        np.add.at(times_tested, np.asarray(test), 1)
    if not (times_tested == 1).all():
        raise ValueError("cross_val_predict needs every sample in exactly one test set; "
                         f"with this cv {int((times_tested == 0).sum())} samples are in none and "
                         f"{int((times_tested > 1).sum())} in several")
    parts = []
    for train, test in splits:
        model = clone(estimator)
        if _is_supervised(model):
            if y is None:
                raise ValueError("y must be provided for supervised estimators.")
            with inner_fits():
                model.fit(X[train], y[train])
        else:
            with inner_fits():
                model.fit(X[train])
        parts.append(np.asarray(getattr(model, method)(X[test])))
    order = np.concatenate([np.asarray(test) for _, test in splits])
    predictions = np.concatenate(parts)
    result = np.empty_like(predictions)
    result[order] = predictions
    return jnp.asarray(result)


class GridSearchCV:
    """Exhaustive search over a parameter grid with cross-validation.

    Parameters
    ----------
    estimator : object
        Base estimator with fit/predict and get_params/set_params.
        Can be a Pipeline or any prosemble model.
    param_grid : dict
        Maps parameter names to lists of values to try.
        For Pipeline steps, use ``step_name__param`` notation.
    cv : int, splitter or iterable, default=5
        As in :func:`cross_val_score`. Every combination is scored on the
        same splits.
    scoring : str or callable, default='accuracy'
        As in :func:`cross_val_score`.
    random_seed : int, default=42
        Seed of the folds when ``cv`` is an integer.
    refit : bool, default=True
        If True, refit the best model on the full dataset after search.
    verbose : int, default=0
        0 prints nothing, 1 prints the mean and standard deviation of the
        scores of each combination, 2 also prints the score of each fold.

    Attributes
    ----------
    best_params_ : dict
        Parameters of the best model.
    best_score_ : float
        Mean CV score of the best model. It was used to choose the model,
        so it is too good as an estimate of its accuracy on new data: use
        :func:`nested_cross_val_score` for that.
    best_estimator_ : object
        Fitted estimator with best params (only if refit=True).
    cv_results_ : dict
        Keys: 'params', 'mean_score', 'std_score', 'fold_scores', 'rank'.

    Examples
    --------
    >>> gs = GridSearchCV(
    ...     GLVQ(max_iter=30),
    ...     {'n_prototypes_per_class': [1, 2], 'lr': [0.01, 0.05]},
    ...     cv=3,
    ... )
    >>> gs.fit(X, y)
    >>> print(gs.best_params_, gs.best_score_)
    """

    def __init__(
        self,
        estimator,
        param_grid: dict,
        cv=5,
        scoring: str | Callable = 'accuracy',
        random_seed: int = 42,
        refit: bool = True,
        verbose: int = 0,
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.random_seed = random_seed
        self.refit = refit
        self.verbose = verbose

        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None
        self.cv_results_ = None

    def _generate_param_combinations(self):
        """Generate all combinations from param_grid."""
        keys = sorted(self.param_grid.keys())
        values = [self.param_grid[k] for k in keys]
        return [dict(zip(keys, vals)) for vals in itertools.product(*values)]

    def _clone_with_params(self, params):
        """Clone base estimator with overridden params."""
        from prosemble.core.pipeline import Pipeline
        if isinstance(self.estimator, Pipeline):
            return _clone_pipeline(self.estimator, **params)
        return clone(self.estimator, **params)

    def fit(self, X, y=None, groups=None) -> Self:
        """Run the search with cross-validation.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
        y : array of shape (n_samples,), optional
        groups : array of shape (n_samples,), optional
            Group of each sample, for :class:`GroupKFold`.

        Returns
        -------
        self
        """
        X = jnp.asarray(X)
        if y is not None:
            y = jnp.asarray(y)

        param_combos = self._generate_param_combinations()
        all_results = []
        splits = _resolve_cv(self.cv, X, y, groups, self.random_seed)   # the same for every combination

        for combo_idx, params in enumerate(param_combos):
            est = self._clone_with_params(params)
            scores = cross_val_score(est, X, y, cv=splits, scoring=self.scoring)

            mean_score = float(jnp.mean(scores))
            std_score = float(jnp.std(scores))

            all_results.append({
                'params': params,
                'mean_score': mean_score,
                'std_score': std_score,
                'fold_scores': scores.tolist(),
            })

            if self.verbose >= 1:
                print(
                    f"[{combo_idx + 1}/{len(param_combos)}] "
                    f"{params} -> {mean_score:.4f} +/- {std_score:.4f}"
                )
            if self.verbose >= 2:
                print("    folds: " + ", ".join(
                    f"{score:.4f}" for score in all_results[-1]['fold_scores']))

        # Rank by mean score (descending). NaN compares as neither larger
        # nor smaller and would leave the list unsorted: such settings
        # come last.
        without_score = [r['params'] for r in all_results
                         if math.isnan(r['mean_score'])]
        if len(without_score) == len(all_results):
            raise ValueError(
                "The score of every parameter setting is NaN, so none can be "
                "chosen. Check the scoring function.")
        if without_score:
            warnings.warn(
                f"The score of {len(without_score)} of {len(all_results)} "
                f"parameter settings is NaN; they are ranked last. The first "
                f"is {without_score[0]}.", RuntimeWarning, stacklevel=2)
        sorted_indices = sorted(
            range(len(all_results)),
            key=lambda i: (not math.isnan(all_results[i]['mean_score']),
                           all_results[i]['mean_score']),
            reverse=True,
        )
        ranks = [0] * len(all_results)
        for rank, idx in enumerate(sorted_indices, 1):
            ranks[idx] = rank

        self.cv_results_ = {
            'params': [r['params'] for r in all_results],
            'mean_score': [r['mean_score'] for r in all_results],
            'std_score': [r['std_score'] for r in all_results],
            'fold_scores': [r['fold_scores'] for r in all_results],
            'rank': ranks,
        }

        best_idx = sorted_indices[0]
        self.best_params_ = all_results[best_idx]['params']
        self.best_score_ = all_results[best_idx]['mean_score']

        if self.refit:
            self.best_estimator_ = self._clone_with_params(self.best_params_)
            if _is_supervised(self.best_estimator_):
                self.best_estimator_.fit(X, y)
            else:
                self.best_estimator_.fit(X)

        return self

    def predict(self, X):
        """Predict using best estimator."""
        if self.best_estimator_ is None:
            raise NotFittedError(
                f"{type(self).__name__} not fitted or refit=False. "
                "Call fit() with refit=True first."
            )
        return self.best_estimator_.predict(X)

    def predict_proba(self, X):
        """Predict probabilities using best estimator."""
        if self.best_estimator_ is None:
            raise NotFittedError(
                f"{type(self).__name__} not fitted or refit=False."
            )
        return self.best_estimator_.predict_proba(X)

    def __repr__(self):
        return (
            f"GridSearchCV(estimator={type(self.estimator).__name__}, "
            f"param_grid={self.param_grid}, cv={self.cv})"
        )


class RandomizedSearchCV(GridSearchCV):
    """Search over randomly drawn parameter settings with cross-validation.

    Where :class:`GridSearchCV` tries every combination, this tries
    ``n_iter`` settings drawn at random. With several parameters, of which
    only some matter, a random search covers each of them with ``n_iter``
    different values at the cost of ``n_iter`` fits per fold, where a grid
    of that cost tries only a few values of each [1]_. It also takes
    continuous ranges, which a grid cannot.

    Parameters
    ----------
    estimator : object
        Base estimator with fit/predict and get_params/set_params.
        Can be a Pipeline or any prosemble model.
    param_distributions : dict
        Maps parameter names to what to draw from:

        - a list of values, each equally likely;
        - a distribution: any object with an ``rvs(random_state=...)``
          method, such as ``scipy.stats.loguniform(1e-4, 1e-1)`` for a
          learning rate or ``scipy.stats.randint(1, 6)`` for a count.

        If every entry is a list, the settings are drawn without
        repetition, so no setting is tried twice. For Pipeline steps, use
        ``step_name__param`` notation.
    n_iter : int, default=10
        Number of settings to try. If every entry is a list and they allow
        no more than ``n_iter`` combinations, all are tried, as in
        :class:`GridSearchCV`, with a warning.
    cv : int, splitter or iterable, default=5
        As in :func:`cross_val_score`. Every setting is scored on the same
        splits.
    scoring : str or callable, default='accuracy'
        As in :func:`cross_val_score`.
    random_seed : int, default=42
        Seed of the settings that are drawn, and of the folds when ``cv``
        is an integer.
    refit : bool, default=True
        If True, refit the best model on the full dataset after search.
    verbose : int, default=0
        0 prints nothing, 1 prints the mean and standard deviation of the
        scores of each setting, 2 also prints the score of each fold.

    Attributes
    ----------
    best_params_ : dict
        Parameters of the best model.
    best_score_ : float
        Mean CV score of the best model. It was used to choose the model,
        so it is too good as an estimate of its accuracy on new data: use
        :func:`nested_cross_val_score` for that.
    best_estimator_ : object
        Fitted estimator with best params (only if refit=True).
    cv_results_ : dict
        Keys: 'params', 'mean_score', 'std_score', 'fold_scores', 'rank',
        in the order the settings were drawn.

    References
    ----------
    .. [1] Bergstra, J., & Bengio, Y. (2012). Random Search for
       Hyper-Parameter Optimization. Journal of Machine Learning Research,
       13, 281-305.

    Examples
    --------
    >>> from scipy.stats import loguniform
    >>> search = RandomizedSearchCV(
    ...     GLVQ(max_iter=30),
    ...     {'n_prototypes_per_class': [1, 2, 3], 'lr': loguniform(1e-3, 1e-1)},
    ...     n_iter=20, cv=StratifiedKFold(3),
    ... )
    >>> search.fit(X, y)
    >>> print(search.best_params_, search.best_score_)
    """

    def __init__(
        self,
        estimator,
        param_distributions: dict,
        n_iter: int = 10,
        cv=5,
        scoring: str | Callable = 'accuracy',
        random_seed: int = 42,
        refit: bool = True,
        verbose: int = 0,
    ):
        if isinstance(n_iter, bool) or not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
            raise ValueError(f"n_iter must be a positive integer, got {n_iter!r}")
        if not isinstance(param_distributions, dict) or not param_distributions:
            raise ValueError("param_distributions must be a non-empty dict")
        for name, source in param_distributions.items():
            if hasattr(source, 'rvs'):
                continue
            if isinstance(source, (str, bytes)) or not (hasattr(source, '__len__') and hasattr(source, '__getitem__')):
                raise ValueError(f"param_distributions[{name!r}] must be a list of values or a "
                                 f"distribution with an rvs method, got {source!r}")
            if len(source) == 0:
                raise ValueError(f"param_distributions[{name!r}] is empty")
        super().__init__(estimator, param_distributions, cv=cv, scoring=scoring,
                         random_seed=random_seed, refit=refit, verbose=verbose)
        self.param_distributions = param_distributions
        self.n_iter = int(n_iter)

    def _generate_param_combinations(self):
        """Draw the settings."""
        names = sorted(self.param_distributions)
        sources = [self.param_distributions[name] for name in names]
        if not any(hasattr(source, 'rvs') for source in sources):
            # A finite grid: draw distinct combinations, each equally likely.
            sizes = [len(source) for source in sources]
            total = math.prod(sizes)
            if self.n_iter >= total:
                warnings.warn(
                    f"The parameters allow {total} combinations, not more than n_iter = "
                    f"{self.n_iter}: all of them are tried.", UserWarning, stacklevel=3)
                return [dict(zip(names, values)) for values in itertools.product(*sources)]
            source_of_numbers = random.Random(self.random_seed)
            if total < 2 ** 62:
                numbers = source_of_numbers.sample(range(total), self.n_iter)
            else:                                 # too many to index: draw, and draw again on a repeat
                numbers = []
                while len(numbers) < self.n_iter:
                    number = source_of_numbers.randrange(total)
                    if number not in numbers:
                        numbers.append(number)
            settings = []
            for number in numbers:
                setting = {}
                for name, source, size in zip(reversed(names), reversed(sources), reversed(sizes)):
                    number, position = divmod(number, size)
                    setting[name] = source[position]
                settings.append({name: setting[name] for name in names})
            return settings
        rng = np.random.default_rng(self.random_seed)
        settings = []
        for _ in range(self.n_iter):
            setting = {}
            for name, source in zip(names, sources):
                if hasattr(source, 'rvs'):
                    value = source.rvs(random_state=rng)
                    if isinstance(value, (np.generic, np.ndarray)):
                        if np.size(value) != 1:
                            raise ValueError(f"param_distributions[{name!r}] must give one value per draw")
                        value = np.asarray(value).item()          # a Python number, as from a list
                else:
                    value = source[int(rng.integers(len(source)))]
                setting[name] = value
            settings.append(setting)
        return settings

    def __repr__(self):
        return (
            f"RandomizedSearchCV(estimator={type(self.estimator).__name__}, "
            f"param_distributions={self.param_distributions}, n_iter={self.n_iter}, cv={self.cv})"
        )


class NestedCVResult(NamedTuple):
    """Result of :func:`nested_cross_val_score`.

    Attributes
    ----------
    scores : array of shape (n_outer_splits,)
        Score of each outer test set, of the model chosen without it.
    best_params : list of dict
        Parameters chosen in each outer split. They may differ between
        splits: the result is the accuracy of the whole procedure, search
        included, not of one setting.
    inner_scores : array of shape (n_outer_splits,)
        Cross-validated score, within the outer training set, of the chosen
        parameters: the number the search reports. On average it is higher
        than ``scores``, by the optimism of the selection.
    """

    scores: chex.Array
    best_params: list
    inner_scores: chex.Array


def nested_cross_val_score(
    estimator,
    param_grid: dict,
    X: chex.Array,
    y: chex.Array | None = None,
    *,
    outer_cv=5,
    inner_cv=5,
    scoring: str | Callable = 'accuracy',
    random_seed: int = 42,
    groups=None,
    verbose: int = 0,
    n_iter: int | None = None,
) -> NestedCVResult:
    """Accuracy of a model whose hyperparameters are tuned, by nested cross-validation.

    The best score of a grid search is too good: the setting was chosen
    because it scored highest on those very folds. Here every outer test
    set is kept away from the search. For each outer split a
    :class:`GridSearchCV` (or, with ``n_iter``, a
    :class:`RandomizedSearchCV`) runs on the training part only, with
    ``inner_cv``; its best model, refitted on that part, is scored on the
    outer test set.

    To obtain the final model afterwards, run the same search on all the
    data; the scores returned here estimate how well that model does on new
    data.

    Parameters
    ----------
    estimator : object
        Estimator or :class:`~prosemble.core.pipeline.Pipeline`.
    param_grid : dict
        As in :class:`GridSearchCV`; with ``n_iter``, as
        ``param_distributions`` of :class:`RandomizedSearchCV`.
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,), optional
    outer_cv : int, splitter or iterable, default=5
        The splits that measure the accuracy; as ``cv`` of
        :func:`cross_val_score`.
    inner_cv : int or splitter, default=5
        The splits of the search, applied to each outer training set. Index
        pairs are not accepted, since they would refer to all the samples.
    scoring : str or callable, default='accuracy'
        As in :func:`cross_val_score`; used by the search and for the outer
        score.
    random_seed : int, default=42
        Seed of the folds where ``outer_cv`` or ``inner_cv`` is an integer.
    groups : array of shape (n_samples,), optional
        Group of each sample, for a :class:`GroupKFold` as ``outer_cv``. The
        inner splitter receives the groups of the training part if it uses
        groups.
    verbose : int, default=0
        1 prints the result of each outer split.
    n_iter : int, optional
        Search by :class:`RandomizedSearchCV` with this many settings
        instead of the whole grid. The same settings are drawn in every
        outer split.

    Returns
    -------
    NestedCVResult
        ``scores``, ``best_params`` and ``inner_scores``.

    Examples
    --------
    >>> result = nested_cross_val_score(
    ...     GLVQ(max_iter=50), {'n_prototypes_per_class': [1, 2, 3]}, X, y,
    ...     outer_cv=StratifiedKFold(5), inner_cv=StratifiedKFold(3))
    >>> result.scores.mean()
    """
    if not (hasattr(inner_cv, 'split')
            or (isinstance(inner_cv, (int, np.integer)) and not isinstance(inner_cv, bool))):
        raise ValueError("inner_cv must be an integer or a splitter; index pairs would "
                         "refer to all the samples, not to an outer training set")
    X = jnp.asarray(X)
    if y is not None:
        y = jnp.asarray(y)
    scorer = _get_scorer(scoring)
    splits = _resolve_cv(outer_cv, X, y, groups, random_seed)
    inner_uses_groups = groups is not None and getattr(inner_cv, 'uses_groups', False)
    groups = None if groups is None else np.asarray(groups)

    scores, chosen, inner = [], [], []
    for number, (train, test) in enumerate(splits):
        common = dict(cv=inner_cv, scoring=scoring, random_seed=random_seed, refit=False)
        search = (GridSearchCV(estimator, param_grid, **common) if n_iter is None
                  else RandomizedSearchCV(estimator, param_grid, n_iter=n_iter, **common))
        search.fit(X[train], None if y is None else y[train],
                   groups=groups[np.asarray(train)] if inner_uses_groups else None)
        best = search._clone_with_params(search.best_params_)
        scores.append(_fit_and_score(best, X, y, train, test, scorer))
        chosen.append(search.best_params_)
        inner.append(search.best_score_)
        if verbose >= 1:
            print(f"[{number + 1}/{len(splits)}] {search.best_params_} -> "
                  f"inner {search.best_score_:.4f}, outer {scores[-1]:.4f}")
    return NestedCVResult(jnp.array(scores), chosen, jnp.array(inner))


# ---------------------------------------------------------------------------
# Mutation validation
# ---------------------------------------------------------------------------

_MUTATION_DISTRIBUTIONS = ('global', 'uniform', 'balanced')
_MUTATION_METHODS = ('unique', 'next')


def _check_mutation_ratio(ratio):
    if (isinstance(ratio, bool) or not isinstance(ratio, (int, float, np.integer, np.floating))
            or not 0 <= ratio <= 0.5):
        raise ValueError(f"ratio must be a number in [0, 0.5], got {ratio!r}")
    return float(ratio)


def mutate_labels(y, ratio=0.2, *, distribution='balanced', method='unique', random_seed=42):
    """Change the labels of a share of the samples.

    The label perturbation of mutation validation
    (:func:`mutation_validation_score`). The features are not touched.

    Parameters
    ----------
    y : array of shape (n_samples,)
        Class labels, of at least two classes.
    ratio : float in [0, 0.5], default=0.2
        Share of the labels to change; ``ceil(ratio * n_samples)`` labels.
    distribution : {'balanced', 'uniform', 'global'}, default='balanced'
        Which samples are chosen, at random and without replacement:

        - ``'global'``: among all samples, whatever their class;
        - ``'uniform'``: the same number from every class;
        - ``'balanced'``: from every class in proportion to its size.

        For classes of equal size ``'global'`` or ``'uniform'`` are
        recommended, for classes of unequal size ``'balanced'`` [1]_. The
        numbers per class are rounded, so with ``'uniform'`` and
        ``'balanced'`` the total can differ from ``ceil(ratio * n_samples)``
        by a few labels.
    method : {'unique', 'next'}, default='unique'
        How a chosen label is changed:

        - ``'unique'``: to another class, drawn uniformly from the other
          classes, so that every chosen label changes;
        - ``'next'``: to the label of the next sample (the last sample takes
          that of the first). A label only changes if the next sample is of
          another class, so fewer than ``ratio`` of the labels may change,
          and almost none if the samples are sorted by class.
    random_seed : int, default=42

    Returns
    -------
    mutated : numpy.ndarray of shape (n_samples,)
        A copy of ``y`` with the changed labels.

    References
    ----------
    .. [1] Otoo, N. A. (2023). Mutation Validation for Learning Vector
       Quantization. viXra:2308.0112. Algorithm 1.

    Examples
    --------
    >>> mutated = mutate_labels(y, ratio=0.2, distribution='balanced')
    >>> (mutated != y).mean()
    """
    ratio = _check_mutation_ratio(ratio)
    if distribution not in _MUTATION_DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {_MUTATION_DISTRIBUTIONS}, got {distribution!r}")
    if method not in _MUTATION_METHODS:
        raise ValueError(f"method must be one of {_MUTATION_METHODS}, got {method!r}")
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must have shape (n_samples,), got {y.shape}")
    classes, codes = np.unique(y, return_inverse=True)
    n, n_classes = len(y), len(classes)
    if n_classes < 2:
        raise ValueError("mutate_labels needs labels of at least two classes")

    rng = np.random.default_rng(random_seed)
    n_mutations = int(np.ceil(ratio * n))
    if distribution == 'global':
        chosen = rng.choice(n, size=n_mutations, replace=False)
    else:
        counts = np.bincount(codes, minlength=n_classes)
        if distribution == 'balanced':
            per_class = np.rint(counts / n * n_mutations).astype(int)
        else:
            per_class = np.full(n_classes, int(np.rint(n_mutations / n_classes)))
        short = np.flatnonzero(per_class > counts)
        if len(short):
            c = short[0]
            raise ValueError(
                f"distribution={distribution!r} takes {per_class[c]} labels from every class, "
                f"but class {classes[c]!r} has only {counts[c]} samples; "
                "use distribution='balanced' or a smaller ratio")
        chosen = np.concatenate([
            rng.choice(np.flatnonzero(codes == c), size=per_class[c], replace=False)
            for c in range(n_classes)])

    mutated = codes.copy()
    if method == 'unique':
        # A shift by 1..K-1 modulo K reaches every other class with equal probability.
        mutated[chosen] = (codes[chosen] + rng.integers(1, n_classes, size=len(chosen))) % n_classes
    else:
        mutated[chosen] = codes[(chosen + 1) % n]
    return classes[mutated]


class MutationValidationResult(NamedTuple):
    """Result of :func:`mutation_validation_score`.

    Attributes
    ----------
    score : float
        The mutation validation score.
    training_score : float
        Score, on the original labels, of the model trained on the original
        labels (with accuracy: the training accuracy, TA).
    robust_mutation_score : float
        Score, on the original labels, of the model trained on the mutated
        labels (the robust mutation training accuracy, RMTA).
    mutation_score : float
        Score, on the mutated labels, of the model trained on the mutated
        labels (the mutation training accuracy, MTA).
    ratio : float
        The share of labels that was to be changed, as used in the score.
    n_mutated : int
        Number of labels that differ from the original ones.
    mutated_labels : numpy.ndarray of shape (n_samples,)
        The labels the second model was trained on.
    estimator : object
        The model trained on the original labels and all the samples: the
        one to use if the score is accepted.
    """

    score: float
    training_score: float
    robust_mutation_score: float
    mutation_score: float
    ratio: float
    n_mutated: int
    mutated_labels: np.ndarray
    estimator: object


def mutation_validation_score(
    estimator,
    X: chex.Array,
    y: chex.Array,
    *,
    ratio: float = 0.2,
    distribution: str = 'balanced',
    method: str = 'unique',
    scoring: str | Callable = 'accuracy',
    random_seed: int = 42,
) -> MutationValidationResult:
    r"""Validate a classifier by training it on mutated labels.

    Mutation validation needs no held-out samples: every sample is used for
    training and for the score. The model is trained twice with the same
    settings, once on the labels ``y`` and once on labels of which a share
    :math:`\varphi` (``ratio``) has been changed (:func:`mutate_labels`).
    With an evaluation metric :math:`\xi` the score is

    .. math::

        mv = (1 - 2\varphi)\, RMTA + TA - MTA + \varphi ,

    where :math:`TA` is the metric of the first model on the original
    labels, :math:`RMTA` that of the second model on the original labels and
    :math:`MTA` that of the second model on the mutated labels [1]_. The
    score measures how well the learner withstands a perturbation of the
    labels while the features stay as they are. In the best case the second
    model is hardly affected by the changed labels: :math:`RMTA` is close
    to 1, :math:`TA - MTA` is close to :math:`\varphi`, and the score is
    close to 1 [1]_ [2]_.

    Interpret the score jointly with its three components. It can also be
    high, and for more than two classes exceed 1, when the second model
    degenerates to chance level; :math:`RMTA` is then low.

    The score depends on which labels were drawn; ``random_seed`` fixes
    them. Each call fits the model twice.

    Parameters
    ----------
    estimator : object
        Classifier or :class:`~prosemble.core.pipeline.Pipeline` with
        fit/predict and get_params. It is not changed: two fresh copies are
        trained.
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,)
        Class labels.
    ratio : float in [0, 0.5], default=0.2
        Share :math:`\varphi` of the labels to change.
    distribution : {'balanced', 'uniform', 'global'}, default='balanced'
        Which samples have their label changed; see :func:`mutate_labels`.
    method : {'unique', 'next'}, default='unique'
        How a label is changed; see :func:`mutate_labels`.
    scoring : str or callable, default='accuracy'
        The metric :math:`\xi`: 'accuracy', 'balanced_accuracy' or a callable
        ``scorer(y_true, y_pred) -> float``. The metric should suit the cost
        function of the model and the class sizes.
    random_seed : int, default=42
        Seed of the label mutation.

    Returns
    -------
    result : MutationValidationResult
        ``score``, its three parts ``training_score``,
        ``robust_mutation_score`` and ``mutation_score``, ``ratio``,
        ``n_mutated``, ``mutated_labels`` and ``estimator``, the model
        trained on the original labels.

    References
    ----------
    .. [1] Otoo, N. A. (2023). Mutation Validation for Learning Vector
       Quantization. viXra:2308.0112.
    .. [2] Zhang, J. M., Harman, M., Guedj, B., Barr, E. T., &
       Shawe-Taylor, J. (2021). Model validation using mutated training
       labels: An exploratory study.

    Examples
    --------
    >>> result = mutation_validation_score(GLVQ(max_iter=50), X, y, ratio=0.2)
    >>> result.score
    >>> model = result.estimator        # trained on all samples, original labels
    """
    ratio = _check_mutation_ratio(ratio)
    scorer = _get_scorer(scoring)
    if scorer is _neg_log_loss:
        raise ValueError("mutation validation compares predicted labels: use "
                         "scoring='accuracy', 'balanced_accuracy' or a callable")
    X = jnp.asarray(X)
    original = np.asarray(y)
    if original.ndim != 1 or len(original) != _n_samples(X):
        raise ValueError(f"y must have shape ({_n_samples(X)},), got {original.shape}")
    mutated = mutate_labels(original, ratio, distribution=distribution, method=method,
                            random_seed=random_seed)

    model, mutant = clone(estimator), clone(estimator)
    with inner_fits():
        model.fit(X, jnp.asarray(original))
        mutant.fit(X, jnp.asarray(mutated))
    predicted, predicted_by_mutant = model.predict(X), mutant.predict(X)

    training = float(scorer(jnp.asarray(original), predicted))
    robust = float(scorer(jnp.asarray(original), predicted_by_mutant))
    mutation = float(scorer(jnp.asarray(mutated), predicted_by_mutant))
    score = (1 - 2 * ratio) * robust + training - mutation + ratio
    return MutationValidationResult(
        score, training, robust, mutation, ratio,
        int(np.sum(mutated != original)), mutated, model)
