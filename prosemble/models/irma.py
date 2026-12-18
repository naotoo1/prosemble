"""
Iterated Relevance Matrix Analysis (IRMA).

A trained :class:`~prosemble.models.matrix_lvq.GMLVQ` tends to a relevance
matrix of very low rank: for two classes it is close to
:math:`v v^T` for a single direction :math:`v`. Features that separate the
classes as well, but along another direction, then look irrelevant. IRMA
repeats the training and removes the directions already found, so that each
round has to use what is left.

Round :math:`j` trains a GMLVQ under the constraint that its metric ignores
the orthonormal directions :math:`V_j = [v_1, \\dots, v_k]` of the earlier
rounds. After every update the map is projected and normalised,

.. math::

    \\Omega \\leftarrow (I - V_j V_j^T)\\,\\Omega, \\qquad
    \\Omega \\leftarrow \\Omega / \\|\\Omega\\|_F ,

and the leading eigenvectors of :math:`\\Lambda = \\Omega \\Omega^T` are the
new directions, orthogonal to all earlier ones. The rounds end when the
classifier no longer predicts better than chance.

References
----------
.. [1] Lövdal, S., & Biehl, M. (2024). Iterated Relevance Matrix Analysis
       (IRMA) for the identification of class-discriminative subspaces.
       Neurocomputing, 577, 127367.
.. [2] Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
       error. Machine Learning, 52, 239-281.
"""

import warnings

import jax.numpy as jnp
import numpy as np
from scipy import stats

from prosemble.models.matrix_lvq import GMLVQ


def balanced_accuracy_chance_test(y_true, y_pred, n_folds=None):
    """Balanced accuracy and a one-sided test against chance.

    The null hypothesis is that predictions and labels are unrelated. Under
    random permutations of the labels, balanced accuracy has mean exactly
    :math:`1/C` for :math:`C` classes, whatever the class sizes and however
    often each class is predicted. With :math:`n_c` samples and
    :math:`m_c` predictions of class :math:`c`, its variance over all
    permutations of the :math:`N` labels is

    .. math::

        \\frac{1}{N - 1} \\sum_{p, c} m_p\\, n_c
        \\left(\\frac{\\delta_{pc}}{C n_c} - \\frac{m_c}{N C n_c}\\right)^2 ,

    and the p-value uses the normal approximation.

    This holds for predictions on data the classifier was not trained on.
    Predictions pooled over the folds of a cross-validation are not
    independent, because the training sets overlap, and their balanced
    accuracy varies more. With ``n_folds`` :math:`= K` the variance is
    multiplied by :math:`1 + K / (K - 1)`, the correction of Nadeau and
    Bengio (2003), :math:`1/K + n_{\\mathrm{test}} / n_{\\mathrm{train}}`
    in place of :math:`1/K`. Without it the test rejects a true null
    hypothesis about twice as often as it should.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
    n_folds : int, optional
        Number of folds, if the predictions come from a cross-validation.

    Returns
    -------
    balanced_accuracy : float
        Mean recall over the classes in ``y_true``.
    p_value : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes, n = np.unique(y_true, return_counts=True)
    C, N = len(classes), len(y_true)
    hits = np.array([np.sum((y_true == c) & (y_pred == c)) for c in classes])
    score = float(np.mean(hits / n))
    m = np.array([np.sum(y_pred == c) for c in classes], dtype=float)
    centred = np.eye(C) / (C * n)[None, :] - (m / (N * C * n))[None, :]
    # predictions outside the classes of y_true never hit: a zero row
    other = -(m / (N * C * n))
    variance = (np.sum(m[:, None] * n[None, :] * centred ** 2)
                + (N - m.sum()) * np.sum(n * other ** 2)) / max(N - 1, 1)
    if n_folds is not None:
        variance *= 1 + n_folds / (n_folds - 1)
    if variance <= 0:                     # only one class predicted
        return score, 1.0
    return score, float(stats.norm.sf((score - 1.0 / C) / np.sqrt(variance)))


class _RoundGMLVQ(GMLVQ):
    """GMLVQ whose map stays orthogonal to given directions, with unit norm.

    The projector is an entry of the parameters that is never updated, not
    a constant of the instance: the compiled training step can then be
    reused in every round and fold.
    """

    _projector = None

    def _init_state(self, X, y, key):
        state, params, proto_labels = super()._init_state(X, y, key)
        params['projector'] = self._projector
        return state, self._post_update(params), proto_labels

    def _freeze(self, optimizer, params):
        chosen = self.freeze_params
        self.freeze_params = [*(chosen or []), 'projector']
        try:
            return super()._freeze(optimizer, params)
        finally:
            self.freeze_params = chosen

    def _post_update(self, params):
        omega = params['projector'] @ params['omega']
        return {**params, 'omega': omega / jnp.maximum(jnp.linalg.norm(omega), 1e-12)}


class _FixedMetricGMLVQ(GMLVQ):
    """GMLVQ whose map is given: only the prototypes are trained."""

    _fixed_omega = None

    def _init_state(self, X, y, key):
        state, params, proto_labels = super()._init_state(X, y, key)
        params['omega'] = self._fixed_omega
        return state, params, proto_labels

    def _freeze(self, optimizer, params):
        chosen = self.freeze_params
        self.freeze_params = [*(chosen or []), 'omega']
        try:
            return super()._freeze(optimizer, params)
        finally:
            self.freeze_params = chosen


def _projector(directions):
    """I - V V^T for V with orthonormal columns.

    Entries that are zero up to float64 rounding are set to zero. Otherwise
    a column of the map that the projection empties would start from
    rounding noise instead of from zero, and the optimiser would let it
    grow: the result would then depend on the basis in which the span was
    given, not only on the span.
    """
    d = directions.shape[0]
    projector = np.eye(d) - directions @ directions.T
    projector[np.abs(projector) < 64 * np.finfo(np.float64).eps] = 0.0
    return jnp.asarray(projector, dtype=jnp.float32)


def _leading_directions(omega, found, size):
    """Leading eigenvectors of Omega Omega^T outside span(found).

    ``size`` is their number, or the share of the trace they must hold.
    Returns the vectors as columns and their shares of the trace.
    """
    omega = np.asarray(omega, dtype=np.float64)
    omega = omega - found @ (found.T @ omega)
    vectors, singular, _ = np.linalg.svd(omega, full_matrices=False)
    shares = singular ** 2 / np.sum(singular ** 2)
    if isinstance(size, float):
        size = int(np.searchsorted(np.cumsum(shares), size) + 1)
    size = min(size, vectors.shape[1], omega.shape[0] - found.shape[1])
    vectors = vectors[:, :size]
    vectors = vectors - found @ (found.T @ vectors)        # float64 orthogonality
    vectors, _ = np.linalg.qr(vectors)
    largest = np.argmax(np.abs(vectors), axis=0)           # sign convention
    vectors = vectors * np.sign(vectors[largest, np.arange(size)])
    return vectors, shares[:size]


class IRMA(_FixedMetricGMLVQ):
    """Iterated Relevance Matrix Analysis.

    Finds the directions that separate the classes one round at a time,
    each round a :class:`GMLVQ` that cannot use the directions found before
    [1]_. It answers two questions a single GMLVQ leaves open: which
    features carry class information at all, not only those of the dominant
    direction, and in which subspace all of it lies.

    **Rounds and stopping.** The balanced accuracy of a round is measured
    by cross-validation in which every fold finds its own directions, so a
    held-out sample never influences the directions it is predicted with.
    The rounds end at the first one whose balanced accuracy is not
    significantly above chance :math:`1/C`
    (:func:`~prosemble.models.irma.balanced_accuracy_chance_test`).
    The test allows for the overlap of the training sets in a
    cross-validation. Because the rounds are tested in order and the
    procedure stops at the first failure, no correction for the number of
    rounds is needed. The stopping rule of [1]_ is qualitative (performance near
    chance); the test is this implementation's version of it.

    **Classifier.** The directions are combined into one metric,

    .. math::

        \\Lambda = \\sum_i a_i v_i v_i^T, \\qquad
        a_i \\propto \\max(A_i - 1/C,\\, 0), \\qquad \\sum_i a_i = 1,

    where :math:`A_i` is the balanced accuracy of the round that found
    :math:`v_i`: a direction counts by how far it is above chance. If a
    round contributes several directions they share its weight in
    proportion to their eigenvalues. If no kept round is above chance, all
    rounds count alike. The prototypes are then trained with
    this metric held fixed. Training it further would return to the
    dominant direction and lose the others. The weighting is not part of
    [1]_, which trains a classifier on the unweighted coordinates
    (:meth:`transform`).

    IRMA is for understanding the data, not for better predictions. In the
    benchmark (``benchmarks/irma``) its classifier is close to a
    :class:`GMLVQ` for two classes and less accurate for more; use
    :class:`GMLVQ` to classify. Its metric rests on more features, and in
    the same benchmark it lost less accuracy than GMLVQ when the features
    a model relies on most were damaged at test time; the evidence for
    that is weaker, see ``benchmarks/irma``.

    The fitted model is a GMLVQ with that metric: ``predict``,
    ``lambda_matrix``, rejection and saving work as in :class:`GMLVQ`, and
    the diagonal of ``lambda_matrix`` is the relevance of each feature
    over all rounds. :meth:`transform` projects data on the directions.

    Features should be standardised, so that relevances are comparable.

    **How far to trust the relevances.** They are estimates. Report them
    with ``round_relevances_std_``, and check that the conclusion holds for
    a longer training (``max_iter``): among strongly correlated features the
    relevance can move from one to another while the accuracy stays the
    same.

    Parameters
    ----------
    max_rounds : int
        Largest number of rounds.
    directions_per_round : int or float
        Number of eigenvectors each round adds (default 1), or a float in
        (0, 1): as many as hold this share of the trace of the round's
        :math:`\\Lambda`. For two classes one direction is enough. For
        more, 1 resolves the subspace most finely and a share such as 0.95
        needs fewer rounds.
    alpha : float
        Significance level of the test that ends the rounds.
    cv : int
        Number of stratified folds that measure the balanced accuracy.
    min_accuracy : float, optional
        Also end the rounds at the first one whose balanced accuracy is not
        above this value. With many samples a round can be significantly
        better than chance and still too weak to be of interest.
    n_prototypes_per_class : int
        Prototypes per class, in the rounds and in the final classifier.
    prototypes_initializer : str or callable
        Default: ``'class_conditional_mean'`` for one prototype per class,
        so the directions do not depend on the random seed.
    beta, max_iter, lr, epsilon, convergence_epochs, random_seed, optimizer, transfer_fn, \
margin, callbacks, use_scan, batch_size, lr_scheduler, lr_scheduler_kwargs, \
patience, restore_best, class_weight, gradient_accumulation_steps, ema_decay, \
freeze_params, lookahead, mixed_precision, gradient_checkpointing, devices
        As in :class:`GMLVQ`; used in the rounds and for the final
        classifier. ``callbacks``, ``patience``, ``restore_best`` and
        ``freeze_params`` apply to the final classifier only. The length
        of training matters for what a round finds: its direction starts
        near the difference of the class means and turns towards the
        direction that accounts for correlated features as well, so with
        longer training each round uses up less of the redundant
        information and more rounds stay above chance.

    Attributes
    ----------
    directions_ : array of shape (n_directions, n_features)
        Orthonormal directions, in the order they were found.
    direction_weights_ : array of shape (n_directions,)
        The weights :math:`a_i`.
    direction_rounds_ : array of shape (n_directions,)
        Round that found each direction, from 0.
    round_accuracies_ : array of shape (n_rounds,)
        Cross-validated balanced accuracy of each round, including the
        last one if it was rejected by the test.
    round_p_values_ : array of shape (n_rounds,)
    round_relevances_ : array of shape (n_kept_rounds, n_features)
        Diagonal of the relevance matrix of each kept round; rows sum to 1.
    round_relevances_std_ : array of shape (n_kept_rounds, n_features)
        Standard deviation of these relevances over the folds of the
        cross-validation, each trained on a different part of the samples
        with its own directions: how far a relevance can be trusted. It
        grows with the rounds, because every round inherits the variation
        of the directions removed before it. Not a confidence interval: the
        folds are few and share most of their training data, which makes it
        rather too small than too large.
    round_prototypes_ : array of shape (n_kept_rounds, n_prototypes, n_features)
    round_omegas_ : array of shape (n_kept_rounds, n_features, n_features)
        Prototypes and map of the GMLVQ of each kept round; see
        :meth:`round_model`.
    relevances_ : array of shape (n_features,)
        Combined relevance of each feature over the rounds, the diagonal of
        ``lambda_matrix``; sums to 1.
    relevances_std_ : array of shape (n_features,)
        Standard deviation over the folds, each with its own directions and
        weights.
    blocked_directions_ : array of shape (n_blocked, n_features)
        Orthonormal basis of the ``initial_directions`` given to ``fit``.
    combined_accuracy_ : array of shape ()
        Cross-validated balanced accuracy of the combined classifier, the
        one ``predict`` uses. In every fold it is built from the directions
        of that fold, and the weights of the rounds are computed without
        the samples it is tested on.

    References
    ----------
    .. [1] Lövdal, S., & Biehl, M. (2024). Iterated Relevance Matrix
           Analysis (IRMA) for the identification of class-discriminative
           subspaces. Neurocomputing, 577, 127367.

    Examples
    --------
    >>> from prosemble.models import IRMA
    >>> model = IRMA().fit(X_train, y_train)
    >>> model.round_accuracies_              # falls towards chance
    >>> model.round_relevances_[1]           # what the first round left out
    >>> Z = model.transform(X_test)          # coordinates in the subspace
    """

    _ARRAYS = ('directions_', 'direction_weights_', 'direction_rounds_',
               'round_accuracies_', 'round_p_values_', 'round_relevances_',
               'round_relevances_std_', 'round_prototypes_', 'round_omegas_',
               'relevances_', 'relevances_std_', 'combined_accuracy_',
               'blocked_directions_')

    def __init__(self, max_rounds=10, directions_per_round=1, alpha=0.05, cv=5,
                 min_accuracy=None,
                 beta=10.0, n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 epsilon=1e-6, random_seed=42, optimizer='adam',
                 transfer_fn=None, margin=0.0, callbacks=None, use_scan=True,
                 batch_size=None, lr_scheduler=None, lr_scheduler_kwargs=None,
                 prototypes_initializer=None, patience=None, convergence_epochs=5,
                 restore_best=False, class_weight=None,
                 gradient_accumulation_steps=None, ema_decay=None,
                 freeze_params=None, lookahead=None, mixed_precision=None,
                 gradient_checkpointing=False, devices=None):
        if not (isinstance(max_rounds, int) and max_rounds >= 1):
            raise ValueError(f"max_rounds must be an integer >= 1, got {max_rounds!r}")
        if isinstance(directions_per_round, bool) or not (
                (isinstance(directions_per_round, int) and directions_per_round >= 1)
                or (isinstance(directions_per_round, float) and 0 < directions_per_round < 1)):
            raise ValueError("directions_per_round must be an integer >= 1 or a "
                             f"float in (0, 1), got {directions_per_round!r}")
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if min_accuracy is not None and not 0 <= min_accuracy < 1:
            raise ValueError(f"min_accuracy must be in [0, 1) or None, got {min_accuracy!r}")
        if not (isinstance(cv, int) and cv >= 2):
            raise ValueError(f"cv must be an integer >= 2, got {cv!r}")
        if prototypes_initializer is None and n_prototypes_per_class == 1:
            prototypes_initializer = 'class_conditional_mean'
        super().__init__(
            beta=beta, n_prototypes_per_class=n_prototypes_per_class,
            max_iter=max_iter, lr=lr, epsilon=epsilon, random_seed=random_seed,
            optimizer=optimizer, transfer_fn=transfer_fn, margin=margin,
            callbacks=callbacks, use_scan=use_scan, batch_size=batch_size,
            lr_scheduler=lr_scheduler, lr_scheduler_kwargs=lr_scheduler_kwargs,
            prototypes_initializer=prototypes_initializer, patience=patience, convergence_epochs=convergence_epochs,
            restore_best=restore_best, class_weight=class_weight,
            gradient_accumulation_steps=gradient_accumulation_steps,
            ema_decay=ema_decay, freeze_params=freeze_params,
            lookahead=lookahead, mixed_precision=mixed_precision,
            gradient_checkpointing=gradient_checkpointing, devices=devices)
        self._round_settings = dict(
            beta=beta, n_prototypes_per_class=n_prototypes_per_class,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            convergence_epochs=convergence_epochs, random_seed=random_seed,
            optimizer=optimizer, transfer_fn=transfer_fn, margin=margin,
            use_scan=use_scan, batch_size=batch_size, lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            prototypes_initializer=prototypes_initializer, class_weight=class_weight,
            gradient_accumulation_steps=gradient_accumulation_steps,
            ema_decay=ema_decay, lookahead=lookahead,
            mixed_precision=mixed_precision,
            gradient_checkpointing=gradient_checkpointing, devices=devices)
        self.max_rounds = max_rounds
        self.directions_per_round = directions_per_round
        self.alpha = alpha
        self.min_accuracy = min_accuracy
        self.cv = cv
        for name in self._ARRAYS:
            setattr(self, name, None)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X, y, initial_prototypes=None, initial_labels=None,
            validation_data=None, sample_weight=None, resume=False,
            initial_directions=None):
        """Find the directions, then train the prototypes with their metric.

        Parameters are those of :meth:`GMLVQ.fit`, and

        initial_directions : array-like of shape (n, n_features), optional
            Directions that no round may use, blocked from the first round
            on: a known effect that should not count as class information,
            for example the difference between two measuring devices. They
            need not be orthonormal; what is blocked is the subspace they
            span. They are not among ``directions_``, and the metric of the
            classifier ignores them as well.

        ``validation_data``, ``initial_prototypes`` and ``initial_labels``
        concern the final classifier. ``resume=True`` continues the
        training of the prototypes and keeps the directions.
        """
        if resume and initial_directions is not None:
            raise ValueError("Cannot use both resume=True and initial_directions")
        if not resume:
            X_ = np.asarray(X, dtype=np.float32)
            self._find_directions(X_, np.asarray(y),
                                  None if sample_weight is None else np.asarray(sample_weight),
                                  self._blocked_basis(initial_directions, X_.shape[-1]))
        return super().fit(X, y, initial_prototypes=initial_prototypes,
                           initial_labels=initial_labels,
                           validation_data=validation_data,
                           sample_weight=sample_weight, resume=resume)

    @staticmethod
    def _blocked_basis(directions, n_features):
        """Orthonormal basis, as columns, of the span of the given directions."""
        if directions is None:
            return np.zeros((n_features, 0))
        given = np.atleast_2d(np.asarray(directions, dtype=np.float64))
        if given.ndim != 2 or given.shape[1] != n_features:
            raise ValueError(f"initial_directions must have shape (n, {n_features}), "
                             f"got {np.shape(directions)}")
        if not np.isfinite(given).all():
            raise ValueError("initial_directions must be finite")
        left, singular, _ = np.linalg.svd(given.T, full_matrices=False)
        if singular.min() <= 1e-8 * max(singular.max(), 1e-300):
            raise ValueError("initial_directions must be linearly independent and non-zero")
        if left.shape[1] >= n_features:
            raise ValueError("initial_directions span the whole space: nothing is left to learn")
        largest = np.argmax(np.abs(left), axis=0)             # sign convention, as for the directions
        return left * np.sign(left[largest, np.arange(left.shape[1])])

    def _find_directions(self, X, y, sample_weight, blocked):
        from sklearn.model_selection import StratifiedKFold

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise ValueError("IRMA needs at least two classes")
        if counts.min() < 2:
            raise ValueError("IRMA needs at least two samples of every class "
                             "to measure the accuracy of a round")
        d, chance = X.shape[1], 1.0 / len(classes)
        folds = list(StratifiedKFold(
            min(self.cv, int(counts.min())), shuffle=True,
            random_state=self.random_seed).split(X, y))
        trainer = _RoundGMLVQ(**self._round_settings)

        def train(index, found):
            trainer._projector = _projector(found)
            trainer.fit(X[index], y[index], sample_weight=(
                None if sample_weight is None else sample_weight[index]))
            return trainer

        everything = np.arange(len(X))
        given = blocked.shape[1]                  # these come first in `found`, and stay out of the result
        found = blocked
        fold_found = [blocked for _ in folds]
        accuracies, p_values, relevances, spreads, weights, rounds = [], [], [], [], [], []
        prototypes, omegas, predictions, fallback = [], [], [], []
        fold_shares = [[] for _ in folds]         # per round: eigenvalue shares of the fold's directions

        def profile(omega):                       # diagonal of Lambda, trace 1
            squares = np.sum(np.asarray(omega, dtype=np.float64) ** 2, axis=1)
            return squares / squares.sum()

        for r in range(self.max_rounds):
            if found.shape[1] >= d or min(f.shape[1] for f in fold_found) >= d:
                break
            predicted, fold_profiles = np.empty_like(y), []
            for i, (fit_idx, held_out) in enumerate(folds):
                if fold_found[i].shape[1] >= d:          # nothing left: majority class
                    predicted[held_out] = classes[np.argmax(counts)]
                    continue
                model = train(fit_idx, fold_found[i])
                predicted[held_out] = np.asarray(model.predict(X[held_out]))
                fold_profiles.append(profile(model.omega_))
                new, shares = _leading_directions(model.omega_, fold_found[i], self.directions_per_round)
                fold_shares[i].append(shares / shares.sum())
                fold_found[i] = np.concatenate([fold_found[i], new], axis=1)
            accuracy, p = balanced_accuracy_chance_test(y, predicted, n_folds=len(folds))
            accuracies.append(accuracy)
            p_values.append(p)
            predictions.append(predicted)
            weak = self.min_accuracy is not None and accuracy <= self.min_accuracy
            if (p >= self.alpha or weak) and r > 0:
                break
            model = train(everything, found)
            prototypes.append(np.asarray(model.prototypes_))
            omegas.append(np.asarray(model.omega_))
            omega = np.asarray(model.omega_, dtype=np.float64)
            new, shares = _leading_directions(omega, found, self.directions_per_round)
            found = np.concatenate([found, new], axis=1)
            relevances.append(profile(omega))
            spreads.append(np.std(fold_profiles, axis=0, ddof=1) if len(fold_profiles) > 1 else np.full(d, np.nan))
            weights.extend(max(accuracy - chance, 0.0) * shares / shares.sum())
            fallback.extend(shares / shares.sum())
            rounds.extend([r] * new.shape[1])
            if p >= self.alpha or weak:                   # first round: keep it, but say so
                reason = (f"not above min_accuracy = {self.min_accuracy}" if p < self.alpha
                          else "not significantly better than chance")
                warnings.warn(
                    f"IRMA: the first round is {reason} "
                    f"(balanced accuracy {accuracy:.3f}, p = {p:.2f}); the directions "
                    "carry no reliable class information.", RuntimeWarning, stacklevel=3)
                break

        weights = np.asarray(weights)
        if weights.sum() <= 0:                    # no kept round is above chance: nothing to weigh by
            weights = np.asarray(fallback)
        weights = weights / weights.sum()

        # The same classifier in every fold, from that fold's directions, with
        # round weights that do not use the samples it is then tested on.
        classifier = _FixedMetricGMLVQ(**self._round_settings)
        over_folds, predicted = [], np.empty_like(y)
        for (fit_idx, held_out), v, per_round in zip(folds, fold_found, fold_shares):
            per_round = per_round[:len(relevances)]
            excess = [max(balanced_accuracy_chance_test(y[fit_idx], guess[fit_idx])[0] - chance, 0.0)
                      for guess, _ in zip(predictions, per_round)]
            if not any(excess):
                excess = [1.0] * len(per_round)
            a = np.concatenate([e * s for e, s in zip(excess, per_round)])
            a, v = a / a.sum(), v[:, given:given + len(a)]
            over_folds.append((v ** 2) @ a)
            classifier._fixed_omega = jnp.asarray(v * np.sqrt(a), dtype=jnp.float32)
            classifier.fit(X[fit_idx], y[fit_idx], sample_weight=(
                None if sample_weight is None else sample_weight[fit_idx]))
            predicted[held_out] = np.asarray(classifier.predict(X[held_out]))
        self.combined_accuracy_ = jnp.asarray(
            balanced_accuracy_chance_test(y, predicted)[0], dtype=jnp.float32)
        self.blocked_directions_ = jnp.asarray(blocked.T, dtype=jnp.float32)
        found = found[:, given:]
        self.relevances_ = jnp.asarray((found ** 2) @ weights, dtype=jnp.float32)
        self.relevances_std_ = jnp.asarray(
            np.std(over_folds, axis=0, ddof=1) if len(over_folds) > 1 else np.full(d, np.nan),
            dtype=jnp.float32)
        self.directions_ = jnp.asarray(found.T, dtype=jnp.float32)
        self.direction_weights_ = jnp.asarray(weights, dtype=jnp.float32)
        self.direction_rounds_ = jnp.asarray(rounds, dtype=jnp.int32)
        # Lambda = Omega Omega^T with Omega = V diag(sqrt(a))
        self._fixed_omega = self.directions_.T * jnp.sqrt(self.direction_weights_)
        self.round_accuracies_ = jnp.asarray(accuracies, dtype=jnp.float32)
        self.round_p_values_ = jnp.asarray(p_values, dtype=jnp.float32)
        self.round_relevances_ = jnp.asarray(np.stack(relevances), dtype=jnp.float32)
        self.round_relevances_std_ = jnp.asarray(np.stack(spreads), dtype=jnp.float32)
        self.round_prototypes_ = jnp.asarray(np.stack(prototypes), dtype=jnp.float32)
        self.round_omegas_ = jnp.asarray(np.stack(omegas), dtype=jnp.float32)

    # ------------------------------------------------------------------
    # One round as a classifier
    # ------------------------------------------------------------------

    def round_model(self, number):
        """The classifier of one round, as a fitted :class:`GMLVQ`.

        It was trained on all the data with the directions of the earlier
        rounds blocked, so it classifies by what those rounds left out.
        Use it when the features of a later round suit better, for
        instance because they are easier to measure. Its accuracy is
        ``round_accuracies_[number - 1]``, estimated by cross-validation.
        Choosing the round with the highest of these makes that number
        optimistic: check the chosen one on separate data.

        Parameters
        ----------
        number : int
            Round, counted from 1 as in
            :func:`~prosemble.core.vis.plot_irma_directions`.

        Returns
        -------
        GMLVQ
        """
        self._check_fitted()
        kept = len(self.round_omegas_)
        if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or not 1 <= number <= kept:
            raise ValueError(f"number must be an integer from 1 to {kept}, the rounds "
                             f"that were kept; got {number!r}")
        model = GMLVQ(**self._round_settings)
        model._set_fitted_arrays({'prototypes_': self.round_prototypes_[number - 1],
                                  'prototype_labels_': self.prototype_labels_,
                                  'omega_': self.round_omegas_[number - 1]})
        model._restore_metadata({**self._get_save_metadata(), 'n_iter_': None, 'loss_': None})
        return model

    # ------------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------------

    def transform(self, X):
        """Coordinates of the samples along the directions, :math:`x^T v_i`.

        Returns
        -------
        array of shape (n_samples, n_directions)
            Unweighted. Multiply by ``sqrt(direction_weights_)`` for
            coordinates whose Euclidean distance is the model's distance.
        """
        self._check_fitted()
        return jnp.asarray(X, dtype=jnp.float32) @ self.directions_.T

    def fit_transform(self, X, y, **fit_params):
        """Fit the model and project ``X``."""
        return self.fit(X, y, **fit_params).transform(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _get_fitted_arrays(self):
        arrays = super()._get_fitted_arrays()
        for name in self._ARRAYS:
            if getattr(self, name) is not None:
                arrays[name] = np.asarray(getattr(self, name))
        return arrays

    def _set_fitted_arrays(self, arrays):
        super()._set_fitted_arrays(arrays)
        for name in self._ARRAYS:
            if name in arrays:
                setattr(self, name, jnp.asarray(arrays[name]))

    def _get_hyperparams(self):
        return {**super()._get_hyperparams(), 'max_rounds': self.max_rounds,
                'directions_per_round': self.directions_per_round,
                'alpha': self.alpha, 'cv': self.cv, 'min_accuracy': self.min_accuracy}
