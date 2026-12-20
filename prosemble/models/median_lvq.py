"""
Median LVQ: prototypes restricted to data points, trained by the
generalised EM scheme of Nebel and Villmann. See :class:`MedianLVQ`.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.models.prototype_base import SupervisedPrototypeModel
from prosemble.core.distance import squared_euclidean_distance_matrix
from prosemble.core.losses import glvq_mu


# Candidate prototypes are scored in blocks of this many rows times the
# number of samples, so memory stays bounded for large data sets.
_BLOCK_ELEMENTS = 2 ** 22


def _log_g(dp, dm, sigma):
    """ln g with g = sgd((d- - d+) / (d+ + d-)) + 1, sgd(z) = 1/(1+exp(-z/sigma))."""
    z = -glvq_mu(dp, dm)
    return jnp.log1p(jax.nn.sigmoid(z / sigma))


@jax.jit
def _candidate_scores(candidates, X, own_class, dp_rest, dm_rest,
                      gamma, sigma):
    """Score sum_i gamma_i ln g_i for each candidate position of one prototype.

    ``dp_rest`` and ``dm_rest`` are the nearest same-class and
    other-class distances over the remaining prototypes. ``own_class``
    marks the samples of the moved prototype's class: for them the
    candidate can become the nearest same-class prototype, for all other
    samples the nearest other-class prototype.
    """
    d = squared_euclidean_distance_matrix(candidates, X)        # (C, N)
    dp = jnp.where(own_class, jnp.minimum(dp_rest, d), dp_rest)
    dm = jnp.where(own_class, dm_rest, jnp.minimum(dm_rest, d))
    return jnp.sum(gamma * _log_g(dp, dm, sigma), axis=1)


class MedianLVQ(SupervisedPrototypeModel):
    """Median Learning Vector Quantization.

    Every prototype is a data point of its own class. For sample
    :math:`x_i` let :math:`d^+_i` be the squared distance to the
    nearest prototype of its class and :math:`d^-_i` the squared
    distance to the nearest prototype of any other class. The model
    maximises

    .. math::

        \\bar K = \\ln \\sum_i g_i, \\qquad
        g_i = \\operatorname{sgd}\\!\\left(
              \\frac{d^-_i - d^+_i}{d^+_i + d^-_i}\\right) + 1, \\qquad
        \\operatorname{sgd}(z) = \\frac{1}{1 + e^{-z/\\sigma}}.

    :math:`\\sum_i \\operatorname{sgd}(\\cdot)` is a smooth count of the
    correctly classified samples, which tends to the exact count as
    :math:`\\sigma \\to 0` ([2]_, Sections 3.1.2 and 3.2). The added 1
    keeps the logarithm away from zero ([2]_, Section 4.1).

    Each iteration of the gEM scheme ([2]_, Section 2; [3]_, Section 3):

    1. E-step: fix :math:`\\gamma_i = g_i / \\sum_j g_j`.
    2. gM-step: with :math:`\\gamma` fixed, visit the prototypes in turn
       and move each to the data point of its class that gives the
       largest :math:`\\sum_i \\gamma_i \\ln g_i`. A prototype moves only
       if this strictly improves the value, so :math:`\\bar K` never
       decreases.
    3. Stop when no prototype moves.

    The papers state the cost for two classes. For more classes,
    :math:`d^-_i` is taken over all other classes, as in [4]_; that
    combination is this library's step.

    Parameters
    ----------
    n_prototypes_per_class : int or dict
        Number of prototypes per class.
    max_iter : int
        Maximum number of gEM iterations.
    epsilon : float
        Training also stops once the loss has changed by less than this
        for ``convergence_epochs`` iterations in a row.
    random_seed : int
        Random seed for the initial prototypes.
    prototypes_initializer : str or callable, optional
        How to choose the initial prototypes, as for the other models
        (default 'stratified_random'). Each initial prototype is then
        moved to the nearest data point of its class.
    convergence_epochs : int or None
        See ``epsilon``. Default 5; None turns this check off.
    sigma : float
        Slope of the sigmoid ``sgd``; smaller values count correct
        samples more sharply. Required: the papers give no default and
        choose it on held-out data, so ``fit`` refuses to run while it
        is None.

    Attributes
    ----------
    loss_history_ : array
        :math:`-\\bar K` after each iteration; it never increases.

    Notes
    -----
    The other settings of the supervised models (``lr``, ``optimizer``,
    ``batch_size``, ``lr_scheduler``, ``class_weight``, ``callbacks``,
    ``patience``, ``restore_best``, ``ema_decay``, ``lookahead``,
    ``freeze_params``, ``mixed_precision``, ...) are not read by this
    algorithm, and ``fit`` raises a ValueError when one of them differs
    from its default. Training measures the squared Euclidean distance,
    so ``distance_fn`` is refused as well.

    References
    ----------
    .. [1] Nebel, D., Hammer, B., Frohberg, K., & Villmann, T. (2015).
           Median variants of learning vector quantization for learning of
           dissimilarity data. Neurocomputing, 169, 295-305.
           doi:10.1016/j.neucom.2014.12.096
    .. [2] Nebel, D., & Villmann, T. (2014). Median variants of LVQ for
           optimization of statistical quality measures for classification
           of dissimilarity data. Machine Learning Reports 03/2014,
           Sections 2, 3.1.2, 3.2 and 4.1.
    .. [3] Nebel, D., & Villmann, T. (2015). Median-LVQ for classification
           of dissimilarity data based on ROC-optimization. ESANN 2015,
           Section 3.
    .. [4] Paassen, B. (2025). Three research directions for more
           interpretable prototypes. In: Abstracts of the 17th Mittweida
           Workshop on Computational Intelligence (MiWoCI 2025), Machine
           Learning Reports 02/2025.
    """

    _hyperparams = ('sigma',)

    #: The settings its update rule reads; ``fit`` refuses the others.
    _used_settings = ('n_prototypes_per_class', 'max_iter', 'epsilon',
                      'convergence_epochs', 'random_seed',
                      'prototypes_initializer', 'sigma')

    def __init__(self, n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 epsilon=1e-6, random_seed=42, distance_fn=None,
                 optimizer='adam', transfer_fn=None, margin=0.0,
                 callbacks=None, use_scan=True, batch_size=None,
                 lr_scheduler=None, lr_scheduler_kwargs=None,
                 prototypes_initializer=None, patience=None, convergence_epochs=5,
                 restore_best=False, class_weight=None,
                 gradient_accumulation_steps=None, ema_decay=None,
                 freeze_params=None, lookahead=None, mixed_precision=None,
                 sigma=None, **kwargs):
        super().__init__(
            n_prototypes_per_class=n_prototypes_per_class,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            random_seed=random_seed, distance_fn=distance_fn,
            optimizer=optimizer, transfer_fn=transfer_fn, margin=margin,
            callbacks=callbacks, use_scan=use_scan, batch_size=batch_size,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            prototypes_initializer=prototypes_initializer,
            patience=patience, convergence_epochs=convergence_epochs, restore_best=restore_best,
            class_weight=class_weight,
            gradient_accumulation_steps=gradient_accumulation_steps,
            ema_decay=ema_decay, freeze_params=freeze_params,
            lookahead=lookahead, mixed_precision=mixed_precision,
            **kwargs,
        )
        self.sigma = sigma

    def _check_sigma(self):
        sigma = self.sigma
        if sigma is None:
            raise ValueError(
                "MedianLVQ needs sigma, the slope of the sigmoid in its "
                "cost. There is no default: choose it on held-out data, "
                "e.g. MedianLVQ(sigma=0.1).")
        if (isinstance(sigma, bool)
                or not isinstance(sigma, (int, float, np.floating, np.integer))
                or not math.isfinite(float(sigma)) or float(sigma) <= 0):
            raise ValueError(
                f"sigma must be a positive finite number, got {sigma!r}")
        return float(sigma)

    @staticmethod
    def _nearest(dist, same):
        """Nearest same-class and other-class distance per sample."""
        inf = jnp.inf
        dp = jnp.min(jnp.where(same, dist, inf), axis=1)
        dm = jnp.min(jnp.where(same, inf, dist), axis=1)
        return dp, dm

    def fit(self, X, y, initial_prototypes=None):
        """Fit MedianLVQ.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        initial_prototypes : array-like, optional
            Starting prototypes, one row per prototype in the order the
            initializer would give them. Each is moved to the nearest
            data point of its class.
        """
        self._refuse_unused_settings(self._used_settings)
        sigma = self._check_sigma()
        X = jnp.asarray(X, dtype=jnp.float32)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        y = self._prepare_labels(y, X.shape[0])
        prototypes, proto_labels = self._init_prototypes(
            X, y, self.n_prototypes_per_class, self.key
        )
        if initial_prototypes is not None:
            initial_prototypes = jnp.asarray(initial_prototypes,
                                             dtype=jnp.float32)
            if initial_prototypes.shape != prototypes.shape:
                raise ValueError(
                    f"initial_prototypes must have shape {prototypes.shape}, "
                    f"got {initial_prototypes.shape}")
            prototypes = initial_prototypes

        y_np = np.asarray(y)
        labels_np = np.asarray(proto_labels)
        n_samples = X.shape[0]
        n_protos = labels_np.shape[0]
        members = {int(c): np.flatnonzero(y_np == c) for c in np.unique(labels_np)}

        # Move each prototype to the nearest data point of its class.
        d0 = np.asarray(squared_euclidean_distance_matrix(prototypes, X))
        idx = np.empty(n_protos, dtype=np.int64)
        for k in range(n_protos):
            m = members[int(labels_np[k])]
            idx[k] = m[np.argmin(d0[k, m])]

        dist = squared_euclidean_distance_matrix(X, X[idx])     # (N, K)
        same = jnp.asarray(y_np[:, None] == labels_np[None, :])
        block = max(1, _BLOCK_ELEMENTS // n_samples)
        sigma_j = jnp.float32(sigma)

        def neg_cost(dist):
            dp, dm = self._nearest(dist, same)
            return -float(jax.scipy.special.logsumexp(
                _log_g(dp, dm, sigma_j)))

        loss_history = []
        iteration = -1
        for iteration in range(self.max_iter):
            # E-step
            dp, dm = self._nearest(dist, same)
            log_g = _log_g(dp, dm, sigma_j)
            gamma = jax.nn.softmax(log_g)

            # gM-step
            moved = False
            for k in range(n_protos):
                own = jnp.asarray(y_np == labels_np[k])
                rest = dist.at[:, k].set(jnp.inf)
                dp_rest, dm_rest = self._nearest(rest, same)
                cand = members[int(labels_np[k])]
                # Pad blocks to a power of two so few shapes get compiled.
                size = min(block, 1 << (cand.size - 1).bit_length())

                current = float(_candidate_scores(
                    X[idx[k]][None, :], X, own, dp_rest, dm_rest,
                    gamma, sigma_j)[0])
                best_score, best_idx = -np.inf, idx[k]
                for start in range(0, cand.size, size):
                    chunk = cand[start:start + size]
                    pad = size - chunk.size
                    padded = np.concatenate([chunk, np.repeat(chunk[:1], pad)])
                    scores = np.asarray(_candidate_scores(
                        X[padded], X, own, dp_rest, dm_rest, gamma, sigma_j))
                    scores = scores[:chunk.size]
                    j = int(np.argmax(scores))
                    if scores[j] > best_score:
                        best_score, best_idx = float(scores[j]), chunk[j]

                tol = 1e-6 * max(1.0, abs(current))
                if best_idx != idx[k] and best_score > current + tol:
                    idx[k] = best_idx
                    new_col = squared_euclidean_distance_matrix(
                        X, X[best_idx][None, :])[:, 0]
                    dist = dist.at[:, k].set(new_col)
                    moved = True

            loss_history.append(neg_cost(dist))
            if not moved or self._check_converged(loss_history):
                break

        self.prototypes_ = X[idx]
        self.prototype_labels_ = proto_labels
        self.loss_history_ = jnp.array(loss_history)
        self.loss_ = loss_history[-1] if loss_history else neg_cost(dist)
        self.n_iter_ = iteration + 1
        return self
