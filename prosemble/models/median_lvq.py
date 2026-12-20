"""
Median LVQ.

A combinatorial optimization approach where prototypes are restricted
to be actual data points. Uses an EM-like alternation between
soft assignment and prototype selection.

References
----------
.. [1] Nebel, D., Hammer, B., & Villmann, T. (2015). Median
       variants of learning vector quantization for learning of
       dissimilarity data.
"""

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.models.prototype_base import SupervisedPrototypeModel, NotFittedError
from prosemble.core.distance import squared_euclidean_distance_matrix
from prosemble.core.competitions import wtac
from prosemble.core.losses import glvq_mu


class MedianLVQ(SupervisedPrototypeModel):
    """Median Learning Vector Quantization.

    Prototypes are always actual data points. The algorithm alternates:

    1. E-step: compute soft assignments (GLVQ-like weights)
    2. M-step: for each prototype, find the data point that minimizes
       the weighted sum of distances

    Parameters
    ----------
    n_prototypes_per_class : int
        Number of prototypes per class.
    max_iter : int
        Maximum training iterations.
    epsilon : float
        Convergence threshold on loss change.
    random_seed : int
        Random seed for reproducibility.
    prototypes_initializer : str or callable, optional
        How to initialize prototypes. Supported strings: 'stratified_random'
        (default), 'class_mean', 'class_conditional_mean', 'stratified_noise',
        'random_normal', 'uniform', 'zeros', 'ones', 'fill_value'.
        Or pass a callable ``(X, y, n_per_class, key) -> (protos, labels)``.
    convergence_epochs : int or None
        Epochs in a row whose loss must change by less than
        ``epsilon`` before training counts as converged. Default 5;
        None never ends training for convergence.

    Notes
    -----
    The other settings of the supervised models (``optimizer``,
    ``batch_size``, ``lr_scheduler``, ``class_weight``, ``callbacks``,
    ``patience``, ``restore_best``, ``ema_decay``, ``lookahead``,
    ``freeze_params``, ``mixed_precision``, ...) are not read by this
    update rule, and ``fit`` raises a ValueError when one of them differs
    from its default. Training measures the squared Euclidean distance,
    so ``distance_fn`` is refused as well. ``lr`` has no role in it
    either: each prototype moves to a data point.
    """

    #: The settings its update rule reads; ``fit`` refuses the others.
    _used_settings = ('n_prototypes_per_class', 'max_iter', 'epsilon',
                     'convergence_epochs', 'random_seed',
                     'prototypes_initializer')

    def __init__(self, n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 epsilon=1e-6, random_seed=42, distance_fn=None,
                 optimizer='adam', transfer_fn=None, margin=0.0,
                 callbacks=None, use_scan=True, batch_size=None,
                 lr_scheduler=None, lr_scheduler_kwargs=None,
                 prototypes_initializer=None, patience=None, convergence_epochs=5,
                 restore_best=False, class_weight=None,
                 gradient_accumulation_steps=None, ema_decay=None,
                 freeze_params=None, lookahead=None, mixed_precision=None,
                 **kwargs):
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

    def fit(self, X, y, initial_prototypes=None):
        """Fit MedianLVQ."""
        self._refuse_unused_settings(self._used_settings)
        X = jnp.asarray(X, dtype=jnp.float32)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        # Record classes and encode labels to 0..n_classes-1
        y = self._prepare_labels(y, X.shape[0])

        key = self.key
        prototypes, proto_labels = self._init_prototypes(
            X, y, self.n_prototypes_per_class, key
        )

        if initial_prototypes is not None:
            prototypes = jnp.asarray(initial_prototypes, dtype=jnp.float32)

        loss_history = []

        for iteration in range(self.max_iter):
            distances = squared_euclidean_distance_matrix(X, prototypes)

            # E-step: compute GLVQ-like mu values for soft assignment
            same_class = (y[:, None] == proto_labels[None, :])
            diff_class = ~same_class
            INF = jnp.finfo(distances.dtype).max

            dp = jnp.min(jnp.where(same_class, distances, INF), axis=1)
            dm = jnp.min(jnp.where(diff_class, distances, INF), axis=1)
            mu = glvq_mu(dp, dm)

            # Weights: correctly classified samples get positive weight
            weights = jnp.where(mu < 0, -mu, mu * 0.1)  # focus on correct

            # Track loss
            loss = float(jnp.mean(mu))
            loss_history.append(loss)

            # M-step: for each prototype, find best replacement
            changed = False
            for k in range(prototypes.shape[0]):
                label_k = proto_labels[k]
                # Only consider data points with same label
                candidate_mask = (y == label_k)
                candidate_indices = jnp.where(candidate_mask, size=X.shape[0])[0]

                # Compute weighted distance sum for each candidate
                def eval_candidate(idx):
                    candidate = X[idx]
                    # Distance from all same-class samples to this candidate
                    d = jnp.sum((X - candidate[None, :]) ** 2, axis=1)
                    return jnp.sum(weights * d * candidate_mask)

                scores = jax.vmap(eval_candidate)(candidate_indices)
                # Mask out invalid (padded) candidates
                valid_mask = candidate_mask[candidate_indices]
                scores = jnp.where(valid_mask, scores, INF)

                best_idx = candidate_indices[jnp.argmin(scores)]
                new_proto = X[best_idx]

                if not jnp.allclose(prototypes[k], new_proto):
                    changed = True
                prototypes = prototypes.at[k].set(new_proto)

            if self._check_converged(loss_history):
                break

        self.prototypes_ = prototypes
        self.prototype_labels_ = proto_labels
        self.loss_ = loss_history[-1]
        self.loss_history_ = jnp.array(loss_history)
        self.n_iter_ = iteration + 1
        return self
