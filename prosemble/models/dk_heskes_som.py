"""
Differentiating Kernel Heskes SOM (DKHeskesSOM).

Heskes SOM with Gaussian kernel distance:

.. math::

    d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(
        -\\frac{\\|x - w_k\\|^2}{2\\sigma^2}
    \\right)\\right)

The cost is the Heskes energy with this distance [1]_, eq. (2.1),
:math:`E_{SOM} = \\sum_x \\sum_k h(k, c^*(x))\\, d_\\kappa^2(x, w_k)`,
and the prototypes follow its gradient [1]_, eq. (2.2). Setting the
batch gradient to zero gives a kernel-weighted mean (see
:class:`DKHeskesSOM`). The kernel bandwidth :math:`\\sigma` is set
before training and not learned. Prototypes live in the original data space.

References
----------
.. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
       quantization in gradient-descent learning. Neurocomputing.
"""

import jax.numpy as jnp

from prosemble.models.kernel_bandwidth import KernelBandwidthMixin
from prosemble.models.heskes_som import HeskesSOM, HeskesSOMState
from prosemble.core.kernel import (
    gaussian_kernel_exponent_per_proto, kernel_distance_from_exponent,
)


class DKHeskesSOM(KernelBandwidthMixin, HeskesSOM):
    """Differentiating Kernel Heskes SOM.

    Heskes SOM whose distance is the Gaussian kernel distance
    :math:`d_\\kappa^2(x, w) = 2(1 - \\kappa(x, w))`,
    :math:`\\kappa(x, w) = \\exp(-\\|x - w\\|^2 / 2\\sigma^2)`. The kernel
    bandwidth :math:`\\sigma` is set before training and not learned, and
    the prototypes live in the original data space.

    The cost is the Heskes energy with the kernel distance [1]_,
    eq. (2.1),

    .. math::

        E_{SOM} = \\sum_x \\sum_k h(k, c^*(x)) \\, d_\\kappa^2(x, w_k),

    with the Heskes winner

    .. math::

        c^*(x) = \\arg\\min_c \\sum_k h(k, c) \\cdot d_\\kappa^2(x, w_k).

    The prototypes descend along the gradient of the kernel distance
    [1]_, eq. (2.2), :math:`\\Delta w_k = -\\varepsilon\\, h(k, c^*(x))\\,
    \\partial d_\\kappa^2(x, w_k) / \\partial w_k`, with
    :math:`\\partial d_\\kappa^2(x, w) / \\partial w =
    -(2/\\sigma^2)\\, \\kappa(x, w)\\, (x - w)`. Each epoch takes the batch
    form of this step: the batch gradient of :math:`E_{SOM}` vanishes where
    :math:`\\sum_x h(k, c^*(x))\\, \\kappa(x, w_k)\\, (x - w_k) = 0`, and
    the update is the fixed point of that equation with :math:`\\kappa`
    taken at the current prototypes,

    .. math::

        w_k \\leftarrow \\frac{\\sum_x h(k, c^*(x))\\, \\kappa(x, w_k)\\, x}
                           {\\sum_x h(k, c^*(x))\\, \\kappa(x, w_k)}.

    It is the batch update of :class:`HeskesSOM` with every sample
    weighted in addition by its kernel value, so samples far from a
    prototype (in units of :math:`\\sigma`), such as outliers, pull it
    less, and the model becomes :class:`HeskesSOM` as
    :math:`\\sigma \\to \\infty`. A prototype whose weights all vanish
    stays where it is.

    Parameters
    ----------
    kernel_sigma : 'median' or float
        Gaussian kernel bandwidth for data-space distance. 'median'
        (default): the median distance between the training samples,
        measured in ``fit`` (on a fixed random 1000 of them for larger
        data). The value used is ``kernel_sigma_``.
    grid_height : int
        Height of the 2D grid.
    grid_width : int
        Width of the 2D grid.
    sigma_init : float, optional
        Initial grid neighborhood radius.
    sigma_final : float
        Final grid neighborhood radius.
    max_iter : int
        Maximum training iterations.
    epsilon : float
        Convergence threshold.
    random_seed : int
        Random seed.
    callbacks : list, optional
        Callback objects. Each is called with ``on_fit_start(model, X)``,
        with ``on_iteration_end(model, info)`` after every epoch and with
        ``on_fit_end(model, info)``; ``info`` holds ``prototypes``,
        ``iteration`` (from 0), ``loss`` and ``max_iter``.
    use_scan : bool
        If True (default), use jax.lax.scan for training (faster, JIT-compiled,
        but runs all max_iter iterations even after convergence).
        If False, use a Python for-loop with true early stopping.
        ``patience``, ``restore_best`` and callbacks always use the Python
        loop.
    patience : int, optional
        Stop when none of the last ``patience`` epochs recorded a loss (the
        Heskes energy in the kernel distance, ``loss_history_``) below the
        lowest one before them. Default: None.
    restore_best : bool
        If True, end with the prototypes of the lowest loss in
        ``loss_history_``, the prototypes the epoch started from, and keep
        that loss in ``best_loss_``. Default: False.
    strict_distance : bool
        If True, ``fit`` raises a ValueError for a ``distance_fn`` other than
        the squared Euclidean one, instead of a warning. The training uses
        the kernel distance; ``distance_fn`` only assigns samples afterwards.
        Default: False.

    References
    ----------
    .. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
           quantization in gradient-descent learning. Neurocomputing.

    See Also
    --------
    HeskesSOM : Base class with Euclidean distance.
    """

    def __init__(self, grid_height=10, grid_width=10, kernel_sigma='median',
                 sigma_init=None, sigma_final=0.5,
                 max_iter=100, lr=0.01, epsilon=1e-6, random_seed=42,
                 distance_fn=None, callbacks=None, use_scan=True,
                 patience=None, restore_best=False,
                 strict_distance=False):
        super().__init__(
            grid_height=grid_height, grid_width=grid_width,
            sigma_init=sigma_init, sigma_final=sigma_final,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=use_scan,
            patience=patience, restore_best=restore_best,
            strict_distance=strict_distance,
        )
        self.kernel_sigma = self._check_kernel_sigma(kernel_sigma)
        self.kernel_sigma_ = None

    def _kernel_exponents(self, X, prototypes):
        """Kernel exponents :math:`\\|x - w_k\\|^2 / 2\\sigma^2`."""
        return gaussian_kernel_exponent_per_proto(
            X, prototypes, self._bandwidths(prototypes))

    def _kernel_distances(self, X, prototypes):
        """Compute kernel distances with broadcast sigma."""
        return kernel_distance_from_exponent(
            self._kernel_exponents(X, prototypes))

    def _batch_update(self, X, prototypes, h_weights):
        """Fixed point of the batch gradient of the kernel Heskes energy:
        :math:`w_k = \\sum_x h(k, c^*(x)) \\kappa(x, w_k) x /
        \\sum_x h(k, c^*(x)) \\kappa(x, w_k)`, with :math:`\\kappa` at the
        current prototypes. A prototype with no weight is kept."""
        kappa = jnp.exp(-self._kernel_exponents(X, prototypes))  # (n, k)
        weights = h_weights * kappa
        numerator = jnp.dot(weights.T, X)  # (n_protos, n_features)
        denominator = jnp.sum(weights, axis=0)[:, None]
        has_weight = denominator > jnp.finfo(denominator.dtype).tiny
        return jnp.where(
            has_weight,
            numerator / jnp.where(has_weight, denominator, 1.0),
            prototypes,
        )

    def _heskes_step(self, state, X, grid_dist_sq, sigma_init):
        """Single DK Heskes SOM training step."""
        t = state.iteration
        max_t = jnp.array(max(self.max_iter - 1, 1), dtype=jnp.float32)
        frac = t.astype(jnp.float32) / max_t

        sigma_t = sigma_init * (self.sigma_final / sigma_init) ** frac

        prototypes = state.prototypes

        # Kernel distances: (n_samples, n_protos)
        distances = self._kernel_distances(X, prototypes)

        # Neighborhood matrix: h(k, c) for all pairs — (n_protos, n_protos)
        h_matrix = jnp.exp(-grid_dist_sq / (2.0 * sigma_t ** 2))

        # Heskes BMU: c*(x) = argmin_c Σ_k h(k,c) * d_κ(x,k)
        weighted_cost = jnp.dot(distances, h_matrix)  # (n_samples, n_protos)
        bmu_indices = jnp.argmin(weighted_cost, axis=1)

        # Neighborhood weights for each sample: h(k, c*(x))
        h_weights = h_matrix[:, bmu_indices].T  # (n_samples, n_protos)

        # Batch update: w_k = Σ_x h(k,c*(x)) κ(x,w_k) x / Σ_x h(k,c*(x)) κ(x,w_k)
        new_prototypes = self._batch_update(X, prototypes, h_weights)

        # Heskes energy: E = Σ_x Σ_k h(k,c*(x)) * d_κ(x,k)
        energy = jnp.sum(h_weights * distances)

        # Convergence
        has_converged = state.converged | (
            jnp.abs(energy - state.prev_loss) < self.epsilon
        )
        frozen_prototypes = jnp.where(
            state.converged, prototypes, new_prototypes
        )
        frozen_energy = jnp.where(state.converged, state.loss, energy)

        new_state = HeskesSOMState(
            prototypes=frozen_prototypes,
            loss=frozen_energy,
            prev_loss=energy,
            converged=has_converged,
            iteration=t + 1,
        )
        return new_state, frozen_energy

    def _fit_with_python_loop(self, X, prototypes, grid_dist_sq,
                               sigma_init_val):
        """Python for-loop training with kernel distance."""
        loss_history = []
        best_loss = None
        best_prototypes = None
        self._notify_fit_start(X)

        for t in range(self.max_iter):
            start = prototypes
            frac = t / max(self.max_iter - 1, 1)
            sigma_t = sigma_init_val * (
                self.sigma_final / sigma_init_val
            ) ** frac

            distances = self._kernel_distances(X, prototypes)
            h_matrix = jnp.exp(-grid_dist_sq / (2.0 * sigma_t ** 2))

            # Heskes BMU
            weighted_cost = jnp.dot(distances, h_matrix)
            bmu_indices = jnp.argmin(weighted_cost, axis=1)

            # Neighborhood weights
            h_weights = h_matrix[:, bmu_indices].T

            # Energy, at the prototypes the winners were found for
            energy = float(jnp.sum(h_weights * distances))

            # Batch update (kernel-weighted)
            prototypes = self._batch_update(X, prototypes, h_weights)
            loss_history.append(energy)

            # the loss of an epoch is that of the prototypes it started from
            if self.restore_best and (best_loss is None or energy < best_loss):
                best_loss = energy
                best_prototypes = start

            self._notify_epoch(prototypes, t, energy)

            if t > 0 and abs(loss_history[-1] - loss_history[-2]) < self.epsilon:
                break
            if self.patience is not None and self._check_patience(loss_history, self.patience):
                break

        if self.restore_best and best_prototypes is not None:
            prototypes = best_prototypes
            self.best_loss_ = best_loss

        self.prototypes_ = prototypes
        self.n_iter_ = t + 1
        self.loss_ = loss_history[-1]
        self.loss_history_ = jnp.array(loss_history)
        self._notify_end(
            prototypes, t,
            best_loss if best_prototypes is not None else loss_history[-1])
        return self

    def bmu_map(self, X):
        """Return BMU grid coordinates using Heskes criterion with kernel distance.

        Parameters
        ----------
        X : array of shape (n, d)

        Returns
        -------
        coords : array of shape (n, 2) — (row, col) for each sample
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        distances = self._kernel_distances(X, self.prototypes_)

        grid_pos = self._grid_positions
        grid_dist_sq = jnp.sum(
            (grid_pos[:, None, :] - grid_pos[None, :, :]) ** 2, axis=2
        )
        h_matrix = jnp.exp(-grid_dist_sq / (2.0 * self.sigma_final ** 2))
        weighted_cost = jnp.dot(distances, h_matrix)
        bmu_indices = jnp.argmin(weighted_cost, axis=1)
        return self._grid_positions[bmu_indices]

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp['kernel_sigma'] = self.kernel_sigma
        return hp
