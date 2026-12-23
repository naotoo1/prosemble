"""
Differentiating Kernel Neural Gas (DKNeuralGas).

Neural Gas with Gaussian kernel distance in feature space:

.. math::

    d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(
        -\\frac{\\|x - w_k\\|^2}{2\\sigma^2}
    \\right)\\right)

The prototypes follow the gradient of this distance [1]_, eq. (2.6),
:math:`\\Delta w_k = -\\varepsilon\\, h_\\lambda(\\text{rank}_k)\\,
\\partial d_\\kappa^2(x, w_k) / \\partial w_k`. For the Gaussian kernel
this is the neural gas step multiplied by the kernel value, so a sample
far from a prototype (in units of :math:`\\sigma`) hardly moves it.
The kernel bandwidth :math:`\\sigma` is set before training and not learned.
Prototypes live in the original data space.

References
----------
.. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
       quantization in gradient-descent learning. Neurocomputing.
"""

import jax.numpy as jnp

from prosemble.models.kernel_bandwidth import KernelBandwidthMixin
from prosemble.models.neural_gas import NeuralGas
from prosemble.core.kernel import kernel_distance_squared_per_proto


class DKNeuralGas(KernelBandwidthMixin, NeuralGas):
    """Differentiating Kernel Neural Gas.

    Neural gas whose distance is the Gaussian kernel distance
    :math:`d_\\kappa^2(x, w) = 2(1 - \\kappa(x, w))`,
    :math:`\\kappa(x, w) = \\exp(-\\|x - w\\|^2 / 2\\sigma^2)`. The distance
    ranks the prototypes, and the prototypes descend along its gradient
    [1]_, eq. (2.6):

    .. math::

        w_k \\leftarrow w_k + \\varepsilon \\cdot h_\\lambda(\\text{rank}_k)
        \\cdot \\kappa(x, w_k) \\cdot (x - w_k)

    The gradient of :math:`d_\\kappa^2` is
    :math:`-(2/\\sigma^2)\\,\\kappa(x, w_k)\\,(x - w_k)`; its constant
    :math:`2/\\sigma^2` is taken into the learning rate
    :math:`\\varepsilon`, so that ``lr_init`` and ``lr_final`` keep their
    meaning for every bandwidth and the model becomes :class:`NeuralGas`
    as :math:`\\sigma \\to \\infty`. The factor :math:`\\kappa` makes
    samples far from a prototype, such as outliers, pull it less.
    ``update='batch'`` takes one step per epoch along the mean of the
    same weighted differences. The kernel bandwidth :math:`\\sigma` is
    set before training and not learned, and the prototypes live in the
    original data space.

    Parameters
    ----------
    kernel_sigma : 'median' or float
        Gaussian kernel bandwidth. 'median' (default): the median distance
        between the training samples, measured in ``fit`` (on a fixed
        random 1000 of them for larger data). The value used is
        ``kernel_sigma_``.
    n_prototypes : int
        Number of prototypes/nodes.
    lr_init : float
        Initial learning rate.
    lr_final : float
        Final learning rate.
    lambda_init : float, optional
        Initial neighborhood range.
    lambda_final : float
        Final neighborhood range.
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
        neural gas energy in the kernel distance, ``loss_history_``) below
        the lowest one before them. Default: None.
    restore_best : bool
        If True, end with the prototypes of the lowest loss in
        ``loss_history_``, the prototypes the epoch started from, and keep
        that loss in ``best_loss_``. The range :math:`\\lambda` shrinks
        during training, so this compares energies of different ranges.
        Default: False.
    update : {'online', 'batch'}
        One prototype update per sample (default) or one step per epoch,
        see :class:`NeuralGas`.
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
    NeuralGas : Base class with Euclidean distance.
    """

    def __init__(self, n_prototypes, kernel_sigma='median', lr_init=0.5,
                 lr_final=0.01, lambda_init=None, lambda_final=0.01,
                 max_iter=100, lr=0.01, epsilon=1e-6, random_seed=42,
                 distance_fn=None, callbacks=None, use_scan=True,
                 patience=None, restore_best=False, update='online',
                 strict_distance=False):
        super().__init__(
            n_prototypes=n_prototypes, lr_init=lr_init, lr_final=lr_final,
            lambda_init=lambda_init, lambda_final=lambda_final,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=use_scan,
            patience=patience, restore_best=restore_best, update=update,
            strict_distance=strict_distance,
        )
        self.kernel_sigma = self._check_kernel_sigma(kernel_sigma)
        self.kernel_sigma_ = None

    def _kernel_distances(self, X, prototypes):
        """Compute kernel distances with broadcast sigma."""
        return kernel_distance_squared_per_proto(
            X, prototypes, self._bandwidths(prototypes))

    def _distances(self, X, prototypes):
        """Kernel distances rank the prototypes."""
        return self._kernel_distances(X, prototypes)

    def _step_weights(self, distances, lam):
        """Neighbourhood times the kernel value, kappa = 1 - d_kappa^2 / 2."""
        return self._neighbourhood(distances, lam) * (1.0 - 0.5 * distances)

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp['kernel_sigma'] = self.kernel_sigma
        return hp
