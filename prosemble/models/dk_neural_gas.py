"""
Differentiating Kernel Neural Gas (DKNeuralGas).

Neural Gas with Gaussian kernel distance in feature space:

.. math::

    d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(
        -\\frac{\\|x - w_k\\|^2}{2\\sigma^2}
    \\right)\\right)

The kernel bandwidth :math:`\\sigma` is a fixed hyperparameter.
All other NG mechanics (ranking, neighborhood, exponential decay)
remain unchanged. Prototypes live in the original data space.

References
----------
.. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
       quantization in gradient-descent learning. Neurocomputing.
"""

import jax.numpy as jnp

from prosemble.models.neural_gas import NeuralGas
from prosemble.core.kernel import kernel_distance_squared_per_proto


class DKNeuralGas(NeuralGas):
    """Differentiating Kernel Neural Gas.

    Neural Gas with Gaussian kernel distance for ranking. The kernel
    bandwidth :math:`\\sigma` is a fixed hyperparameter (not learned).
    The competitive Hebbian update rule operates in the original data
    space — only the distance metric changes.

    Parameters
    ----------
    kernel_sigma : float
        Gaussian kernel bandwidth. Default: 1.0.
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
        Callback objects.
    use_scan : bool
        If True (default), use jax.lax.scan for training.
    patience : int, optional
        Epochs with no improvement before early stopping.
    restore_best : bool
        If True, restore best parameters after training.
    update : {'online', 'batch'}
        One prototype update per sample (default) or one step per epoch,
        see :class:`NeuralGas`.

    References
    ----------
    .. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
           quantization in gradient-descent learning. Neurocomputing.

    See Also
    --------
    NeuralGas : Base class with Euclidean distance.
    """

    def __init__(self, n_prototypes, kernel_sigma=1.0, lr_init=0.5,
                 lr_final=0.01, lambda_init=None, lambda_final=0.01,
                 max_iter=100, lr=0.01, epsilon=1e-6, random_seed=42,
                 distance_fn=None, callbacks=None, use_scan=True,
                 patience=None, restore_best=False, update='online'):
        super().__init__(
            n_prototypes=n_prototypes, lr_init=lr_init, lr_final=lr_final,
            lambda_init=lambda_init, lambda_final=lambda_final,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=use_scan,
            patience=patience, restore_best=restore_best, update=update,
        )
        self.kernel_sigma = kernel_sigma

    def _kernel_distances(self, X, prototypes):
        """Compute kernel distances with broadcast sigma."""
        sigmas = jnp.full(prototypes.shape[0], self.kernel_sigma)
        return kernel_distance_squared_per_proto(X, prototypes, sigmas)

    def _distances(self, X, prototypes):
        """Kernel distances rank the prototypes."""
        return self._kernel_distances(X, prototypes)

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp['kernel_sigma'] = self.kernel_sigma
        return hp
