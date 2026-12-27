"""
Bandwidth of the unsupervised Gaussian kernel models.

DKNeuralGas, DKKohonenSOM and DKHeskesSOM share one bandwidth
:math:`\\sigma` between all prototypes. A sample pulls a prototype with
the weight :math:`\\kappa(x, w) = \\exp(-\\|x - w\\|^2 / 2\\sigma^2)`, so
:math:`\\sigma` has to be of the size of the distances in the data. For
:math:`d` standardised, independent features two samples are at a squared
distance of :math:`2d` on average. With :math:`\\sigma = 1` that is a
weight of about :math:`e^{-d}`, and in 20 dimensions a prototype that
starts on a sample stays there.
"""

import math

import jax.numpy as jnp

from prosemble.core.distance import estimate_sigma


class KernelBandwidthMixin:
    """The setting ``kernel_sigma`` and the bandwidth it gives in ``fit``."""

    _fitted_array_names = ('kernel_sigma_',)
    _training_distance = 'the Gaussian kernel distance'

    @staticmethod
    def _check_kernel_sigma(kernel_sigma):
        if isinstance(kernel_sigma, str):
            valid = kernel_sigma == 'median'
        else:
            valid = math.isfinite(kernel_sigma) and kernel_sigma > 0
        if not valid:
            raise ValueError(
                "kernel_sigma must be 'median' or a positive number, "
                f"got {kernel_sigma!r}."
            )
        return kernel_sigma

    def _set_bandwidth(self, X):
        """Take ``kernel_sigma``, or measure it on the training data.

        The median is that of the distances between pairs of samples. If
        it is zero, because most pairs coincide, the root mean square of
        the distances is used, and 1 for data that are all the same point.
        """
        if self.kernel_sigma != 'median':
            sigma = float(self.kernel_sigma)
        else:
            centred = X - jnp.mean(X, axis=0)
            sigma = estimate_sigma(centred)
            if not sigma > 0:
                sigma = math.sqrt(2.0 * float(jnp.mean(jnp.sum(centred ** 2, axis=1)))) or 1.0
        self.kernel_sigma_ = jnp.asarray(sigma, dtype=jnp.float32)

    def fit(self, X):
        """Fit the model; ``kernel_sigma='median'`` is measured on ``X``."""
        X = jnp.asarray(X, dtype=jnp.float32)
        self._set_bandwidth(X)
        return super().fit(X)

    def _bandwidths(self, prototypes):
        """The bandwidth once per prototype."""
        # a model saved by 2.5.0 has the setting, a number, and no
        # fitted bandwidth
        sigma = self.kernel_sigma if self.kernel_sigma_ is None else self.kernel_sigma_
        return jnp.full(prototypes.shape[0], sigma, dtype=prototypes.dtype)

    #: Read by the compiled loop, see :mod:`prosemble.core.compiled`.
    _fit_constant_names = ('kernel_sigma_',)

    def _trace_key(self):
        sigma = None if self.kernel_sigma_ is None else float(self.kernel_sigma_)
        return super()._trace_key() + (sigma,)
