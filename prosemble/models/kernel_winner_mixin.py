"""
Winner decisions of Gaussian kernel prototype models.

The Gaussian kernel distance of these models is

.. math::

    d_\\kappa^2(x, w_k) = 2\\left(1 - e^{-s_k(x)}\\right),

with an exponent :math:`s_k(x) \\geq 0` (the squared Euclidean,
relevance-weighted or tangent distance divided by
:math:`2\\sigma_k^2`). In float32, :math:`e^{-s_k}` falls below half a
unit in the last place of 1 once :math:`s_k` exceeds about 17, and the
distance rounds to exactly 2: a sample far from every prototype is at
the same distance from all of them, and the winner would be the first
prototype whatever the data. Since :math:`2(1 - e^{-s})` is strictly
increasing in :math:`s` and the same function for every prototype,

.. math::

    \\arg\\min_k d_\\kappa^2(x, w_k) = \\arg\\min_k s_k(x)

in exact arithmetic, so the winner is taken on the exponent, which does
not saturate. The distances themselves, and everything computed from
them (``predict_proba``, the confidence of the reject option), are
unchanged.
"""

import jax
import jax.numpy as jnp

from prosemble.core.competitions import wtac
from prosemble.core.kernel import kernel_distance_from_exponent


class GaussianKernelWinnerMixin:
    """Nearest-prototype decisions on the exponent of a Gaussian kernel.

    Subclasses implement ``_kernel_exponent(X)``, the exponents
    :math:`s_k(x)` of shape (n_samples, n_prototypes) of the fitted
    model; the kernel distances :math:`2(1 - e^{-s_k})` follow from them.
    """

    def _kernel_exponent(self, X):
        """Exponents :math:`s_k(x)` of the fitted model, shape
        (n_samples, n_prototypes)."""
        raise NotImplementedError

    def _compute_distances_for_rejection(self, X):
        """Kernel distances :math:`2(1 - e^{-s_k})` of the fitted model.
        ``predict_proba`` and the confidence of the reject option use
        them."""
        return kernel_distance_from_exponent(self._kernel_exponent(X))

    def predict(self, X):
        """Predict class labels: the label of the nearest prototype in the
        kernel distance.

        The nearest prototype is found on the kernel exponent, which
        orders the prototypes as the kernel distance does but does not
        round to a constant far from the prototypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : array of shape (n_samples,)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return wtac(self._kernel_exponent(X), self.prototype_labels_)

    def prototype_win_ratios(self, X, y):
        """Fraction of samples that each prototype wins and classifies
        correctly; the winner is the nearest prototype in the kernel
        distance, found on the kernel exponent as in ``predict``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        win_ratios : array of shape (n_prototypes,)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        y = self._encode_y(y)
        nearest = jnp.argmin(self._kernel_exponent(X), axis=1)
        correct = self.prototype_labels_[nearest] == y
        n_protos = self.prototypes_.shape[0]
        wins = jnp.sum(
            jax.nn.one_hot(nearest, n_protos) * correct[:, None], axis=0)
        return wins / len(X)
