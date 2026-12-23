"""
Winner decisions of kernel prototype models.

The Gaussian kernel distance is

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

The distances of the exponential kernel models have the same problem at
the other end: they grow without bound, and the term that is common to all
prototypes hides the rest. Their winners are taken on scores of their own.
"""

import jax
import jax.numpy as jnp

from prosemble.core.competitions import wtac
from prosemble.core.kernel import (
    exponential_kernel_winner_score, kernel_distance_from_exponent,
)


class KernelWinnerMixin:
    """Nearest-prototype decisions on a score that orders the prototypes
    as the kernel distance does, without its rounding.

    Subclasses implement ``_winner_score(X)``, shape
    (n_samples, n_prototypes).
    """

    def _winner_score(self, X):
        """Score of the fitted model, smallest at the nearest prototype."""
        raise NotImplementedError

    def predict(self, X):
        """Predict class labels: the label of the nearest prototype in the
        kernel distance.

        The nearest prototype is found on ``_winner_score``, which orders
        the prototypes as the kernel distance does but does not round to
        a constant far from the prototypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : array of shape (n_samples,)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return wtac(self._winner_score(X), self.prototype_labels_)

    def prototype_win_ratios(self, X, y):
        """Fraction of samples that each prototype wins and classifies
        correctly; the winner is the nearest prototype in the kernel
        distance, found on ``_winner_score`` as in ``predict``.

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
        nearest = jnp.argmin(self._winner_score(X), axis=1)
        correct = self.prototype_labels_[nearest] == y
        n_protos = self.prototypes_.shape[0]
        wins = jnp.sum(
            jax.nn.one_hot(nearest, n_protos) * correct[:, None], axis=0)
        return wins / len(X)


class GaussianKernelWinnerMixin(KernelWinnerMixin):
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

    def _winner_score(self, X):
        return self._kernel_exponent(X)


class ExponentialKernelWinnerMixin(KernelWinnerMixin):
    """Decisions of the models with the exponential kernel
    :math:`e^{x^T \\hat\\Lambda w}`, on
    :func:`~prosemble.core.kernel.exponential_kernel_winner_score`."""

    def _winner_score(self, X):
        return exponential_kernel_winner_score(
            X, self.prototypes_, self.omega_hat_)


class TangentExponentialKernelWinnerMixin(KernelWinnerMixin):
    """Decisions of the Riemannian models with the distance
    :math:`e^{q_k(x)} - 1`, where :math:`q_k(x) \\geq 0` is a quadratic
    form of the tangent vector at the prototype.

    The distance is computed with :math:`q_k` limited to 20, so that the
    exponential does not overflow; beyond that all distances are equal.
    It increases with :math:`q_k`, so the winner is taken on :math:`q_k`.
    Subclasses implement ``_tangent_exponent(X)``, the :math:`q_k(x)` of the
    fitted model, shape (n_samples, n_prototypes).
    """

    def _tangent_exponent(self, X):
        raise NotImplementedError

    def _winner_score(self, X):
        return self._tangent_exponent(X)

    def _compute_distances_for_rejection(self, X):
        """Distances between ``X`` and the prototypes under the trained
        model. ``predict_proba`` and the confidence of the reject option
        use them."""
        exponent = jnp.clip(self._tangent_exponent(X), None, 20.0)
        return jnp.maximum(jnp.exp(exponent) - 1.0, 0.0)
