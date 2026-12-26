"""
JAX-based kernel functions for kernel clustering methods.

This module provides GPU-accelerated kernel computations using JAX.
"""

import jax.numpy as jnp
import chex
from jax import jit
from functools import partial

from .distance import _safe_sqrt


@jit
def gaussian_kernel(x: chex.Array, y: chex.Array, sigma: float) -> chex.Array:
    """
    Compute Gaussian (RBF) kernel between two vectors.

    :math:`K(x, y) = \\exp(-\\|x - y\\|^2 / (2\\sigma^2))`

    Args:
        x: First vector, shape (n_features,)
        y: Second vector, shape (n_features,)
        sigma: Kernel bandwidth parameter

    Returns:
        Kernel value (scalar)
    """
    diff = x - y
    sq_norm = jnp.sum(diff * diff)
    return jnp.exp(-sq_norm / (2.0 * sigma ** 2))


@jit
def batch_gaussian_kernel(
    X: chex.Array, Y: chex.Array, sigma: float
) -> chex.Array:
    """
    Compute Gaussian kernel between two sets of vectors.

    Args:
        X: First set of vectors, shape (n_samples, n_features)
        Y: Second set of vectors, shape (m_samples, n_features)
        sigma: Kernel bandwidth parameter

    Returns:
        Kernel matrix, shape (n_samples, m_samples)
        K[i, j] = K(X[i], Y[j])
    """
    # Compute squared Euclidean distances
    X_sq = jnp.sum(X ** 2, axis=1, keepdims=True)  # (n_samples, 1)
    Y_sq = jnp.sum(Y ** 2, axis=1, keepdims=True)  # (m_samples, 1)

    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    sq_distances = X_sq + Y_sq.T - 2.0 * (X @ Y.T)  # (n_samples, m_samples)

    # Ensure non-negative (numerical stability)
    sq_distances = jnp.maximum(sq_distances, 0.0)

    # Compute kernel
    K = jnp.exp(-sq_distances / (2.0 * sigma ** 2))

    return K


@jit
def kernel_distance_squared(
    X: chex.Array, Y: chex.Array, sigma: float
) -> chex.Array:
    """
    Compute squared distance in feature space.

    For Gaussian kernel: :math:`\\|\\phi(x) - \\phi(y)\\|^2 = K(x,x) + K(y,y) - 2K(x,y) = 2(1 - K(x,y))`,
    since :math:`K(x,x) = 1`.

    Args:
        X: First set of vectors, shape (n_samples, n_features)
        Y: Second set of vectors, shape (m_samples, n_features)
        sigma: Kernel bandwidth parameter

    Returns:
        Squared distances in feature space, shape (n_samples, m_samples)
    """
    K = batch_gaussian_kernel(X, Y, sigma)
    return 2.0 * (1.0 - K)


@jit
def kernel_distance(
    X: chex.Array, Y: chex.Array, sigma: float
) -> chex.Array:
    """
    Compute distance in feature space.

    Args:
        X: First set of vectors, shape (n_samples, n_features)
        Y: Second set of vectors, shape (m_samples, n_features)
        sigma: Kernel bandwidth parameter

    Returns:
        Distances in feature space, shape (n_samples, m_samples)
    """
    D_sq = kernel_distance_squared(X, Y, sigma)
    return _safe_sqrt(D_sq)


@jit
def kernel_distance_squared_per_proto(
    X: chex.Array, W: chex.Array, sigmas: chex.Array
) -> chex.Array:
    """
    Squared kernel distance with per-prototype bandwidth.

    .. math::

        d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(-\\frac{\\|x - w_k\\|^2}{2\\sigma_k^2}\\right)\\right)

    Each prototype :math:`w_k` has its own bandwidth :math:`\\sigma_k`.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).

    Returns:
        Squared distances in feature space, shape (n_samples, n_prototypes).

    References
    ----------
    .. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
           quantization in gradient-descent learning. Neurocomputing.
    """
    return kernel_distance_from_exponent(
        gaussian_kernel_exponent_per_proto(X, W, sigmas))


@jit
def kernel_distance_squared_relevance(
    X: chex.Array, W: chex.Array, sigmas: chex.Array,
    relevances: chex.Array
) -> chex.Array:
    """
    Squared kernel distance with relevance weighting and per-prototype bandwidth.

    .. math::

        d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(-\\frac{\\sum_j \\lambda_j (x_j - w_{kj})^2}{2\\sigma_k^2}\\right)\\right)

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).
        relevances: Normalized relevance weights, shape (n_features,).

    Returns:
        Squared distances in feature space, shape (n_samples, n_prototypes).

    References
    ----------
    .. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
           quantization in gradient-descent learning. Neurocomputing.
    """
    return kernel_distance_from_exponent(
        gaussian_kernel_exponent_relevance(X, W, sigmas, relevances))


def _exponential_kernel_terms(X, W, omega_hat):
    """The exponents :math:`x^T \\hat\\Lambda x`, :math:`w^T \\hat\\Lambda w`
    and :math:`x^T \\hat\\Lambda w` of the exponential kernel distance,
    shapes (n,), (p,) and (n, p)."""
    # Λ̂ = Ω̂ Ω̂^T  (d, d)
    lambda_hat = jnp.dot(omega_hat, omega_hat.T)

    # x^T Λ̂ x for all samples: (n,)
    Lx = jnp.dot(X, lambda_hat)              # (n, d)
    xLx = jnp.sum(X * Lx, axis=1)            # (n,)

    # w^T Λ̂ w for all prototypes: (p,)
    Lw = jnp.dot(W, lambda_hat)              # (p, d)
    wLw = jnp.sum(W * Lw, axis=1)            # (p,)

    # x^T Λ̂ w for all (n, p) pairs: (n, p)
    xLw = jnp.dot(Lx, W.T)                   # (n, p)
    return xLx, wLw, xLw


@jit
def exponential_kernel_distance_squared(
    X: chex.Array, W: chex.Array, omega_hat: chex.Array
) -> chex.Array:
    """
    Squared distance in exponential kernel feature space.

    Uses the exponential kernel :math:`\\kappa_{\\exp}(v, w, \\hat\\Lambda) = \\exp(v^T \\hat\\Lambda w)`
    where :math:`\\hat\\Lambda = \\hat\\Omega \\hat\\Omega^T`.

    .. math::

        d_\\kappa^2(x, w) = \\exp(x^T \\hat\\Lambda x)
                          + \\exp(w^T \\hat\\Lambda w)
                          - 2 \\exp(x^T \\hat\\Lambda w)

    Note: :math:`\\kappa(v, v) \\neq 1` for the exponential kernel, so the
    full three-term formula is required (not the 2(1-K) simplification).

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        omega_hat: Transformation matrix, shape (n_features, latent_dim).
            The kernel matrix is :math:`\\hat\\Lambda = \\hat\\Omega \\hat\\Omega^T`.

    Returns:
        Squared distances in feature space, shape (n_samples, n_prototypes).

    References
    ----------
    .. [1] Villmann, T., Haase, S., & Kaden, M. (2015). Kernelized vector
           quantization in gradient-descent learning. Neurocomputing.
    """
    xLx, wLw, xLw = _exponential_kernel_terms(X, W, omega_hat)

    # d_κ²(x, w) = exp(x^T Λ̂ x) + exp(w^T Λ̂ w) - 2·exp(x^T Λ̂ w)
    distances = (jnp.exp(xLx[:, None])
                 + jnp.exp(wLw[None, :])
                 - 2.0 * jnp.exp(xLw))

    return jnp.maximum(distances, 0.0)


@jit
def exponential_kernel_winner_score(
    X: chex.Array, W: chex.Array, omega_hat: chex.Array
) -> chex.Array:
    """Score that orders the prototypes as the exponential kernel distance.

    In :math:`d_\\kappa^2(x, w_k) = e^{x^T \\hat\\Lambda x} +
    e^{w_k^T \\hat\\Lambda w_k} - 2 e^{x^T \\hat\\Lambda w_k}` the first
    term is the same for every prototype. For a sample far from all of
    them it is so large that the other two are lost in float32: the
    distances are equal, or overflow. The nearest prototype is the one with
    the smallest

    .. math::

        g_k = e^{w_k^T \\hat\\Lambda w_k} - 2 e^{x^T \\hat\\Lambda w_k} + 1,

    and :math:`\\operatorname{arsinh}(g_k)`, which increases with
    :math:`g_k`, can be computed from the exponents without overflow.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        omega_hat: Transformation matrix, shape (n_features, latent_dim).

    Returns:
        Scores :math:`\\operatorname{arsinh}(g_k)`, shape
        (n_samples, n_prototypes). Only their order in a row has a meaning.
    """
    _, wLw, xLw = _exponential_kernel_terms(X, W, omega_hat)
    a, b = jnp.broadcast_arrays(wLw[None, :], xLw)
    small = jnp.maximum(a, b) < 40.0
    a_s, b_s = jnp.where(small, a, 0.0), jnp.where(small, b, 0.0)
    near = jnp.arcsinh(jnp.expm1(a_s) - 2.0 * jnp.expm1(b_s))
    # above, the 1 is lost in g, and arsinh(g) = sign(g) log(2|g|) with
    # log|e^a - e^c| = max(a, c) + log(1 - e^-|a - c|), c = b + log 2
    c = b + jnp.log(2.0)
    gap = jnp.maximum(jnp.abs(a - c), jnp.finfo(a.dtype).eps)
    log_g = jnp.maximum(a, c) + jnp.log(-jnp.expm1(-gap))
    far = jnp.where(a > c, 1.0, -1.0) * (log_g + jnp.log(2.0))
    return jnp.where(small, near, far)


@jit
def kernel_distance_squared_matrix(
    X: chex.Array, W: chex.Array, sigmas: chex.Array, omega: chex.Array
) -> chex.Array:
    """
    Squared kernel distance of a Gaussian kernel with an adaptive matrix.

    The kernel is the Gaussian kernel after a linear map,
    :math:`\\kappa(x, w_k) = \\exp(-\\|\\Omega^T (x - w_k)\\|^2 /
    2\\sigma_k^2)`, so that

    .. math::

        d_\\kappa^2(x, w_k) = 2\\left(1 - \\exp\\left(
            -\\frac{(x - w_k)^T \\Lambda (x - w_k)}{2\\sigma_k^2}
        \\right)\\right), \\qquad \\Lambda = \\Omega \\Omega^T.

    It stays in [0, 2] for every :math:`\\Omega`.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).
        omega: Linear map, shape (n_features, latent_dim) if shared by
            all prototypes, or (n_prototypes, n_features, latent_dim) with
            one map per prototype.

    Returns:
        Squared distances in feature space, shape (n_samples, n_prototypes).
    """
    return kernel_distance_from_exponent(
        gaussian_kernel_exponent_matrix(X, W, sigmas, omega))


# ---------------------------------------------------------------------------
# Exponents of the Gaussian kernel distances
# ---------------------------------------------------------------------------
#
# The Gaussian kernel distances below all have the form
# d_k = 2 (1 - exp(-s_k)) with an exponent s_k >= 0. In float32,
# exp(-s_k) is below half a unit in the last place of 1 once s_k exceeds
# about 17, and d_k rounds to exactly 2.0: a sample far from every
# prototype is then at the same distance from all of them. Since
# 2 (1 - exp(-s)) is strictly increasing in s and the same function for
# every prototype, argmin_k d_k = argmin_k s_k in exact arithmetic, so
# winner decisions are taken on the exponent, which does not saturate.


def kernel_distance_from_exponent(exponent: chex.Array) -> chex.Array:
    """Gaussian kernel distance :math:`d = 2(1 - e^{-s})` from its exponent.

    Args:
        exponent: Exponent :math:`s \\geq 0` of the Gaussian kernel.

    Returns:
        Squared distances in feature space, same shape, values in [0, 2].
    """
    return 2.0 * (1.0 - jnp.exp(-exponent))


@jit
def gaussian_kernel_exponent_per_proto(
    X: chex.Array, W: chex.Array, sigmas: chex.Array
) -> chex.Array:
    """Exponent :math:`s_k = \\|x - w_k\\|^2 / 2\\sigma_k^2` of the
    Gaussian kernel with per-prototype bandwidth.

    :func:`kernel_distance_squared_per_proto` is
    :math:`2(1 - e^{-s_k})`. The nearest prototype in the kernel distance
    is the one with the smallest exponent; unlike the distance, the
    exponent does not round to a constant far from the prototypes.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).

    Returns:
        Exponents, shape (n_samples, n_prototypes).
    """
    diff = X[:, None, :] - W[None, :, :]          # (n, p, d)
    sq_norms = jnp.sum(diff ** 2, axis=2)          # (n, p)
    return sq_norms / (2.0 * sigmas[None, :] ** 2)


@jit
def gaussian_kernel_exponent_relevance(
    X: chex.Array, W: chex.Array, sigmas: chex.Array,
    relevances: chex.Array
) -> chex.Array:
    """Exponent :math:`s_k = \\sum_j \\lambda_j (x_j - w_{kj})^2 /
    2\\sigma_k^2` of the relevance-weighted Gaussian kernel, see
    :func:`gaussian_kernel_exponent_per_proto`.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).
        relevances: Normalized relevance weights, shape (n_features,).

    Returns:
        Exponents, shape (n_samples, n_prototypes).
    """
    diff = X[:, None, :] - W[None, :, :]                              # (n, p, d)
    weighted_sq = jnp.sum(relevances[None, None, :] * diff ** 2, axis=2)  # (n, p)
    return weighted_sq / (2.0 * sigmas[None, :] ** 2)


@jit
def gaussian_kernel_exponent_matrix(
    X: chex.Array, W: chex.Array, sigmas: chex.Array, omega: chex.Array
) -> chex.Array:
    """Exponent :math:`s_k = \\|\\Omega^T (x - w_k)\\|^2 / 2\\sigma_k^2`
    of the Gaussian kernel after a linear map, see
    :func:`gaussian_kernel_exponent_per_proto`.

    Args:
        X: Data matrix, shape (n_samples, n_features).
        W: Prototype matrix, shape (n_prototypes, n_features).
        sigmas: Per-prototype bandwidths, shape (n_prototypes,).
        omega: Linear map, shape (n_features, latent_dim), or
            (n_prototypes, n_features, latent_dim) with one per prototype.

    Returns:
        Exponents, shape (n_samples, n_prototypes).
    """
    diff = X[:, None, :] - W[None, :, :]                              # (n, p, d)
    if omega.ndim == 3:
        projected = jnp.einsum('npd,pdl->npl', diff, omega)
    else:
        projected = jnp.einsum('npd,dl->npl', diff, omega)
    sq = jnp.sum(projected ** 2, axis=2)                              # (n, p)
    return sq / (2.0 * sigmas[None, :] ** 2)
