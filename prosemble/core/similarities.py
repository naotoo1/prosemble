"""
Similarity functions for prototype-based learning.

Similarities are the dual of distances: higher values indicate
closer/more similar points.
"""

import jax.numpy as jnp
from jax import jit


@jit
def gaussian_similarity(distances_sq, variance=1.0):
    r"""Convert squared distances to Gaussian similarities.

    :math:`s(d) = \exp(-d^2 / (2 \cdot \text{variance}))`

    Parameters
    ----------
    distances_sq : array
        Squared distances.
    variance : float
        Variance (sigma^2) of the Gaussian.

    Returns
    -------
    array
        Similarity values in (0, 1].
    """
    return jnp.exp(-distances_sq / (2.0 * variance))


@jit
def cosine_similarity_matrix(X, Y):
    r"""Pairwise cosine similarity between rows of X and Y.

    :math:`\cos(x, y) = \frac{x \cdot y}{\|x\| \cdot \|y\|}`

    Parameters
    ----------
    X : array of shape (n, d)
    Y : array of shape (m, d)

    Returns
    -------
    array of shape (n, m)
        Cosine similarities in [-1, 1].
    """
    # Norms, bounded from below before the square root: the root has no
    # derivative at zero, and a zero row gave a NaN gradient.
    eps = jnp.finfo(X.dtype).eps
    norm_X = jnp.sqrt(jnp.maximum(jnp.sum(X ** 2, axis=1, keepdims=True), eps ** 2))
    norm_Y = jnp.sqrt(jnp.maximum(jnp.sum(Y ** 2, axis=1, keepdims=True), eps ** 2))

    # Dot product matrix / outer product of norms
    dot_product = X @ Y.T  # (n, m)
    norm_product = norm_X @ norm_Y.T  # (n, m)

    return dot_product / norm_product


@jit
def euclidean_similarity(X, Y, variance=1.0):
    """Pairwise Euclidean similarity (Gaussian of Euclidean distance).

    Parameters
    ----------
    X : array of shape (n, d)
    Y : array of shape (m, d)
    variance : float
        Variance of the Gaussian kernel.

    Returns
    -------
    array of shape (n, m)
        Similarity values in (0, 1].
    """
    diff = X[:, None, :] - Y[None, :, :]  # (n, m, d)
    dist_sq = jnp.sum(diff ** 2, axis=2)  # (n, m)
    return jnp.exp(-dist_sq / (2.0 * variance))


@jit
def rank_scaled_gaussian(distances, lambd=1.0):
    """Rank-scaled Gaussian similarity.

    A Gaussian of the distance whose decay rate shrinks with the rank of
    the prototype. The nearest prototype (rank 0) gets :math:`\\exp(-d)`;
    the further down a prototype is in the ranking, the flatter its
    response, and for a high rank the value approaches 1 whatever the
    distance. The values of one row are therefore not ordered like the
    distances: use it where a response that fades out with the rank is
    wanted, not as a measure of closeness.

    .. math::

        s(d, r) = \\exp(-\\exp(-r / \\lambda) \\cdot d)

    where *r* is the rank of each distance (0 = closest).

    Parameters
    ----------
    distances : array of shape (n, m)
        Distance matrix (non-negative).
    lambd : float
        Rank decay parameter. For a large value every prototype gets
        nearly :math:`\\exp(-d)`; for a small value only the nearest
        does and the values of the others are close to 1.

    Returns
    -------
    array of shape (n, m)
        Rank-scaled similarity values in (0, 1].
    """
    order = jnp.argsort(distances, axis=1)
    ranks = jnp.argsort(order, axis=1).astype(distances.dtype)
    return jnp.exp(-jnp.exp(-ranks / lambd) * distances)
