"""
Riemannian manifold primitives for prototype learning.

Provides geodesic distance, exponential map, and logarithmic map
for manifolds commonly arising in machine learning:

- SO(n): Special orthogonal group (rotation matrices)
- SPD(n): Symmetric positive definite matrices
- Grassmannian Gr(n, k): k-dimensional subspaces of R^n
- HyperbolicPoincare(d): Poincare ball model of hyperbolic space

All operations are JIT-compilable and vmap-compatible.

References
----------
Schwarz, Psenickova, Villmann, Röhrbein (2026).
Topology-Preserving Prototype Learning on Riemannian Manifolds.
ESANN 2026.

Ganea, O., Becigneul, G., & Hofmann, T. (2018). Hyperbolic Neural
Networks. NeurIPS 2018.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl


# ---------------------------------------------------------------------------
# Matrix utilities
# ---------------------------------------------------------------------------

def logm_safe(A):
    """Matrix logarithm via funm, with numerical safety.

    Uses JAX's ``funm`` to compute logm. For complex eigenvalues
    (e.g. rotation matrices), operates in complex domain and returns
    the real part.

    Parameters
    ----------
    A : array of shape (..., n, n)

    Returns
    -------
    logA : array of shape (..., n, n)
    """
    return jsl.funm(A.astype(jnp.complex64), jnp.log).real


def _eigenvalue_floor(eigvals, factor):
    """Lower bound for the eigenvalues of an SPD matrix.

    The bound is ``factor`` times the largest eigenvalue. The geometry of
    SPD matrices does not depend on their scale (the distance between
    ``c A`` and ``c B`` is that between ``A`` and ``B``), so a bound has to
    scale with the matrix; a fixed number would act on small matrices only.
    """
    largest = jnp.max(eigvals, axis=-1, keepdims=True)
    floor = jnp.maximum(factor * largest, jnp.finfo(eigvals.dtype).tiny)
    return jax.lax.stop_gradient(floor)


def sqrt_spd(A):
    """Matrix square root for symmetric positive definite matrices.

    Uses eigendecomposition: :math:`A^{1/2} = V \\operatorname{diag}(\\sqrt{\\lambda}) V^T`.

    Parameters
    ----------
    A : array of shape (n, n), symmetric positive definite

    Returns
    -------
    A_sqrt : array of shape (n, n)
    """
    eigvals, eigvecs = jnp.linalg.eigh(A)
    eigvals = jnp.maximum(eigvals, _eigenvalue_floor(eigvals, 1e-10))
    return eigvecs @ jnp.diag(jnp.sqrt(eigvals)) @ eigvecs.T


def inv_sqrt_spd(A):
    """Inverse matrix square root for symmetric positive definite matrices.

    Uses eigendecomposition: :math:`A^{-1/2} = V \\operatorname{diag}(1/\\sqrt{\\lambda}) V^T`.

    Parameters
    ----------
    A : array of shape (n, n), symmetric positive definite

    Returns
    -------
    A_inv_sqrt : array of shape (n, n)
    """
    eigvals, eigvecs = jnp.linalg.eigh(A)
    eigvals = jnp.maximum(eigvals, _eigenvalue_floor(eigvals, 1e-10))
    return eigvecs @ jnp.diag(1.0 / jnp.sqrt(eigvals)) @ eigvecs.T


# ---------------------------------------------------------------------------
# SO(n) — Special Orthogonal Group
# ---------------------------------------------------------------------------

class SO:
    r"""Special orthogonal group SO(n): rotation matrices.

    Points are :math:`n \times n` orthogonal matrices with det = +1.
    Geodesic distance uses the bi-invariant metric.

    Parameters
    ----------
    n : int
        Dimension of the rotation group.
    """

    def __init__(self, n: int):
        self.n = n
        self.point_shape = (n, n)

    def distance(self, R, S):
        """Geodesic distance: d(R, S) = ||logm(R^T S)||_F / sqrt(2).

        ``R^T S`` is a rotation with eigenvalues :math:`e^{\\pm i\\theta_j}`,
        and the norm above equals :math:`\\sqrt{\\sum_j \\theta_j^2}` over its
        rotation planes. The angles are read from the eigenvalues, which
        also gives the length of a shortest geodesic for a rotation by
        exactly 180 degrees in some plane (:math:`\\theta_j = \\pi`), where
        the logarithm is not unique and :meth:`log_map` has no single
        answer.
        """
        RtS = R.T @ S
        triangular, _ = jsl.schur(RtS.astype(jnp.complex64), output='complex')
        angles = jnp.angle(jnp.diagonal(triangular))
        # every plane contributes the two eigenvalues exp(+-i theta)
        return jnp.sqrt(jnp.sum(angles ** 2) / 2.0)

    def distance_squared(self, R, S):
        """Squared geodesic distance."""
        d = self.distance(R, S)
        return d ** 2

    def log_map(self, R, S):
        """Logarithmic map: Log_R(S) = R @ logm(R^T @ S).

        Maps point S on the manifold to a tangent vector at R.
        """
        return R @ logm_safe(R.T @ S)

    def exp_map(self, R, V):
        """Exponential map: Exp_R(V) = R @ expm(R^T @ V).

        Maps tangent vector V at R back to the manifold.
        """
        return R @ jsl.expm(R.T @ V)

    def random_point(self, key):
        """Draw a rotation from the uniform (Haar) distribution on SO(n).

        The Q factor of a matrix of independent normal numbers is uniform
        on O(n) once its columns are signed so that R has a positive
        diagonal. The QR routine does not sign them: left as it returns
        it, the first entry of Q is never positive. Where the determinant
        is -1 the last column is flipped, which maps the uniform
        distribution on that half of O(n) onto SO(n).
        """
        A = jax.random.normal(key, (self.n, self.n))
        Q, R = jnp.linalg.qr(A)
        Q = Q * jnp.where(jnp.diagonal(R) < 0, -1.0, 1.0)[None, :]
        Q = Q.at[:, -1].mul(jnp.sign(jnp.linalg.det(Q)))
        return Q

    def belongs(self, R):
        """Check if R is in SO(n): :math:`R^T R \\approx I` and :math:`\\det(R) \\approx +1`."""
        ortho = jnp.allclose(R.T @ R, jnp.eye(self.n), atol=1e-4)
        det_pos = jnp.abs(jnp.linalg.det(R) - 1.0) < 1e-4
        return ortho & det_pos

    def project(self, R):
        """Project to the nearest rotation matrix.

        With the singular value decomposition :math:`R = U \\Sigma V^T`
        the nearest orthogonal matrix in the Frobenius norm is
        :math:`U V^T`. Where its determinant is -1, the nearest rotation is
        :math:`U \\operatorname{diag}(1, \\dots, 1, -1) V^T`: the sign is
        changed along the smallest singular value, where it costs least.
        """
        U, _, Vt = jnp.linalg.svd(R)
        # the determinant is +-1; det and not its sign, which could be 0
        sign = jnp.where(jnp.linalg.det(U @ Vt) < 0, -1.0, 1.0)
        return U.at[:, -1].multiply(sign.astype(U.dtype)) @ Vt

    def injectivity_radius(self, R):
        """Injectivity radius of SO(n) is :math:`\\pi`."""
        return jnp.pi

    def gradient_to_frame(self, R, egrad):
        """Riemannian gradient in orthonormal tangent coordinates.

        For the metric :math:`\\langle U, V \\rangle_R = \\tfrac12
        \\operatorname{tr}(U^T V)` (the one for which :meth:`distance` is
        the geodesic distance) the Riemannian gradient of a function with
        Euclidean gradient ``egrad`` is
        :math:`2 R \\operatorname{skew}(R^T G)`. Its coordinates in the
        orthonormal frame :math:`\\Omega \\mapsto \\sqrt2 R \\Omega` are
        :math:`\\sqrt2 \\operatorname{skew}(R^T G)`.
        """
        A = R.T @ egrad
        return (A - A.T) / jnp.sqrt(2.0)

    def frame_to_tangent(self, R, coords):
        """Tangent vector at R with the given orthonormal coordinates."""
        skew = (coords - coords.T) / 2.0
        return R @ (jnp.sqrt(2.0) * skew)

    def tangent_norm(self, R, V):
        """Riemannian norm :math:`\\|V\\|_F / \\sqrt2` of a tangent vector."""
        return jnp.sqrt(jnp.sum(V ** 2) / 2.0)


# ---------------------------------------------------------------------------
# SPD(n) — Symmetric Positive Definite Matrices
# ---------------------------------------------------------------------------

class SPD:
    """Manifold of :math:`n \\times n` symmetric positive definite matrices.

    Uses the affine-invariant Riemannian metric.

    Parameters
    ----------
    n : int
        Matrix dimension.
    """

    def __init__(self, n: int):
        self.n = n
        self.point_shape = (n, n)

    def distance(self, A, B):
        """Geodesic distance: d(A, B) = ||logm(A^{-1/2} B A^{-1/2})||_F."""
        A_isqrt = inv_sqrt_spd(A)
        M = A_isqrt @ B @ A_isqrt
        return jnp.linalg.norm(logm_safe(M), 'fro')

    def distance_squared(self, A, B):
        """Squared geodesic distance."""
        d = self.distance(A, B)
        return d ** 2

    def log_map(self, A, B):
        """Log map: Log_A(B) = A^{1/2} logm(A^{-1/2} B A^{-1/2}) A^{1/2}."""
        A_sqrt = sqrt_spd(A)
        A_isqrt = inv_sqrt_spd(A)
        M = A_isqrt @ B @ A_isqrt
        return A_sqrt @ logm_safe(M) @ A_sqrt

    def exp_map(self, A, V):
        """Exp map: Exp_A(V) = A^{1/2} expm(A^{-1/2} V A^{-1/2}) A^{1/2}."""
        A_sqrt = sqrt_spd(A)
        A_isqrt = inv_sqrt_spd(A)
        inner = A_isqrt @ V @ A_isqrt
        return A_sqrt @ jsl.expm(inner) @ A_sqrt

    def random_point(self, key):
        """Generate random SPD matrix: :math:`A = L L^T + \\epsilon I`."""
        L = jax.random.normal(key, (self.n, self.n))
        return L @ L.T + 0.1 * jnp.eye(self.n)

    def belongs(self, A):
        """Check if A is SPD: symmetric and all eigenvalues > 0."""
        sym = jnp.allclose(A, A.T, atol=1e-4)
        pos = jnp.all(jnp.linalg.eigvalsh(A) > 0)
        return sym & pos

    def project(self, A):
        """Project to nearest SPD: symmetrize and clamp eigenvalues.

        Eigenvalues below ``1e-6`` times the largest one are raised to that
        bound, so the result is the same at every scale of the matrix.
        """
        A_sym = (A + A.T) / 2.0
        eigvals, eigvecs = jnp.linalg.eigh(A_sym)
        eigvals = jnp.maximum(eigvals, _eigenvalue_floor(eigvals, 1e-6))
        return eigvecs @ jnp.diag(eigvals) @ eigvecs.T

    def injectivity_radius(self, A):
        """SPD manifold has infinite injectivity radius."""
        return jnp.inf

    def gradient_to_frame(self, A, egrad):
        """Riemannian gradient in orthonormal tangent coordinates.

        For the affine-invariant metric :math:`\\langle U, V \\rangle_A =
        \\operatorname{tr}(A^{-1} U A^{-1} V)` the Riemannian gradient is
        :math:`A \\operatorname{sym}(G) A`. Its coordinates in the
        orthonormal frame :math:`C \\mapsto A^{1/2} C A^{1/2}` are
        :math:`A^{1/2} \\operatorname{sym}(G) A^{1/2}`.
        """
        A_sqrt = sqrt_spd(A)
        sym = (egrad + egrad.T) / 2.0
        return A_sqrt @ sym @ A_sqrt

    def frame_to_tangent(self, A, coords):
        """Tangent vector at A with the given orthonormal coordinates."""
        A_sqrt = sqrt_spd(A)
        sym = (coords + coords.T) / 2.0
        return A_sqrt @ sym @ A_sqrt

    def tangent_norm(self, A, V):
        """Riemannian norm :math:`\\|A^{-1/2} V A^{-1/2}\\|_F`."""
        A_isqrt = inv_sqrt_spd(A)
        return jnp.sqrt(jnp.sum((A_isqrt @ V @ A_isqrt) ** 2))


# ---------------------------------------------------------------------------
# Grassmannian Gr(n, k)
# ---------------------------------------------------------------------------

class Grassmannian:
    """Grassmannian manifold Gr(n, k): k-dimensional subspaces of R^n.

    Points are represented as orthonormal bases Q of shape (n, k)
    with Q^T Q = I_k.

    Parameters
    ----------
    n : int
        Ambient dimension.
    k : int
        Subspace dimension.
    """

    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k
        self.point_shape = (n, k)

    def distance(self, Q1, Q2):
        """Geodesic distance via principal angles.

        d(Q1, Q2) = ||theta||_2 where theta = arccos(svd(Q1^T Q2)).
        """
        M = Q1.T @ Q2
        svals = jnp.linalg.svd(M, compute_uv=False)
        svals = jnp.clip(svals, -1.0, 1.0)
        angles = jnp.arccos(svals)
        return jnp.linalg.norm(angles)

    def distance_squared(self, Q1, Q2):
        """Squared geodesic distance."""
        d = self.distance(Q1, Q2)
        return d ** 2

    def log_map(self, Q1, Q2):
        """Logarithmic map on the Grassmannian.

        Computes the tangent vector at Q1 pointing toward Q2 using
        aligned principal angle decomposition (Edelman et al. 1998).

        The key insight is to align both subspaces via the SVD of
        Q1^T Q2, ensuring the principal angles and directions correspond.
        """
        M = Q1.T @ Q2
        U_m, cos_theta, V_mt = jnp.linalg.svd(M, full_matrices=False)
        cos_theta = jnp.clip(cos_theta, -1.0, 1.0)

        # Aligned perpendicular component
        N = Q2 @ V_mt.T - Q1 @ U_m * cos_theta[None, :]

        # Column norms = sin(theta_i), columns are orthogonal
        sin_theta = jnp.linalg.norm(N, axis=0)
        sin_theta_safe = jnp.maximum(sin_theta, 1e-10)

        # Principal angles
        theta = jnp.arctan2(sin_theta, cos_theta)

        # Unit perpendicular directions
        U_dirs = N / sin_theta_safe[None, :]

        # Tangent vector at Q1 (map back from aligned frame)
        return U_dirs * theta[None, :] @ U_m.T

    def exp_map(self, Q, V):
        """Exponential map on the Grassmannian.

        Maps tangent vector V at Q back to the manifold.
        """
        # SVD of tangent vector
        U, S, Vt = jnp.linalg.svd(V, full_matrices=False)
        # S contains the principal angles (theta)
        cos_S = jnp.cos(S)
        sin_S = jnp.sin(S)

        # Q V cos(S) V^T + U sin(S) V^T (Edelman et al. 1998). The trailing
        # V^T keeps the basis aligned with Q, so Exp_Q(V) = Q + V + O(|V|^2)
        # as matrices and not merely as subspaces.
        return (Q @ (Vt.T * cos_S[None, :]) + U * sin_S[None, :]) @ Vt

    def random_point(self, key):
        """Generate a random point on Gr(n, k) via QR decomposition."""
        A = jax.random.normal(key, (self.n, self.k))
        Q, _ = jnp.linalg.qr(A)
        return Q

    def belongs(self, Q):
        """Check if Q represents a point on Gr(n, k): :math:`Q^T Q \\approx I_k`."""
        return jnp.allclose(Q.T @ Q, jnp.eye(self.k), atol=1e-4)

    def project(self, Q):
        """Orthonormalise via QR, keeping the basis aligned with ``Q``.

        The columns are signed so that ``R`` has a positive diagonal, the
        Gram-Schmidt convention. This makes the map the identity on
        orthonormal input; without it QR may flip the sign of a column,
        which leaves the subspace unchanged but not its representative.
        """
        Q_new, R = jnp.linalg.qr(Q)
        signs = jnp.where(jnp.diagonal(R) < 0, -1.0, 1.0)
        return Q_new * signs[None, :]

    def injectivity_radius(self, Q):
        """Injectivity radius of Gr(n,k) is :math:`\\pi/2`."""
        return jnp.pi / 2.0

    def gradient_to_frame(self, Q, egrad):
        """Riemannian gradient in orthonormal tangent coordinates.

        Tangent vectors are the horizontal matrices :math:`Q^T V = 0`
        with the Frobenius metric, so the Riemannian gradient is the
        horizontal projection :math:`(I - Q Q^T) G` and the ambient
        coordinates are already orthonormal.
        """
        return egrad - Q @ (Q.T @ egrad)

    def frame_to_tangent(self, Q, coords):
        """Tangent vector at Q: horizontal projection of ``coords``."""
        return coords - Q @ (Q.T @ coords)

    def tangent_norm(self, Q, V):
        """Riemannian norm :math:`\\|V\\|_F` of a tangent vector."""
        return jnp.sqrt(jnp.sum(V ** 2))


# ---------------------------------------------------------------------------
# HyperbolicPoincare(d) — Poincaré Ball Model of Hyperbolic Space
# ---------------------------------------------------------------------------

def _mobius_add(x, y):
    """Möbius addition in the Poincaré ball.

    .. math::

        x \\oplus y = \\frac{(1 + 2\\langle x, y\\rangle + \\|y\\|^2) x
                           + (1 - \\|x\\|^2) y}
                          {1 + 2\\langle x, y\\rangle + \\|x\\|^2 \\|y\\|^2}

    With :math:`s = x + y` the numerator is :math:`\\|s\\|^2 x +
    (1 - \\|x\\|^2) s` and the denominator :math:`(1 - \\|x\\|^2)
    (1 - \\|y\\|^2) + \\|s\\|^2`. In this form no large terms cancel when
    :math:`y` is close to :math:`-x` near the boundary.

    Parameters
    ----------
    x, y : arrays of shape (d,)

    Returns
    -------
    result : array of shape (d,)
    """
    x_sq = jnp.sum(x ** 2)
    y_sq = jnp.sum(y ** 2)
    s = x + y
    s_sq = jnp.sum(s ** 2)
    num = s_sq * x + (1.0 - x_sq) * s
    denom = (1.0 - x_sq) * (1.0 - y_sq) + s_sq
    # positive inside the ball; the bound only keeps two opposite points
    # on the boundary from dividing by zero
    return num / jnp.maximum(denom, jnp.finfo(denom.dtype).tiny)


def _conformal_factor(x):
    """Conformal factor :math:`\\lambda_x = 2 / (1 - \\|x\\|^2)`.

    Parameters
    ----------
    x : array of shape (d,)

    Returns
    -------
    scalar
    """
    gap = 1.0 - jnp.sum(x ** 2)
    # the bound is the resolution of the numbers next to 1
    return 2.0 / jnp.maximum(gap, jnp.finfo(gap.dtype).eps)


class HyperbolicPoincare:
    """Poincaré ball model of hyperbolic space :math:`\\mathbb{H}^d`.

    Points are vectors in :math:`\\mathbb{B}^d = \\{x \\in \\mathbb{R}^d : \\|x\\| < 1\\}`.
    The Riemannian metric is :math:`g_x = \\lambda_x^2 g_E` where
    :math:`\\lambda_x = 2/(1-\\|x\\|^2)` is the conformal factor.

    This manifold is the natural geometry for hierarchical and
    tree-structured data — it can embed trees with arbitrarily low
    distortion (Sarkar 2011).

    Parameters
    ----------
    d : int
        Dimension of the hyperbolic space.
    eps : float
        Distance to the boundary that ``project`` and ``random_point`` keep.
    """

    def __init__(self, d: int, eps: float = 1e-5):
        self.d = d
        self.eps = eps
        self.point_shape = (d,)

    def distance(self, x, y):
        """Geodesic distance in the Poincaré ball.

        .. math::

            d(x, y) = \\operatorname{arcosh}\\!\\left(1 + \\frac{2\\|x - y\\|^2}
                      {(1 - \\|x\\|^2)(1 - \\|y\\|^2)}\\right)
        """
        diff_sq = jnp.sum((x - y) ** 2)
        x_sq = jnp.sum(x ** 2)
        y_sq = jnp.sum(y ** 2)
        denom = (1.0 - x_sq) * (1.0 - y_sq)
        # Inside the ball the denominator is positive; the bound only
        # keeps a point placed on the boundary from dividing by zero.
        delta = 2.0 * diff_sq / jnp.maximum(denom, jnp.finfo(denom.dtype).tiny)
        # arcosh(1 + delta) = log(1 + delta + sqrt(delta (delta + 2))),
        # written so that a small delta is not lost against the 1 and
        # d(x, x) = 0 exactly. The distance has a kink at x = y, like a
        # norm; the derivative is set to zero there.
        inside = delta * (delta + 2.0)
        positive = inside > 0
        root = jnp.where(positive, jnp.sqrt(jnp.where(positive, inside, 1.0)), 0.0)
        return jnp.log1p(delta + root)

    def distance_squared(self, x, y):
        """Squared geodesic distance."""
        d = self.distance(x, y)
        return d ** 2

    def log_map(self, x, y):
        """Logarithmic map: tangent vector at x pointing toward y.

        .. math::

            \\text{Log}_x(y) = \\frac{2}{\\lambda_x}
            \\operatorname{arctanh}(\\|-x \\oplus y\\|)
            \\frac{-x \\oplus y}{\\|-x \\oplus y\\|}

        For :math:`r = \\|-x \\oplus y\\|` close to 1, that is for points
        far apart, :math:`r` rounds to 1. There the arctanh is computed as
        :math:`\\log(1 + r) - \\tfrac12 \\log(1 - r^2)` with
        :math:`1 - r^2 = (1 - \\|x\\|^2)(1 - \\|y\\|^2) / D`, where
        :math:`D` is the denominator of :math:`-x \\oplus y`. The gradient
        is finite everywhere inside the ball.
        """
        tiny = jnp.finfo(jnp.result_type(x, y)).tiny
        m = _mobius_add(-x, y)
        # a plain norm has the gradient 0/0 at zero
        r = jnp.sqrt(jnp.sum(m ** 2) + 1e-16)
        gaps = (1.0 - jnp.sum(x ** 2)) * (1.0 - jnp.sum(y ** 2))
        one_minus_r_sq = jnp.maximum(
            gaps / jnp.maximum(gaps + jnp.sum((y - x) ** 2), tiny), tiny)
        arctanh = jnp.where(
            r < 0.5, jnp.arctanh(jnp.minimum(r, 0.5)),
            jnp.log1p(r) - 0.5 * jnp.log(one_minus_r_sq))
        # arctanh(r) / r -> 1 as r -> 0
        ratio = jnp.where(r > 1e-7, arctanh / r, 1.0)
        return 2.0 / _conformal_factor(x) * ratio * m

    def exp_map(self, x, v):
        """Exponential map: move from x along tangent vector v.

        .. math::

            \\text{Exp}_x(v) = x \\oplus \\left(
            \\tanh\\!\\left(\\frac{\\lambda_x \\|v\\|}{2}\\right)
            \\frac{v}{\\|v\\|}\\right)
        """
        v_norm = jnp.linalg.norm(v)
        v_norm_safe = jnp.maximum(v_norm, 1e-10)
        lam_x = _conformal_factor(x)
        direction = v / v_norm_safe
        t = jnp.tanh(lam_x * v_norm / 2.0) * direction
        return _mobius_add(x, t)

    def random_point(self, key):
        """Generate a random point uniformly in the Poincaré ball.

        Uses the radial transform: sample direction uniformly on S^{d-1},
        then radius r ~ Beta(1, d) to get uniform distribution in B^d,
        scaled to stay safely inside the ball.
        """
        key1, key2 = jax.random.split(key)
        # Random direction on unit sphere
        direction = jax.random.normal(key1, (self.d,))
        direction = direction / (jnp.linalg.norm(direction) + 1e-10)
        # Uniform radius in ball: r^d ~ U[0,1] => r = U^{1/d}
        u = jax.random.uniform(key2, (), minval=0.01, maxval=0.95)
        r = u ** (1.0 / self.d)
        # Scale to stay inside ball with margin
        r = r * (1.0 - self.eps)
        return r * direction

    def belongs(self, x):
        """Check if x is in the Poincaré ball: :math:`\\|x\\| < 1`."""
        return jnp.sum(x ** 2) < 1.0

    def project(self, x):
        """Project to the interior of the Poincaré ball.

        Clamps the norm to be strictly less than 1.
        """
        max_norm = 1.0 - self.eps
        norm = jnp.linalg.norm(x)
        scale = jnp.minimum(max_norm / (norm + 1e-10), 1.0)
        return x * scale

    def injectivity_radius(self, x):
        """Hyperbolic space has infinite injectivity radius."""
        return jnp.inf

    def gradient_to_frame(self, x, egrad):
        """Riemannian gradient in orthonormal tangent coordinates.

        The metric is :math:`\\lambda_x^2` times the Euclidean one, so the
        Riemannian gradient is :math:`G / \\lambda_x^2` and its coordinates
        in the orthonormal frame :math:`c \\mapsto c / \\lambda_x` are
        :math:`G / \\lambda_x`.
        """
        return egrad / _conformal_factor(x)

    def frame_to_tangent(self, x, coords):
        """Tangent vector at x with the given orthonormal coordinates."""
        return coords / _conformal_factor(x)

    def tangent_norm(self, x, v):
        """Riemannian norm :math:`\\lambda_x \\|v\\|` of a tangent vector."""
        return _conformal_factor(x) * jnp.sqrt(jnp.sum(v ** 2))
