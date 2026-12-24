"""Hyperbolic maps near the boundary, projection to SO(n) and the gradient
of the curriculum weights."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.curriculum import curriculum_weights
from prosemble.core.manifolds import SO, HyperbolicPoincare
from prosemble.models.riemannian_srng import _hyperbolic_log_map_diff

try:
    enable_x64 = jax.enable_x64
except AttributeError:  # older JAX
    from jax.experimental import enable_x64


def _pair(radius, d=3):
    """Two points at ``radius`` that are about 1 apart along the boundary."""
    a = 1.0 - radius
    x = jnp.zeros(d).at[0].set(radius)
    y = radius * jnp.zeros(d).at[0].set(jnp.cos(a)).at[1].set(jnp.sin(a))
    return x, y


RADII = [0.0, 0.5, 0.9, 0.99, 0.999, 0.9999]


class TestPoincareNearTheBoundary:

    @pytest.mark.parametrize('radius', RADII[1:])
    @pytest.mark.parametrize('log_map', ['manifold', 'models'])
    def test_log_map_is_as_long_as_the_distance(self, radius, log_map):
        ball = HyperbolicPoincare(3)
        log = ball.log_map if log_map == 'manifold' else _hyperbolic_log_map_diff
        x, y = _pair(radius)
        for a, b in [(x, y), (y, x), (x, -y), (x, 0.3 * y)]:
            np.testing.assert_allclose(
                ball.tangent_norm(a, log(a, b)), ball.distance(a, b), rtol=2e-3)

    @pytest.mark.parametrize('radius', RADII[1:-1])
    def test_exp_map_inverts_the_log_map(self, radius):
        ball = HyperbolicPoincare(3)
        x, y = _pair(radius)
        back = ball.exp_map(x, ball.log_map(x, y))
        assert float(ball.distance(back, y)) < 5e-2

    @pytest.mark.parametrize('radius', RADII)
    def test_log_map_and_its_gradient_at_the_same_point(self, radius):
        ball = HyperbolicPoincare(3)
        x, _ = _pair(radius)
        np.testing.assert_allclose(ball.log_map(x, x), 0.0, atol=1e-7)
        # d Log_x(y) / dy at y = x is the identity
        np.testing.assert_allclose(
            jax.jacobian(lambda y: ball.log_map(x, y))(x), np.eye(3), atol=1e-3)
        assert np.isfinite(jax.jacobian(lambda w: ball.log_map(w, x))(x)).all()

    def test_gradient_of_the_log_map_matches_differences(self):
        ball = HyperbolicPoincare(3)
        with enable_x64(True):
            x = jnp.array([0.9, 0.3, 0.1], dtype=jnp.float64)
            for y in ([0.89, 0.31, 0.12], [-0.7, 0.6, 0.2], [0.1, 0.0, 0.05]):
                y = jnp.array(y, dtype=jnp.float64)
                f = lambda w: jnp.sum(jnp.sin(3.0 * ball.log_map(w, y)))
                h = 1e-6
                fd = [(f(x + h * e) - f(x - h * e)) / (2 * h)
                      for e in jnp.eye(3, dtype=jnp.float64)]
                np.testing.assert_allclose(jax.grad(f)(x), fd, rtol=1e-5)


class TestProjectionToRotations:

    def test_reflection_in_even_dimension(self):
        R = SO(2).project(jnp.diag(jnp.array([1.0, -1.0])))
        np.testing.assert_allclose(jnp.linalg.det(R), 1.0, atol=1e-6)

    def test_nearest_rotation(self):
        """No rotation of a fine grid is closer than the projection."""
        so = SO(3)
        angles = np.linspace(-np.pi, np.pi, 25)
        rng = np.random.default_rng(0)
        c, s = np.cos(angles), np.sin(angles)
        z = np.zeros_like(c)
        o = np.ones_like(c)
        Rz = np.array([[c, -s, z], [s, c, z], [z, z, o]]).transpose(2, 0, 1)
        Rx = np.array([[o, z, z], [z, c, -s], [z, s, c]]).transpose(2, 0, 1)
        grid = np.einsum('aij,bjk,ckl->abcil', Rz, Rx, Rz).reshape(-1, 3, 3)
        for M in [np.diag([1.0, 1.0, -0.1]), *rng.normal(size=(6, 3, 3))]:
            R = np.asarray(so.project(jnp.asarray(M, dtype=jnp.float32)))
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-5)
            assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-5)
            closest = np.linalg.norm(grid - M, axis=(1, 2)).min()
            assert np.linalg.norm(R - M) <= closest + 1e-5

    @pytest.mark.parametrize('n', [2, 3, 4])
    def test_rotation_is_kept(self, n):
        R = SO(n).random_point(jax.random.key(1))
        np.testing.assert_allclose(SO(n).project(R), R, atol=1e-5)


@pytest.mark.parametrize('mode', ['linear', 'soft'])
def test_curriculum_never_raises_the_loss_of_a_hard_sample(mode):
    """The gradient of the weighted loss is weight / sum of weights."""
    losses = jnp.array([0.1, 0.2, 0.3, 0.9])

    def weighted(l):
        w = curriculum_weights(l, jnp.quantile(l, 0.5), mode=mode)
        return jnp.sum(w * l) / jnp.sum(w)

    w = curriculum_weights(losses, jnp.quantile(losses, 0.5), mode=mode)
    np.testing.assert_allclose(
        jax.grad(weighted)(losses), w / jnp.sum(w), atol=1e-6)
