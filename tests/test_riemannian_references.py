"""Riemannian neural gas and the manifolds against the equations they follow.

Every reference value is computed here in float64 numpy from the printed
formula, independently of the library.

[RNG]  Schwarz, Psenickova, Villmann, Rohrbein (2026). Topology-Preserving
       Prototype Learning on Riemannian Manifolds. ESANN 2026.
[NG]   Martinetz, Berkovich, Schulten (1993). "Neural-gas" network for vector
       quantization and its application to time-series prediction.
       IEEE Trans. Neural Networks 4(4), 558-569.
[TRN]  Martinetz, Schulten (1994). Topology representing networks.
       Neural Networks 7(3), 507-522.
[Lee]  Lee (2018). Introduction to Riemannian Manifolds, 2nd ed. Springer.
[LBP]  Le Brigant, Puechmorel (2019). Quantization and clustering on
       Riemannian manifolds with an application to air traffic analysis.
       J. Multivariate Analysis 173, 685-703.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.manifolds import (
    SO, SPD, Grassmannian, HyperbolicPoincare, inv_sqrt_spd, sqrt_spd,
)
from prosemble.models import RiemannianNeuralGas


def f32(a):
    return jnp.asarray(a, dtype=jnp.float32)


def random_rotation(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    q = q * np.sign(np.diag(r))
    q[:, 0] *= np.linalg.det(q)
    return q


def plane_rotations(angles):
    n = 2 * len(angles)
    rotation = np.zeros((n, n))
    for j, a in enumerate(angles):
        rotation[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [
            [np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return rotation


# --------------------------------------------------------------------------
# Poincare ball: [Lee], distance in the ball model of radius 1
# --------------------------------------------------------------------------

def poincare_distance(p, q):
    return np.arccosh(1 + 2 * ((p - q) ** 2).sum()
                      / ((1 - (p ** 2).sum()) * (1 - (q ** 2).sum())))


@pytest.mark.parametrize('radius', [0.1, 0.5, 0.9, 0.99, 0.999])
def test_poincare_distance_is_the_ball_model_distance(radius):
    p = np.array([radius, 0.0])
    q = np.array([-0.6 * radius, 0.8 * radius])
    got = HyperbolicPoincare(2).distance(f32(p), f32(q))
    np.testing.assert_allclose(got, poincare_distance(p, q), rtol=2e-4)


def test_poincare_distance_of_a_point_to_itself_is_zero():
    manifold = HyperbolicPoincare(3)
    for point in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.5], [0.99, 0.0, 0.0]):
        assert float(manifold.distance(f32(point), f32(point))) == 0.0


def test_poincare_squared_distance_has_the_gradient_of_the_formula():
    manifold = HyperbolicPoincare(2)
    q = np.array([-0.2, 0.9])
    for p in (np.array([0.3, 0.2]), np.array([0.9, 0.3]), q + np.array([1e-4, 0.0])):
        steps = (np.array([1e-6, 0.0]), np.array([0.0, 1e-6]))
        expected = [(poincare_distance(p + h, q) ** 2
                     - poincare_distance(p - h, q) ** 2) / 2e-6 for h in steps]
        got = jax.grad(lambda x: manifold.distance_squared(x, f32(q)))(f32(p))
        np.testing.assert_allclose(got, expected, rtol=2e-3, atol=1e-5)
    at_itself = jax.grad(lambda x: manifold.distance_squared(x, f32(q)))(f32(q))
    np.testing.assert_array_equal(at_itself, 0.0)


# --------------------------------------------------------------------------
# SO(n): [Lee], geodesics of a bi-invariant metric are one-parameter
# subgroups, so the distance is the norm of the generator: the root of the
# sum of the squared rotation angles
# --------------------------------------------------------------------------

@pytest.mark.parametrize('angles', [
    (0.3, 1.1), (1e-3, 0.0), (3.0, 2.5), (np.pi, 0.7), (np.pi, np.pi)])
def test_rotation_distance_is_the_norm_of_the_rotation_angles(angles):
    rng = np.random.default_rng(0)
    frame = random_rotation(rng, 4)
    got = SO(4).distance(f32(frame), f32(frame @ plane_rotations(angles)))
    np.testing.assert_allclose(got, np.sqrt(np.sum(np.square(angles))), rtol=2e-5)


def test_rotation_distance_of_random_pairs():
    rng = np.random.default_rng(1)
    for n in (3, 4, 5):
        for _ in range(20):
            a, b = random_rotation(rng, n), random_rotation(rng, n)
            angles = np.angle(np.linalg.eigvals(a.T @ b))
            np.testing.assert_allclose(
                SO(n).distance(f32(a), f32(b)),
                np.sqrt(np.sum(angles ** 2) / 2), atol=5e-6)


# --------------------------------------------------------------------------
# SPD: [LBP] eq. (12). The distance does not change when both matrices are
# multiplied by the same number, so no step may depend on their scale.
# --------------------------------------------------------------------------

def spd_distance(a, b):
    w, v = np.linalg.eigh(a)
    a_isqrt = v @ np.diag(w ** -0.5) @ v.T
    return np.sqrt(np.sum(np.log(np.linalg.eigvalsh(a_isqrt @ b @ a_isqrt)) ** 2))


@pytest.mark.parametrize('scale', [1.0, 1e-6, 1e-12, 1e-16, 1e6])
def test_spd_distance_does_not_depend_on_the_scale(scale):
    rng = np.random.default_rng(2)
    l1, l2 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    a, b = l1 @ l1.T + np.eye(3), l2 @ l2.T + np.eye(3)
    got = SPD(3).distance(f32(scale * a), f32(scale * b))
    np.testing.assert_allclose(got, spd_distance(a, b), rtol=1e-4)


@pytest.mark.parametrize('scale', [1e-8, 1e-3, 1.0, 1e4])
def test_spd_projection_and_roots_scale_with_the_matrix(scale):
    manifold = SPD(3)
    matrix = np.diag([3.0, 1.0, 0.2])
    np.testing.assert_allclose(
        manifold.project(f32(scale * matrix)), scale * matrix, rtol=1e-5)
    np.testing.assert_allclose(
        sqrt_spd(f32(scale * matrix)), np.sqrt(scale) * np.sqrt(matrix), rtol=1e-5)
    np.testing.assert_allclose(
        inv_sqrt_spd(f32(scale * matrix)),
        np.diag(np.diag(matrix) ** -0.5) / np.sqrt(scale), rtol=1e-5)


def test_spd_bounds_are_unchanged_for_well_conditioned_matrices_at_scale_one():
    """Largest eigenvalue 1: the bounds are the former fixed numbers."""
    matrix = f32(np.diag([1.0, 1e-3, 1e-9]))
    np.testing.assert_allclose(
        np.diag(SPD(3).project(matrix)), [1.0, 1e-3, 1e-6], rtol=1e-5)


# --------------------------------------------------------------------------
# Riemannian neural gas
# --------------------------------------------------------------------------

def test_energy_is_the_neural_gas_energy():
    """[NG] eq. (8), [RNG] eq. (5): E = 1/(2 C) mean_x sum_i h(k_i) d_i^2 with
    C = sum_{k=0}^{N-1} h(k) and h(k) = exp(-k / lambda)."""
    rng = np.random.default_rng(3)
    squared = rng.uniform(0.1, 4.0, size=(7, 5))
    for lam in (0.3, 2.5):
        ranks = np.argsort(np.argsort(squared, axis=1), axis=1)
        h = np.exp(-ranks / lam)
        expected = (h * squared).sum(1).mean() / (2 * np.exp(-np.arange(5) / lam).sum())
        got_h = RiemannianNeuralGas._neighbourhood(f32(squared), lam)
        np.testing.assert_allclose(got_h, h, rtol=1e-5)
        np.testing.assert_allclose(
            RiemannianNeuralGas._energy(got_h, f32(squared), lam), expected, rtol=1e-5)


def test_step_is_bounded_in_the_metric_of_the_manifold():
    """[RNG] eq. (7): v <- v min(1, tau inj(w) / ||v||_w). On SO(n) the
    norm of the metric is the Frobenius norm divided by sqrt(2), so a step
    by the angle 2.5 (Frobenius norm 3.54) is below tau * pi = 2.83 and is
    taken in full; a step by the angle 3.0 is cut back to 2.83."""
    manifold = SO(3)
    model = RiemannianNeuralGas(manifold, n_prototypes=1, tau=0.9)
    start = f32(np.eye(3))
    for angle, expected in ((2.5, 2.5), (3.0, 0.9 * np.pi)):
        tangent = f32([[0.0, -angle, 0.0], [angle, 0.0, 0.0], [0.0, 0.0, 0.0]])
        moved = model._apply_updates(start[None], tangent[None], 1.0)[0]
        np.testing.assert_allclose(manifold.distance(start, moved), expected, rtol=1e-4)


def test_online_update_is_the_neural_gas_rule_for_every_sample():
    """[RNG] eq. (6): w_i <- Exp_{w_i}(eps h(k_i) Log_{w_i}(x)), once per
    sample, with eps and lambda decaying with every step as in [NG]."""
    manifold = SPD(2)
    rng = np.random.default_rng(4)
    X = np.array([np.diag(rng.uniform(0.5, 3.0, size=2)) for _ in range(5)], np.float32)
    prototypes = X[[0, 3]].astype(np.float64)
    model = RiemannianNeuralGas(manifold, n_prototypes=2, lr_init=0.4,
                                lr_final=0.05, lambda_final=0.1, update='online')
    order = np.array([2, 4, 1, 0, 3])
    got = model._online_epoch(f32(prototypes), f32(X), jnp.asarray(order),
                              jnp.asarray(0), 5, 1.0)

    # diagonal SPD matrices: d^2 = sum log^2(x/w), geodesic w^(1-s) x^s
    for step, index in enumerate(order):
        frac = step / 4
        lr = 0.4 * (0.05 / 0.4) ** frac
        lam = 1.0 * (0.1 / 1.0) ** frac
        x = np.diag(X[index]).astype(np.float64)
        squared = [np.sum(np.log(x / np.diag(w)) ** 2) for w in prototypes]
        ranks = np.argsort(np.argsort(squared))
        for i in range(2):
            s = lr * np.exp(-ranks[i] / lam)
            w = np.diag(prototypes[i])
            prototypes[i] = np.diag(w ** (1 - s) * x ** s)
    np.testing.assert_allclose(got, prototypes, rtol=2e-4, atol=1e-6)


def test_topology_connects_the_closest_and_second_closest_prototype():
    """[TRN] steps (i) to (iv), [RNG] eq. (3), (4), with geodesic distances.
    On SPD(1) the distance is |log a - log b|: prototypes at exp(0), exp(1),
    exp(2), exp(5) and samples between the first three."""
    model = RiemannianNeuralGas(SPD(1), n_prototypes=4)
    model.prototypes_ = f32(np.exp([0.0, 1.0, 2.0, 5.0]).reshape(4, 1, 1))
    samples = f32(np.exp([0.1, 0.4, 0.9, 1.2, 1.8]).reshape(5, 1, 1))
    expected = np.zeros((4, 4), dtype=bool)
    expected[0, 1] = expected[1, 0] = expected[1, 2] = expected[2, 1] = True
    np.testing.assert_array_equal(model.topology(samples), expected)


@pytest.mark.parametrize('update', ['batch', 'online'])
def test_neural_gas_on_the_poincare_ball(update):
    """Points of the ball are vectors, not matrices."""
    rng = np.random.default_rng(5)
    centres = np.array([[0.5, 0.0], [-0.4, 0.4], [0.0, -0.6]])
    X = np.concatenate([c + 0.05 * rng.normal(size=(30, 2)) for c in centres])
    X = X.astype(np.float32)
    manifold = HyperbolicPoincare(2)
    model = RiemannianNeuralGas(manifold, n_prototypes=3, max_iter=30,
                                update=update).fit(X)

    assert model.prototypes_.shape == (3, 2)
    assert np.all(np.isfinite(model.prototypes_))
    assert float(jnp.max(jnp.linalg.norm(model.prototypes_, axis=1))) < 1.0
    if update == 'online':
        # one prototype ends in each of the three groups
        nearest = np.sqrt(
            ((model.prototypes_[:, None] - centres[None]) ** 2).sum(-1)).min(0)
        assert np.all(nearest < 0.05)


def test_unknown_update_is_refused():
    with pytest.raises(ValueError, match='update'):
        RiemannianNeuralGas(SO(3), n_prototypes=2, update='stochastic')


def test_adjacency_and_update_are_kept_on_save_and_load(tmp_path):
    rng = np.random.default_rng(6)
    X = np.array([random_rotation(rng, 3) for _ in range(30)], np.float32)
    model = RiemannianNeuralGas(SO(3), n_prototypes=4, max_iter=5,
                                update='online').fit(X)
    path = str(tmp_path / 'rng.npz')
    model.save(path)
    loaded = RiemannianNeuralGas.load(path)
    assert loaded.update == 'online'
    np.testing.assert_array_equal(loaded.adjacency_, model.adjacency_)
    np.testing.assert_array_equal(loaded.adjacency_, loaded.topology(X))


def test_stopping_test_is_on_the_unnormalised_sum():
    """The recorded energy carries 1/(2 C(lambda) n); the stopping test does not.

    The test compares the sum of h d^2 over all samples and prototypes
    from one epoch to the next, as it did before the energy was
    normalised. The sum is rebuilt here from the recorded energy and the
    schedule of lambda, and the epoch at which training must end is read
    from it.
    """
    rng = np.random.default_rng(3)
    A = rng.normal(size=(120, 3, 3)).astype(np.float32) * 0.3
    X = jnp.asarray(np.eye(3, dtype=np.float32) + A @ A.transpose(0, 2, 1))
    n, n_prototypes, epochs = 120, 6, 30
    settings = dict(manifold=SPD(3), n_prototypes=n_prototypes, max_iter=epochs,
                    lambda_init=3.0, lambda_final=0.01, random_seed=0)
    probe = RiemannianNeuralGas(epsilon=0.0, **settings).fit(X)
    assert probe.n_iter_ == epochs
    energy = np.asarray(probe.loss_history_, dtype=np.float64)
    frac = np.arange(epochs) * n / (epochs * n - 1)
    lam = 3.0 * (0.01 / 3.0) ** frac
    C = np.exp(-np.arange(n_prototypes)[None, :] / lam[:, None]).sum(axis=1)
    total = energy * 2.0 * C * n

    change_total = np.abs(np.diff(total))
    change_energy = np.abs(np.diff(energy))
    # The training differs a little between machines, so the threshold is
    # chosen from the curve: in the widest gap between two changes of the
    # sum for which the two tests end at different epochs.
    ordered = np.sort(change_total)
    best = 1.0
    for low, high in zip(ordered[:-1], ordered[1:]):
        middle = np.sqrt(low * high)
        ends = [int(np.argmax(change < middle)) + 2
                for change in (change_total, change_energy)]
        if low > 0 and high / low > best and ends[0] != ends[1]:
            best, epsilon, stop_total = high / low, float(middle), ends[0]
    assert best > 1.05

    model = RiemannianNeuralGas(epsilon=epsilon, **settings).fit(X)
    assert model.n_iter_ == stop_total


# ---------------------------------------------------------------------------
# The supervised models on the Poincare ball train with the same distance
# ---------------------------------------------------------------------------

def _ball_model_distance(p, q):
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    return np.arccosh(1.0 + 2.0 * np.sum((p - q) ** 2)
                      / ((1.0 - p @ p) * (1.0 - q @ q)))


@pytest.mark.parametrize('radius', [0.5, 0.9, 0.99, 0.999])
def test_classifiers_use_the_ball_model_distance(radius):
    """[Lee] The distance the classifiers train and predict with is the
    distance of the ball model, also near the boundary.

    RiemannianSRNG, RiemannianRSLVQ, RiemannianDKGLVQ and the one-class
    model built on them all take it from ``_geodesic_distances``.
    """
    from prosemble.models import RiemannianSRNG, RiemannianRSLVQ
    p = np.array([radius, 0.0], dtype=np.float32)
    q = np.array([0.0, radius], dtype=np.float32)
    expected = _ball_model_distance(p, q) ** 2
    for cls in (RiemannianSRNG, RiemannianRSLVQ):
        model = cls(manifold=HyperbolicPoincare(2))
        got = model._geodesic_distances(jnp.asarray(p)[None], jnp.asarray(q)[None])
        np.testing.assert_allclose(float(got[0, 0]), expected, rtol=2e-4)


def test_classifier_distance_is_exact_for_close_points_and_zero_at_a_point():
    """Two points 1e-4 apart are not held at a fixed smallest distance, and
    the gradient of the squared distance at a point itself is zero."""
    from prosemble.models import RiemannianSRNG
    model = RiemannianSRNG(manifold=HyperbolicPoincare(2))
    p = jnp.asarray([0.3, 0.0], dtype=jnp.float32)
    q = jnp.asarray([0.3001, 0.0], dtype=jnp.float32)
    got = float(model._diff_distance_squared(p, q))
    # float32 rounds 0.3001 - 0.3; compare with the rounded points
    np.testing.assert_allclose(got, _ball_model_distance(p, q) ** 2, rtol=1e-3)
    assert float(model._diff_distance_squared(p, p)) == 0.0
    gradient = jax.grad(model._diff_distance_squared)(p, p)
    np.testing.assert_array_equal(np.asarray(gradient), 0.0)
    near = jax.grad(model._diff_distance_squared)(p, q)
    assert np.all(np.isfinite(np.asarray(near)))


def test_tangent_coordinates_have_the_length_of_the_distance_near_the_boundary():
    """||Log_w(x)||_w = d(w, x): the matrix models and the models without a
    matrix measure the same length, also at radius 0.999."""
    from prosemble.models.riemannian_srng import _tangent_coordinates
    manifold = HyperbolicPoincare(2)
    w = jnp.asarray([0.999, 0.0], dtype=jnp.float32)
    x = jnp.asarray([0.0, 0.9], dtype=jnp.float32)
    coords = _tangent_coordinates(manifold, w, x)
    np.testing.assert_allclose(float(jnp.sum(coords ** 2)),
                               _ball_model_distance(w, x) ** 2, rtol=2e-3)


# ---------------------------------------------------------------------------
# Random rotations are uniform
# ---------------------------------------------------------------------------

def test_random_rotations_are_uniform_on_so3():
    """Under the uniform distribution on SO(3) the rotation angle t has the
    density (1 - cos t) / pi on [0, pi], and no entry has a preferred sign.

    Without the signs of the QR factor the first entry of every draw is
    negative and the Kolmogorov distance of the angle is 0.22.
    """
    from scipy import stats
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    Q = np.asarray(jax.vmap(SO(3).random_point)(keys), dtype=np.float64)
    np.testing.assert_allclose(np.linalg.det(Q), 1.0, atol=1e-4)
    assert abs(np.mean(Q[:, 0, 0] < 0) - 0.5) < 0.04
    angle = np.arccos(np.clip((np.trace(Q, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
    result = stats.kstest(angle, lambda t: (t - np.sin(t)) / np.pi)
    assert result.statistic < 0.035


def test_random_rotations_are_uniform_on_so4():
    """The trace of the draws has the distribution of the trace under the
    Haar measure, sampled independently (Kolmogorov distance 0.72 without
    the signs of the QR factor)."""
    from scipy import stats
    keys = jax.random.split(jax.random.PRNGKey(1), 4000)
    Q = np.asarray(jax.vmap(SO(4).random_point)(keys), dtype=np.float64)
    reference = stats.special_ortho_group.rvs(4, size=4000, random_state=2)
    result = stats.ks_2samp(np.trace(Q, axis1=1, axis2=2),
                            np.trace(reference, axis1=1, axis2=2))
    assert result.statistic < 0.045


# ---------------------------------------------------------------------------
# Length of the tangent vector in the matrix models
# ---------------------------------------------------------------------------

def test_matrix_model_with_identity_matrix_on_rotations_and_subspaces():
    """With Omega = I and the exact log map the distance of the matrix
    models is twice the squared geodesic distance on SO(n) and the squared
    geodesic distance on the Grassmannian, as their description states."""
    from prosemble.models import RiemannianSMNG
    rng = np.random.default_rng(8)
    R, S = random_rotation(rng, 3), random_rotation(rng, 3)
    model = RiemannianSMNG(manifold=SO(3), log_map='exact')
    xi = model._compute_tangent_vectors(f32(S)[None], f32(R)[None])
    angle = np.arccos(np.clip((np.trace(R.T @ S) - 1.0) / 2.0, -1.0, 1.0))
    np.testing.assert_allclose(float(jnp.sum(xi ** 2)), 2.0 * angle ** 2, rtol=1e-3)

    Q1 = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    Q2 = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    model = RiemannianSMNG(manifold=Grassmannian(5, 2), log_map='exact')
    xi = model._compute_tangent_vectors(f32(Q2)[None], f32(Q1)[None])
    angles = np.arccos(np.clip(np.linalg.svd(Q1.T @ Q2, compute_uv=False), -1.0, 1.0))
    np.testing.assert_allclose(float(jnp.sum(xi ** 2)), np.sum(angles ** 2), rtol=1e-3)


MATRIX_MODELS = ['RiemannianSMNG', 'RiemannianDKGMLVQ', 'RiemannianDKGRLVQ']


def _matrix_model(name, manifold, **kwargs):
    import prosemble.models as models
    return getattr(models, name)(manifold=manifold, **kwargs)


def _pair_and_distance(kind, rng):
    """A prototype, a sample and their geodesic distance in float64."""
    if kind == 'so':
        w, x = random_rotation(rng, 3), random_rotation(rng, 3)
        angle = np.arccos(np.clip((np.trace(w.T @ x) - 1.0) / 2.0, -1.0, 1.0))
        return SO(3), w, x, angle
    if kind == 'spd':
        a, b = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        w, x = a @ a.T + 0.5 * np.eye(3), 4.0 * (b @ b.T) + 0.5 * np.eye(3)
        return SPD(3), w, x, spd_distance(w, x)
    w, x = np.array([0.85, 0.2]), np.array([-0.3, 0.6])
    return HyperbolicPoincare(2), w, x, _ball_model_distance(w, x)


@pytest.mark.parametrize('name', MATRIX_MODELS)
@pytest.mark.parametrize('kind', ['so', 'spd', 'ball'])
def test_manifold_norm_gives_the_geodesic_distance(name, kind):
    """With tangent_norm='manifold' the squared length of the tangent
    vector is the squared geodesic distance, so the identity matrix
    reproduces the distance of the manifold."""
    manifold, w, x, distance = _pair_and_distance(kind, np.random.default_rng(12))
    model = _matrix_model(name, manifold, tangent_norm='manifold', log_map='exact')
    xi = model._compute_tangent_vectors(f32(x)[None], f32(w)[None])
    np.testing.assert_allclose(float(jnp.sum(xi ** 2)), distance ** 2, rtol=2e-3)


@pytest.mark.parametrize('radius', [0.0, 0.5, 0.9])
def test_ambient_norm_in_the_ball_shrinks_with_the_radius_of_the_prototype(radius):
    """The stored tangent vector has the squared length
    d^2 * (1 - |w|^2)^2 / 4, the factor the docstring states."""
    w, x = np.array([radius, 0.0]), np.array([-0.2, 0.4])
    model = _matrix_model('RiemannianSMNG', HyperbolicPoincare(2), tangent_norm='ambient')
    xi = model._compute_tangent_vectors(f32(x)[None], f32(w)[None])
    expected = _ball_model_distance(w, x) ** 2 * (1.0 - radius ** 2) ** 2 / 4.0
    np.testing.assert_allclose(float(jnp.sum(xi ** 2)), expected, rtol=2e-3)


def test_default_tangent_norm_follows_the_model_and_the_manifold():
    """The defaults are the forms that classified better: the manifold norm
    in the ball for every matrix model, and on SPD for RiemannianDKGMLVQ,
    RiemannianDKGRLVQ, RiemannianDKMSMNG and RiemannianDKMSLNG."""
    manifolds = {'so': SO(3), 'spd': SPD(3), 'gr': Grassmannian(4, 2),
                 'ball': HyperbolicPoincare(2)}
    expected = {
        'RiemannianSMNG': {'ball'}, 'RiemannianSLNG': {'ball'}, 'RiemannianSTNG': {'ball'},
        'RiemannianDKSMNG': {'ball'}, 'RiemannianDKRSTNG': {'ball'},
        'RiemannianDKMSMNG': {'ball', 'spd'}, 'RiemannianDKMSLNG': {'ball', 'spd'},
        'RiemannianDKGMLVQ': {'ball', 'spd'}, 'RiemannianDKGRLVQ': {'ball', 'spd'},
    }
    for name, with_manifold_norm in expected.items():
        for key, manifold in manifolds.items():
            model = _matrix_model(name, manifold)
            assert model.tangent_norm == ('manifold' if key in with_manifold_norm else 'ambient'), (name, key)
    assert _matrix_model('RiemannianSLNG', SPD(3), tangent_norm='manifold').tangent_norm == 'manifold'
    with pytest.raises(ValueError, match='tangent_norm'):
        _matrix_model('RiemannianSMNG', SPD(3), tangent_norm='frobenius')


def test_tangent_norm_is_kept_on_save_and_load_and_old_files_stay_ambient(tmp_path):
    """A file written before the option existed was trained with the stored
    tangent vector and must keep predicting with it."""
    import json
    from prosemble.models import RiemannianSLNG
    rng = np.random.default_rng(4)
    centres = np.array([[0.7, 0.0], [-0.5, 0.5], [0.0, -0.8]])
    X = f32(np.concatenate([c + 0.05 * rng.normal(size=(10, 2)) for c in centres]))
    y = np.repeat(np.arange(3), 10)
    manifold = HyperbolicPoincare(2)

    model = RiemannianSLNG(manifold=manifold, max_iter=5).fit(X, y)
    assert model.tangent_norm == 'manifold'
    path = str(tmp_path / 'model.npz')
    model.save(path)
    loaded = RiemannianSLNG.load(path)
    assert loaded.tangent_norm == 'manifold'
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))

    old = RiemannianSLNG(manifold=manifold, max_iter=5, tangent_norm='ambient').fit(X, y)
    old.save(path)
    data = dict(np.load(path, allow_pickle=False))
    metadata = json.loads(str(data['__metadata__']))
    del metadata['hyperparams']['tangent_norm']
    data['__metadata__'] = np.array(json.dumps(metadata))
    legacy = str(tmp_path / 'legacy.npz')
    np.savez_compressed(legacy, **data)
    loaded = RiemannianSLNG.load(legacy)
    assert loaded.tangent_norm == 'ambient'
    d_old = old._compute_tangent_vectors(X.reshape(30, 2), np.asarray(old.prototypes_).reshape(-1, 2))
    d_new = loaded._compute_tangent_vectors(X.reshape(30, 2), np.asarray(loaded.prototypes_).reshape(-1, 2))
    np.testing.assert_array_equal(np.asarray(d_new), np.asarray(d_old))
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(old.predict(X)))


ALL_MATRIX_MODELS = [
    'RiemannianSMNG', 'RiemannianSLNG', 'RiemannianSTNG',
    'RiemannianDKSMNG', 'RiemannianDKSLNG', 'RiemannianDKSTNG',
    'RiemannianDKMSMNG', 'RiemannianDKMSLNG', 'RiemannianDKMSTNG',
    'RiemannianDKRSMNG', 'RiemannianDKRSLNG', 'RiemannianDKRSTNG',
    'RiemannianDKGMLVQ', 'RiemannianDKGRLVQ',
]


@pytest.mark.parametrize('name', ALL_MATRIX_MODELS)
def test_every_matrix_model_in_the_ball_predicts_the_same_after_load(name, tmp_path):
    """In the ball the default is tangent_norm='manifold', which differs
    from the value a file without the option is given. Every class must
    therefore write the option, also those with their own list of saved
    settings."""
    import prosemble.models as models
    rng = np.random.default_rng(6)
    centres = np.array([[0.8, 0.0], [-0.5, 0.6], [0.0, -0.85]])
    X = f32(np.concatenate([c + 0.04 * rng.normal(size=(8, 2)) for c in centres]))
    y = np.repeat(np.arange(3), 8)
    cls = getattr(models, name)
    model = cls(manifold=HyperbolicPoincare(2), max_iter=3).fit(X, y)
    assert model.tangent_norm == 'manifold'
    path = str(tmp_path / 'model.npz')
    model.save(path)
    loaded = cls.load(path)
    assert loaded.tangent_norm == 'manifold'
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))

