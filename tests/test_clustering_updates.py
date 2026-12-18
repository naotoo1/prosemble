"""The update rules, the stopping and the starts of the clustering models."""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from prosemble.core.kernel import batch_gaussian_kernel
from prosemble.models import (
    AFCM, BGPC, FCM, FPCM, HCM, IPCM, IPCM2, KAFCM, KFCM, KFPCM, KIPCM, KIPCM2,
    KMeansPlusPlus, KPCM, KPFCM, PCM, PFCM,
)


@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    return jnp.asarray(
        np.r_[rng.normal(0, 1, (60, 2)), rng.normal(6, 1, (60, 2))], dtype=jnp.float32
    )


def squared_distances(X, centroids):
    return ((np.asarray(X)[:, None, :] - np.asarray(centroids)[None]) ** 2).sum(-1)


def test_fpcm_membership_is_the_fcm_membership():
    # One sample at squared distances 2.25 and 6.25 from two centroids: with
    # m = 2 the memberships are proportional to 1 / d^2.
    points = jnp.array([[0., 0.], [1., 0.], [4., 0.], [5., 0.], [2., 0.]])
    centroids = jnp.array([[0.5, 0.], [4.5, 0.]])
    expected = np.array([1 / 2.25, 1 / 6.25])
    expected = expected / expected.sum()

    fpcm = np.asarray(FPCM(n_clusters=2)._update_fuzzy_matrix(points, centroids, 2.0))
    fcm = np.asarray(FCM(n_clusters=2)._update_U(points, centroids))

    np.testing.assert_allclose(fpcm[4], expected, rtol=1e-5)
    np.testing.assert_allclose(fpcm, fcm, rtol=1e-5)


@pytest.mark.parametrize('cls', [IPCM, KIPCM, IPCM2, KIPCM2])
def test_memberships_minimise_the_objective(cls, blobs):
    """For fixed centroids and typicalities, with rows summing to one, the
    objective sum_ij u_ij^m h_ij is smallest at u_ij ~ h_ij^(-1/(m-1)),
    where h_ij is the cost of sample i in cluster j."""
    model = cls(n_clusters=2).fit(blobs)
    centroids, gamma = model.centroids_, np.asarray(model.gamma_)
    m = model.fuzzifier

    if cls in (KIPCM, KIPCM2):
        d2 = 2.0 * (1.0 - np.asarray(batch_gaussian_kernel(blobs, centroids, model.sigma)))
    else:
        d2 = squared_distances(blobs, centroids)
    T = np.asarray(model._update_T(blobs, centroids, model.gamma_), dtype=np.float64)

    if cls in (IPCM, KIPCM):
        p = model.tipifier
        cost = T ** p * d2 + gamma * (1 - T) ** p
        U = model._update_U(blobs, jnp.asarray(T, dtype=jnp.float32), centroids)
    else:
        t_log_t = np.where(T > 0, T * np.log(np.where(T > 0, T, 1.0)), 0.0)
        cost = T * d2 + gamma * (t_log_t - T + 1)
        U = model._update_U(blobs, centroids, model.gamma_)
    U = np.asarray(U, dtype=np.float64)

    best = cost ** (-1.0 / (m - 1))
    best = best / best.sum(1, keepdims=True)

    np.testing.assert_allclose(U.sum(1), 1.0, atol=1e-5)
    np.testing.assert_allclose(U, best, atol=2e-3)
    assert (U ** m * cost).sum() <= (best ** m * cost).sum() * (1 + 1e-4)


SCAN_CLASSES = [FCM, PCM, FPCM, PFCM, AFCM, HCM, KFCM, KPCM, KFPCM, KPFCM, KAFCM]


@pytest.mark.parametrize('cls', SCAN_CLASSES)
def test_compiled_loop_ends_where_the_python_loop_ends(cls, blobs):
    compiled = cls(n_clusters=2, max_iter=60).fit(blobs)
    # patience selects the Python loop; 60 epochs of patience never end it
    python = cls(n_clusters=2, max_iter=60, patience=60).fit(blobs)

    assert int(compiled.n_iter_) == int(python.n_iter_)
    np.testing.assert_allclose(compiled.centroids_, python.centroids_, atol=1e-5)


def test_epsilon_ends_the_compiled_loop(blobs):
    # Every step is below this tolerance, so one step is all there is.
    assert int(FCM(n_clusters=2, max_iter=50, epsilon=1e6).fit(blobs).n_iter_) == 1
    # With the default tolerance two separate groups need far fewer than 50.
    assert 1 < int(FCM(n_clusters=2, max_iter=50).fit(blobs).n_iter_) < 50


@pytest.mark.parametrize('cls', [PCM, PFCM])
def test_seed_reaches_the_fcm_start(cls, blobs):
    centroids = lambda seed: np.asarray(
        cls(n_clusters=3, max_iter=1, random_seed=seed).fit(blobs).centroids_
    )
    assert np.array_equal(centroids(1), centroids(1))
    assert not np.allclose(centroids(1), centroids(2), atol=1e-4)


def test_hcm_empty_cluster_keeps_its_centroid():
    X = jnp.array([[10., 10.], [10., 11.], [11., 10.], [11., 11.]])
    start = jnp.array([[10.5, 10.5], [50., 50.]])
    model = HCM(n_clusters=2, max_iter=5).fit(X, initial_centroids=start)
    np.testing.assert_allclose(model.centroids_, start)


def test_kmeans_plus_plus_with_default_settings(blobs):
    model = KMeansPlusPlus(n_clusters=2).fit(blobs)
    centres = np.sort(np.asarray(model.centroids_)[:, 0])
    np.testing.assert_allclose(centres, [0.0, 6.0], atol=0.5)


def test_bgpc_kmeans_plus_plus_start(blobs):
    model = BGPC(n_clusters=2, init='kmeans++', random_state=0)
    start = np.asarray(model._initialize_centroids_kmeanspp(blobs, jax.random.PRNGKey(0)))
    # two different rows of the data
    rows = np.asarray(blobs)
    assert all(np.any(np.all(rows == c, axis=1)) for c in start)
    assert not np.array_equal(start[0], start[1])
    assert np.all(np.isfinite(np.asarray(model.fit(blobs).centroids_)))


def test_fcm_init_method(blobs):
    with pytest.raises(ValueError, match='init_method'):
        FCM(n_clusters=2, init_method='no such method')

    random = FCM(n_clusters=2, max_iter=1, init_method='random').fit(blobs)
    spread = FCM(n_clusters=2, max_iter=1, init_method='kmeans++').fit(blobs)
    assert not np.allclose(random.centroids_, spread.centroids_, atol=1e-3)

    model = FCM(n_clusters=2, init_method='kmeans++').fit(blobs)
    np.testing.assert_allclose(np.sort(np.asarray(model.centroids_)[:, 0]), [0.0, 6.0], atol=0.5)


def test_fcm_second_fit_equals_the_first(blobs):
    model = FCM(n_clusters=2, max_iter=3).fit(blobs)
    first = np.asarray(model.centroids_)
    np.testing.assert_array_equal(np.asarray(model.fit(blobs).centroids_), first)


def test_kpcm_k_is_saved(blobs, tmp_path):
    path = str(tmp_path / 'kpcm.npz')
    KPCM(n_clusters=2, k=0.5).fit(blobs).save(path)
    assert KPCM.load(path).k == 0.5
