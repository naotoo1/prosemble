"""The update rules, the stopping and the starts of the clustering models."""

import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import scale

from prosemble.core.kernel import batch_gaussian_kernel
from prosemble.models import (
    AFCM, BGPC, FCM, FPCM, HCM, IPCM, IPCM2, KAFCM, KFCM, KFPCM, KIPCM,
    KIPCM2, KMeansPlusPlus, KPCM, KPFCM, PCM, PFCM,
)


@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    return jnp.asarray(
        np.r_[rng.normal(0, 1, (60, 2)), rng.normal(6, 1, (60, 2))], dtype=jnp.float32
    )


def squared_distances(X, centroids):
    return ((np.asarray(X)[:, None, :] - np.asarray(centroids)[None]) ** 2).sum(-1)


@pytest.mark.parametrize('cls', [IPCM, KIPCM])
def test_an_atypical_sample_costs_more_than_its_distance(cls, blobs):
    """The memberships minimise sum_ij u_ij^m c_ij with rows summing to
    one, for the cost c_ij = d_ij^2 / t_ij^(p-1)."""
    model = cls(n_clusters=2, tipifier=3.0, fuzzifier=1.5).fit(blobs)
    centroids = model.centroids_
    if cls is KIPCM:
        d2 = 2.0 * (1.0 - np.asarray(batch_gaussian_kernel(blobs, centroids, model.sigma)))
    else:
        d2 = squared_distances(blobs, centroids)
    T = np.asarray(model._update_T(blobs, centroids, model.gamma_), dtype=np.float64)
    U = np.asarray(model._update_U(blobs, jnp.asarray(T, dtype=jnp.float32), centroids))

    best = (d2 / T ** 2) ** -2.0            # exponents p - 1 and -1/(m - 1)
    np.testing.assert_allclose(U, best / best.sum(1, keepdims=True), atol=2e-3)


def test_the_clusters_of_ipcm_do_not_merge():
    # with the minimiser of its objective as memberships, all 569 samples
    # of this data ended in one cluster
    X = scale(load_breast_cancer().data).astype(np.float32)
    model = IPCM(n_clusters=2, random_seed=0).fit(X)
    assert np.bincount(np.asarray(model.predict(X)), minlength=2).min() > 100


@pytest.mark.parametrize('cls', [IPCM2, KIPCM2])
def test_ipcm2_assigns_by_typicality(cls):
    # two clear groups: the largest membership sent samples of one group
    # to the cluster of the other, whose gamma is smaller
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 0.3, (60, 2)), rng.normal(2, 0.3, (60, 2))]
    X = X.astype(np.float32)
    model = cls(n_clusters=2, random_seed=0).fit(X)
    labels = np.asarray(model.predict(X))
    assert adjusted_rand_score(np.repeat([0, 1], 60), labels) == 1.0
    np.testing.assert_array_equal(
        labels, np.asarray(model.get_typicality(X)).argmax(1))


def test_ipcm2_assigns_samples_whose_typicalities_round_to_zero(blobs):
    model = IPCM2(n_clusters=2, random_seed=0).fit(blobs)
    far = jnp.array([[-200.0, -200.0], [200.0, 200.0]])
    assert float(model.get_typicality(far).max()) == 0.0
    near = model.predict(jnp.array([[0.0, 0.0], [6.0, 6.0]]))
    assert near[0] != near[1]
    # the wider cluster takes what is far from both
    ratio = squared_distances(far, model.centroids_) / np.asarray(model.gamma_)
    np.testing.assert_array_equal(model.predict(far), ratio.argmin(1))


SCAN_CLASSES = [FCM, PCM, FPCM, PFCM, AFCM, HCM, KFCM, KPCM, KFPCM, KPFCM, KAFCM]


@pytest.mark.parametrize('cls', SCAN_CLASSES)
def test_compiled_loop_ends_where_the_python_loop_ends(cls, blobs):
    # With epsilon 1e-3 every model stops before max_iter, and the centroid
    # changes of the steps around the stop are at least 8e-6 away from
    # epsilon. With the default 1e-5 some came within float32 rounding of it
    # (PFCM's sixth step: 0.905 epsilon with jax 0.12.1, 1.01 with 0.12.2),
    # so the two loops could stop one step apart.
    settings = dict(n_clusters=2, max_iter=60, epsilon=1e-3)
    compiled = cls(**settings).fit(blobs)
    # patience selects the Python loop; 60 epochs of patience never end it
    python = cls(**settings, patience=60).fit(blobs)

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


ITERATIVE = [AFCM, FCM, FPCM, HCM, IPCM, IPCM2, KAFCM, KFCM, KFPCM, KIPCM,
             KIPCM2, KPCM, KPFCM, PCM, PFCM]


def coincidence_warnings(model, X, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(X, **kwargs)
    return [w for w in caught if 'lie in the same place' in str(w.message)]


@pytest.mark.parametrize('cls', [cls for cls in ITERATIVE if cls is not HCM])
def test_coincident_centroids_give_one_warning(cls, blobs):
    """Two equal starts stay equal, as their updates are the same."""
    start = jnp.asarray([[0.0, 0.0], [6.0, 6.0], [6.0, 6.0]])
    model = cls(n_clusters=3, random_seed=0)
    found = coincidence_warnings(model, blobs, initial_centroids=start)
    np.testing.assert_allclose(model.centroids_[1], model.centroids_[2], atol=1e-3)
    assert len(found) == 1
    assert str(found[0].message).startswith(f'{cls.__name__} found ')
    assert found[0].filename == __file__


def test_the_warning_counts_the_distinct_clusters(blobs):
    start = jnp.asarray([[0.0, 0.0], [6.0, 6.0], [0.0, 0.0], [6.0, 6.0], [6.0, 6.0]])
    message = str(coincidence_warnings(
        FCM(n_clusters=5), blobs, initial_centroids=start)[0].message)
    assert 'found 2 distinct clusters for n_clusters=5' in message
    assert 'the centroids [0, 2], [1, 3, 4] lie' in message


@pytest.mark.parametrize('cls', ITERATIVE)
def test_separate_centroids_give_no_warning(cls, blobs):
    start = jnp.asarray([[0.0, 0.0], [6.0, 6.0]])
    options = {'sigma': 5.0} if cls.__name__.startswith('K') else {}
    model = cls(n_clusters=2, random_seed=0, **options)
    assert not coincidence_warnings(model, blobs, initial_centroids=start)


def test_an_outlier_does_not_make_close_centroids_coincident(blobs):
    X = jnp.concatenate([blobs, jnp.full((1, 2), 1e5)])
    start = jnp.asarray([[0.0, 0.0], [6.0, 6.0], [1e5, 1e5]])
    assert not coincidence_warnings(HCM(n_clusters=3), X, initial_centroids=start)


def test_many_centroids_on_a_line_are_not_coincident():
    X = np.random.default_rng(3).uniform(size=(600, 1)).astype('float32')
    assert not coincidence_warnings(HCM(n_clusters=100, random_seed=0), X)


def test_only_the_fitted_model_warns_and_not_its_start():
    X = jnp.asarray(scale(load_breast_cancer().data), dtype=jnp.float32)
    assert coincidence_warnings(FCM(n_clusters=10, random_seed=0), X)
    found = coincidence_warnings(PCM(n_clusters=10, random_seed=0), X)
    assert [str(w.message).split()[0] for w in found] == ['PCM']


def test_bgpc_warns_about_coincident_centroids(blobs):
    model = BGPC(n_clusters=6, beta_init=1e3, beta_final=1e3, random_state=0)
    found = coincidence_warnings(model, blobs)
    assert [str(w.message).split()[0] for w in found] == ['BGPC']
    assert not coincidence_warnings(BGPC(n_clusters=2, random_state=0), blobs)
