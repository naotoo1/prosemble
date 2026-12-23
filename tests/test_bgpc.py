"""BGPC against the published algorithm (Masulli and Rovetta 2006, sec. IV)."""

import warnings

import jax
import numpy as np
import pytest

from prosemble.models import BGPC


@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0.2, 0.2], [0.8, 0.3], [0.5, 0.8]])
    X = np.concatenate([rng.normal(c, 0.05, (40, 2)) for c in centres])
    return X.astype('float32'), centres


def reference_memberships(X, Y, alpha, beta):
    """Equations 10, 15 and 16, sample by sample, in float64."""
    u = np.empty((len(X), len(Y)))
    for k, x in enumerate(X):
        v = np.exp(-((x - Y) ** 2).sum(1) / beta)
        if (v ** (1 / alpha)).sum() > 1:
            z = (v ** (1 / alpha)).sum() ** alpha
        elif (v ** alpha).sum() < 1:
            z = (v ** alpha).sum() ** (1 / alpha)
        else:
            z = 1.0
        u[k] = v / z
    return u


@pytest.mark.parametrize('alpha, alpha_final', [
    (1.0, None), (0.7, None), (0.3, None), (1.0, 0.3)])
def test_fit_follows_the_published_algorithm(blobs, alpha, alpha_final):
    X, _ = blobs
    T, b_i, b_f = 15, 0.2, 0.05
    model = BGPC(3, max_iter=T, beta_init=b_i, beta_final=b_f, init='random',
                 random_state=1, alpha_init=alpha,
                 alpha_final=alpha_final, full_schedule=True)
    data = X.astype('float64')
    Y = np.asarray(model._initialize_centroids_random(X, jax.random.PRNGKey(1)), 'float64')
    end = alpha if alpha_final is None else alpha_final
    for t in range(1, T + 1):
        a = alpha + (end - alpha) * t / T
        u = reference_memberships(data, Y, a, b_i * (b_f / b_i) ** (t / T))
        Y = (u.T @ data) / u.sum(0)[:, None]
    model.fit(X)
    np.testing.assert_allclose(model.centroids_, Y, atol=2e-4)
    np.testing.assert_allclose(model.U_, u, atol=2e-3)
    np.testing.assert_allclose(
        model.predict_proba(X), reference_memberships(data, Y, end, b_f), atol=2e-3)


def test_defaults_find_the_clusters(blobs):
    X, centres = blobs
    model = BGPC(3, random_state=0).fit(X)
    gaps = np.linalg.norm(np.asarray(model.centroids_)[:, None] - centres, axis=2)
    assert sorted(gaps.argmin(1)) == [0, 1, 2]
    assert gaps.min(1).max() < 0.03
    u = np.asarray(model.predict_proba(X), 'float64')
    assert u.min() >= 0 and u.max() <= 1 + 1e-5
    # the graded possibilistic constraint, eq. 11 with [alpha, 1/alpha]
    assert (u ** 0.7).sum(1).min() >= 1 - 1e-4
    assert (u ** (1 / 0.7)).sum(1).max() <= 1 + 1e-4


def test_full_schedule_ignores_tol(blobs):
    options = dict(max_iter=40, tol=1.0, random_state=0)
    assert BGPC(3, **options).fit(blobs[0]).n_iter_ == 1
    model = BGPC(3, alpha_init=1.0, alpha_final=0.7, full_schedule=True, **options)
    model.fit(blobs[0])
    assert model.n_iter_ == 40
    assert model.alpha_ == pytest.approx(0.7)
    assert model.beta_ == pytest.approx(0.005)


def test_a_centroid_far_from_all_samples_stays_finite(blobs):
    X = np.concatenate([blobs[0], [[100.0, 100.0]]]).astype('float32')
    model = BGPC(3, init='random', random_state=0).fit(X)
    assert np.isfinite(np.asarray(model.centroids_)).all()
    assert np.isfinite(np.asarray(model.predict_proba(X))).all()


def test_memberships_do_not_depend_on_the_origin(blobs):
    # all iterations: at 1000 the steps of float32 are close to tol, and the
    # training would stop later than at the origin
    X, _ = blobs
    options = dict(random_state=0, full_schedule=True)
    here = BGPC(3, **options).fit(X).predict_proba(X)
    there = BGPC(3, **options).fit(X + 1000).predict_proba(X + 1000)
    np.testing.assert_allclose(np.sort(here, axis=1), np.sort(there, axis=1), atol=1e-3)


@pytest.mark.parametrize('setting', [
    {'alpha_init': 1.5}, {'alpha_final': 0.0}, {'alpha_final': -18.0},
    {'beta_final': 0.0}, {'beta_init': float('nan')}])
def test_settings_without_memberships_are_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        BGPC(3, **setting)


def test_a_growing_beta_is_reported():
    with pytest.warns(UserWarning, match='centroids run together'):
        BGPC(3, beta_final=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        BGPC(3)
